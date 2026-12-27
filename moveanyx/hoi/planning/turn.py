"""Stationary loaded turns with alternating sole placements."""
from heapq import nsmallest

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.hoi.planning.cycle import (_observe, _runs, _static_roots, _supported_travel_fraction, _translate_packet,
                            clean_transport, measure_soles, plan_curved_replay, plan_replay,
                            stabilize_travel_translation)


_MAX_WALK_STRETCH = .5


def _centres(prop, local_centre_cm):
    centre = np.asarray(local_centre_cm)
    offset = centre * prop[:, 7:10] if prop.shape[1] == 10 else centre
    return prop[:, :3] + Rotation.from_quat(prop[:, 3:7]).apply(offset)


def _turn_stances(plan, packet, support_model, travel, source_travel, progress, local_centre_cm,
                  *, strict_location=True):
    world, prop = np.asarray(plan["world"]), np.asarray(plan["objects"])
    feet = measure_soles(plan, support_model)
    first, last = travel
    _, _, length, planted, _, _, _, _, _ = _observe(
        world, prop, feet, travel, fps=plan["fps"], floor_cm=0.)
    lowest = feet[..., 2].min(axis=2)
    angle = (feet[:, :, -1] - feet[:, :, 0])[..., 2]
    # An unblended frame lets the turn start from the same source pose that
    # the walking track actually uses. Prefer broad, low sole contact.
    usable = np.flatnonzero((plan["blend_alpha"] == 0.) & planted.any(axis=1))
    usable = usable[(usable > first) & (usable < last)]
    native_rows = np.asarray(plan["input_frames"], dtype=int)
    a, b = source_travel
    usable = usable[(native_rows[usable] >= a) & (native_rows[usable] <= b)]
    grasp = np.asarray(packet["contact_flags"], dtype=bool).any(axis=1)
    usable = usable[grasp[native_rows[usable]]]
    centres = _centres(prop, local_centre_cm)
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centres[first:last+1, :2], axis=0), axis=1))]
    candidates = []
    for fraction in progress:
        target = cumulative[-1] * fraction
        error = np.abs(cumulative[usable-first] - target)
        near = usable[error <= 1.25*length] if strict_location else usable
        if len(near) == 0:
            raise ValueError("No source stance near the requested turn position")
        score = (np.abs(lowest[near]).sum(axis=1) + np.abs(angle[near]).sum(axis=1)
                 + length * (~planted[near]).sum(axis=1)
                 + .2*np.abs(cumulative[near-first] - target))
        candidates.append(near[np.argsort(score)])
    return feet,length,native_rows,usable,candidates


def join_stopped_turns(plan, packet, source, support_model, travel, source_travel,
                       turns, progress, local_centre_cm, *, stance_indices=None,
                       object_vertices_cm=None, strict_location=True, pivot_at_object=False):
    """Insert loaded turns at native, unblended stance frames.

    The incoming placement carries over to the turn. The outgoing placement
    starts at the end of the box sweep. This keeps the box and the upper body
    on one clock, including the untouched pickup and put-down.
    """
    world, prop = np.asarray(plan["world"]), np.asarray(plan["objects"])
    first,last = travel
    static = _static_roots(world, plan["parents"])
    feet,length,native_rows,usable,candidates = _turn_stances(plan,packet,support_model,travel,
        source_travel,progress if stance_indices is None else (),local_centre_cm,
        strict_location=strict_location)
    pivots = _centres(packet["objects"], local_centre_cm)[:, :2] if pivot_at_object else None
    if stance_indices is not None:
        if not np.isin(stance_indices, usable).all():
            raise ValueError("A chosen stop lacks an unblended stance during grasp")
        candidates = [[frame] for frame in stance_indices]

    keys = ("world", "objects", "source_frames", "input_frames", "blend_frames",
            "blend_alpha", "yaw_degrees", "placement_cm")
    pieces = {key: [] for key in keys}
    source_yaw = np.broadcast_to(plan["yaw_degrees"], (len(world),))

    def supported(a, b):
        low = np.maximum(np.abs(a[..., 2]), np.abs(b[..., 2])) <= .05*length
        still = np.linalg.norm(a-b, axis=-1)*plan["fps"] <= .30*length
        return (low & still).any() and min(a[..., 2].min(), b[..., 2].min()) >= -.01*length

    def append(track, span, yaw, shift):
        count = len(track["world"])
        values = {key: np.asarray(track[key])[span].copy() for key in keys if key != "yaw_degrees"}
        values["yaw_degrees"] = np.broadcast_to(track["yaw_degrees"], (count,))[span].copy() + yaw
        rotation = Rotation.from_euler("z", yaw, degrees=True)
        values["placement_cm"] = rotation.apply(values["placement_cm"]) + shift
        for poses in (values["world"][:, ~static].copy(), values["objects"]):
            poses[..., :3] = rotation.apply(poses[..., :3].reshape(-1, 3)).reshape(poses[..., :3].shape)+shift
            quat = poses[..., 3:7]
            quat[:] = (rotation * Rotation.from_quat(quat.reshape(-1, 4))).as_quat().reshape(quat.shape)
            if poses.ndim == 3:
                values["world"][:, ~static] = poses
        for key, value in values.items():
            pieces[key].append(value)

    rotation = 0.
    shift = np.zeros(3)
    cursor = 0
    inserted = 0
    events = []
    for series, degrees in zip(candidates, turns, strict=True):
        best = None
        for index in series:
            if index < cursor:
                continue
            frame = native_rows[index]
            turn, event = stopped_turn(packet, source, support_model, source_travel,
                                      degrees, stance_frame=frame,
                                      pivot_xy_cm=pivots[frame] if pivots is not None else None)
            turn_feet = measure_soles(turn, support_model)
            incoming = Rotation.from_euler("z", source_yaw[index], degrees=True)
            outgoing = Rotation.from_euler("z", degrees, degrees=True)
            first_sole = incoming.apply((turn_feet[1]-turn["objects"][0,:3]).reshape(-1,3))
            first_sole = first_sole.reshape(feet[index].shape)+prop[index,:3]
            last_sole = incoming.apply((turn_feet[-1]-turn["objects"][-1,:3]).reshape(-1,3))
            last_sole = last_sole.reshape(feet[index].shape)
            next_sole = outgoing.apply((feet[index+1]-prop[index,:3]).reshape(-1,3))
            next_sole = next_sole.reshape(feet[index].shape)
            final_height = prop[index,2]+turn["objects"][-1,2]-turn["objects"][0,2]
            last_sole[...,2] += final_height
            next_sole[...,2] += final_height
            lost = (event["unsupported_intervals"] + int(not supported(feet[index],first_sole))
                    + int(not supported(last_sole,next_sole)))
            if best is None or lost < best[0]:
                best = lost, int(index), turn, event
            if lost == 0:
                break
        if best is None:
            raise ValueError("Requested stop locations cannot be resolved into different strides")
        _, index, turn, event = best
        append(plan, slice(cursor, index+1), rotation, shift)
        turn_yaw = rotation + float(source_yaw[index])
        arriving = pieces["objects"][-1][-1, :3]
        incoming = Rotation.from_euler("z", turn_yaw, degrees=True)
        turn_shift = arriving - incoming.apply(turn["objects"][0, :3])
        append(turn, slice(1, None), turn_yaw, turn_shift)
        departing = pieces["objects"][-1][-1, :3]
        rotation += degrees
        shift = departing - Rotation.from_euler("z", rotation, degrees=True).apply(prop[index, :3])
        events.append(dict(event, mode="stopped", first_frame=index+inserted,
                           last_frame=index+inserted+len(turn["world"])-1))
        inserted += len(turn["world"])-1
        cursor = index+1
    append(plan, slice(cursor, None), rotation, shift)
    result = {key: np.concatenate(chunks) for key, chunks in pieces.items()}
    result.update(names=plan["names"], parents=plan["parents"], fps=plan["fps"])
    result["world"][:, static] = result["world"][0, static]
    margin = max(1,round(.13*plan["fps"]))
    for event in events:
        begin,end = event["first_frame"],event["last_frame"]
        continuous = _observe(result["world"],result["objects"],measure_soles(result,support_model),
                              (begin,end),fps=plan["fps"],floor_cm=0.)[-1]
        for a,b in _runs(~continuous[begin:end]):
            window = max(begin,begin+a-margin),min(end,begin+b+margin)
            result,_ = stabilize_travel_translation(result,support_model,window,
                object_vertices_cm=object_vertices_cm,contact_refinements=2)
    return result, events, (first, last+inserted)


def _fit_stopped_legs(plan, stance, indices, travel, points, support_model, local_centre_cm,
                      object_vertices_cm, *, pivot_at_object=False):
    """Fit walking distances with the box sweep about each stance pivot."""
    centres = _centres(plan["objects"], local_centre_cm)
    walking = np.diff(centres[[0, *indices, len(centres)-1], :2], axis=0)
    wanted = np.diff(points, axis=0)
    lengths = np.linalg.norm(walking, axis=1)
    if min(lengths) <= 1.e-6:
        raise ValueError("A chosen stop leaves a walking leg without advance")
    first_yaw = np.arctan2(wanted[0, 1], wanted[0, 0])-np.arctan2(walking[0, 1], walking[0, 0])
    scale = [np.linalg.norm(wanted[0])/lengths[0]]
    angles = []
    world_yaw = first_yaw
    if not pivot_at_object:
        stance_centres = _centres(stance["objects"], local_centre_cm)
        stance_feet = measure_soles(stance, support_model)
    source_yaw = np.broadcast_to(plan["yaw_degrees"], (len(centres),))
    for leg,index in enumerate(indices,1):
        arm = np.zeros(2)
        if not pivot_at_object:
            frame = int(plan["input_frames"][index])
            pivot = stance_feet[frame, ..., :2].mean(axis=(0, 1))
            basis = Rotation.from_euler("z",world_yaw+np.radians(source_yaw[index]))
            arm = basis.apply(np.r_[stance_centres[frame,:2]-pivot,0.])[:2]
        advance = Rotation.from_euler("z",world_yaw).apply(np.r_[walking[leg],0.])[:2]
        # Rotating (arm + stretch * advance) must land at the next waypoint.
        # Its length is invariant under yaw, giving a quadratic in stretch.
        target = wanted[leg]+arm
        squared = advance@advance
        projection = arm@advance
        discriminant = projection**2+squared*(target@target-arm@arm)
        if discriminant < 0.:
            raise ValueError("The box sweep cannot reach the next waypoint from this stance")
        roots = (-projection+np.array([-1.,1.])*np.sqrt(discriminant))/squared
        positive = roots[roots>0.]
        if not len(positive):
            raise ValueError("The next waypoint would reverse the authored walking leg")
        stretch = positive[np.argmin(np.abs(positive-1.))]
        sweep = arm+stretch*advance
        turn = np.arctan2(sweep[0]*target[1]-sweep[1]*target[0],sweep@target)
        angles.append(float(np.degrees(turn)))
        world_yaw += turn
        scale.append(stretch)

    # Keep both intervals next to a stop rigid so distance fitting does not
    # undo the planted footprint that made this stance usable.
    begins = [travel[0]]+[i+1 for i in indices]
    ends = [i-1 for i in indices]+[travel[1]]
    spans = list(zip(begins,ends,strict=True))
    feet = measure_soles(plan, support_model)
    shift = np.zeros((len(centres),3))
    for span, direction, stretch in zip(spans,walking,scale,strict=True):
        begin, end = span
        if end <= begin or abs(stretch-1.)>_MAX_WALK_STRETCH:
            raise ValueError("The chosen stops need a different number of walking cycles")
        displacement = direction*(stretch-1.)
        if np.linalg.norm(displacement) <= 1.e-9:
            continue
        fraction = _supported_travel_fraction(feet, span, plan["fps"], displacement)
        if fraction is None:
            time = np.clip((np.arange(len(feet))-begin)/(end-begin), 0., 1.)
            fraction = time*time*(3.-2.*time)
        shift[:, :2] += fraction[:, None]*displacement
    plan = _translate_packet(plan, shift)
    for span in spans:
        plan, _ = stabilize_travel_translation(plan, support_model, span,
                                               object_vertices_cm=object_vertices_cm)
    heading = Rotation.from_euler("z",first_yaw)
    start = np.r_[points[0]-heading.apply(centres[0])[:2],0.]
    placed,_ = plan_replay(plan,yaw_degrees=np.degrees(first_yaw),translation_cm=start)
    return placed,angles


def _stopped_support_loss(plan, events, travel, points, support_model, local_centre_cm, tolerance_cm):
    anchors = [0, *[event["first_frame"] for event in events], len(plan["objects"])-1]
    actual = _centres(plan["objects"], local_centre_cm)[anchors, :2]
    if np.any(np.linalg.norm(actual-points, axis=1) > tolerance_cm):
        raise ValueError("The stopped route misses an object-centre waypoint")
    support = _observe(plan["world"], plan["objects"], measure_soles(plan, support_model), travel,
                       fps=plan["fps"], floor_cm=0.)[-1]
    return int(np.count_nonzero(~support[travel[0]:travel[1]]))


def repair_stopped_route_support(plan, events, travel, support_model, *, object_vertices_cm=None):
    """Repair support first locally, then across the enclosing locked phase."""
    first, last = travel
    fps = float(plan["fps"])

    def supported(packet):
        soles = measure_soles(packet, support_model)
        return _observe(packet["world"], packet["objects"], soles, travel, fps=fps, floor_cm=0.)[-1]

    support = supported(plan)
    before = int(np.count_nonzero(~support[first:last]))
    if not before:
        return plan, 0
    boundaries = sorted({first, last, *(event[key] for event in events
                                      for key in ("first_frame", "last_frame"))})
    phases = list(zip(boundaries[:-1], boundaries[1:], strict=True))
    margin = max(1, int(np.ceil(.15 * fps)))
    candidate = plan
    for left, right in phases:
        for begin, end in _runs(~support[left:right]):
            window = max(left, left + begin - margin), min(right, left + end + margin)
            candidate, _ = stabilize_travel_translation(candidate, support_model, window,
                object_vertices_cm=object_vertices_cm, contact_refinements=2)
    corrected = supported(candidate)
    after = int(np.count_nonzero(~corrected[first:last]))
    if 0 < after < before:
        # A closed correction can distribute a residual across the same
        # walking or turning phase when a shorter window is too restrictive.
        phase_candidate = candidate
        for left, right in phases:
            if not corrected[left:right].all():
                phase_candidate, _ = stabilize_travel_translation(phase_candidate, support_model, (left, right),
                    object_vertices_cm=object_vertices_cm, contact_refinements=2)
        phase_loss = int(np.count_nonzero(~supported(phase_candidate)[first:last]))
        if phase_loss < after:
            candidate, after = phase_candidate, phase_loss
    return (candidate, after) if after < before else (plan, before)


def align_diagnostic_stops(plan, events, travel, points, local_centre_cm, support_model):
    """Align an already composed preview without moving its feet during each pivot."""
    centres = _centres(plan["objects"], local_centre_cm)
    first, last = travel
    turn_spans = [(event["first_frame"], event["last_frame"]) for event in events]
    anchors = [0, *[begin for begin, _ in turn_spans], len(centres) - 1]
    offsets = np.asarray(points) - centres[anchors, :2]
    rigid_spans = [(0, first), *turn_spans, (last, len(centres) - 1)]
    feet = measure_soles(plan, support_model)
    shift = np.zeros_like(centres)
    for (begin, end), offset in zip(rigid_spans, offsets, strict=True):
        shift[begin:end + 1, :2] = offset
    for (_, begin), (end, _), a, b in zip(rigid_spans[:-1], rigid_spans[1:],
                                          offsets[:-1], offsets[1:], strict=True):
        if end <= begin:
            if not np.allclose(a, b, atol=1.e-6, rtol=0.):
                raise ValueError("Two diagnostic stops have no walking frames between them")
            continue
        fraction = _supported_travel_fraction(feet, (begin, end), plan["fps"], b - a)
        if fraction is None:
            time = np.linspace(0., 1., end - begin + 1)
            fraction = time**2 * (3. - 2. * time)
        else:
            fraction = fraction[begin:end + 1]
        shift[begin:end + 1, :2] = a + fraction[:, None] * (b - a)
    return _translate_packet(plan, shift)


def _walking_distances(packet, travel, points, support_model, local_centre_cm):
    """Estimate leg lengths after accounting for the prop's turn-in-place sweep."""
    segments = np.diff(points,axis=0)
    first,last = travel
    centres = _centres(packet["objects"],local_centre_cm)[first:last+1,:2]
    direction = centres[-1]-centres[0]
    if np.linalg.norm(direction)<=1.e-6:
        return np.linalg.norm(segments,axis=1)
    feet = measure_soles(packet,support_model)[first:last+1,...,:2]
    offset = np.median(centres-feet.mean(axis=(1,2)),axis=0)
    source_heading = np.arctan2(direction[1],direction[0])
    headings = np.arctan2(segments[:,1],segments[:,0])
    arms = Rotation.from_euler("z", (headings - source_heading)[:, None]).apply(np.r_[offset, 0.])[:, :2]
    sweep = np.vstack((np.zeros((1,2)),np.diff(arms,axis=0)))
    return np.linalg.norm(segments-sweep,axis=1)


def _rank_stop_sequences(centres, options, walking_distances, *, limit=6, enforce_stretch=False):
    """Choose ordered stances whose intervening walks need the least stretching."""
    next_stops = [*options, [len(centres) - 1]]
    sequences = {0: [(0., ())]}
    for candidates, distance in zip(next_stops, walking_distances, strict=True):
        ranked = {}
        previous_stops = np.fromiter(sequences, dtype=int)
        previous_centres = centres[previous_stops]
        for stop in candidates:
            # For a fixed last stop, future walking costs are identical for
            # every prefix. Keep only the best prefixes ending there.
            available = np.linalg.norm(centres[stop] - previous_centres, axis=1)
            eligible = stop - previous_stops >= 3
            if enforce_stretch:
                eligible &= ((available * (1. - _MAX_WALK_STRETCH) <= distance)
                             & (distance <= available * (1. + _MAX_WALK_STRETCH)))
            stretch_cost = ((available[eligible] - distance) / max(distance, 1.)) ** 2
            choices = [(cost + extra, (*prefix, stop))
                       for previous, extra in zip(previous_stops[eligible], stretch_cost)
                       for cost, prefix in sequences[previous]]
            if choices:
                ranked[stop] = nsmallest(limit, choices)
        sequences = ranked
    return [indices[:-1] for _, indices in sequences.get(len(centres) - 1, ())]


def preview_stopped_route(plan, stance, source, support_model, travel, source_travel, points, *,
                          local_centre_cm, object_vertices_cm=None):
    """Keep a full-route preview from an existing cycle when strict fitting fails."""
    points = np.asarray(points, float)
    edges = np.diff(points, axis=0)
    headings = np.arctan2(edges[:, 1], edges[:, 0])
    delta = np.diff(headings)
    angles = np.degrees(np.arctan2(np.sin(delta), np.cos(delta)))
    corners = np.flatnonzero(np.abs(angles) > 1.e-7)
    targets = points[np.r_[0, corners + 1, len(points) - 1]]
    distances = _walking_distances(plan, travel, targets, support_model, local_centre_cm)
    progress = np.cumsum(distances)[:-1] / distances.sum()
    _, _, _, _, options = _turn_stances(plan, stance, support_model, travel, source_travel,
                                      progress, local_centre_cm, strict_location=False)
    centres = _centres(plan["objects"], local_centre_cm)[:, :2]
    sequences = _rank_stop_sequences(centres, [frames[:48] for frames in options], distances)
    failure = "No ordered loaded stances for all route corners"
    for indices in sequences:
        try:
            result, events, span = join_stopped_turns(plan, stance, source, support_model, travel,
                source_travel, angles[corners], progress, local_centre_cm, stance_indices=indices,
                object_vertices_cm=object_vertices_cm)
            result = align_diagnostic_stops(result, events, span, targets, local_centre_cm, support_model)
        except ValueError as exc:
            failure = str(exc)
            continue
        return result, events, span
    raise ValueError(failure)


def _plan_stopped_route(native, stance, source, support_model, interval, source_travel, points, *,
                        local_centre_cm, tolerance_cm, object_vertices_cm,
                        tried_stops, pivot_at_object=False, search_entire_transport=False):
    distances = (np.linalg.norm(np.diff(points, axis=0), axis=1) if pivot_at_object else
                 _walking_distances(native,interval,points,support_model,local_centre_cm))
    progress = np.cumsum(distances)[:-1]/distances.sum()
    ends = _centres(native["objects"],local_centre_cm)[[0,-1],:2]
    advance = np.linalg.norm(ends[1]-ends[0])
    candidates = {1}
    two_cycles = None
    try:
        two_cycles,two_stride = plan_replay(native,travel=interval,support_model=support_model,repetitions=2)
        stride_length = np.linalg.norm(two_stride.advance_xy)
        preferred = round((distances.sum()-advance)/stride_length)+1
        candidates.update(count for count in (2,preferred-1,preferred,preferred+1) if count>0)
    except ValueError:
        stride_length = 0.
    counts = sorted(candidates,key=lambda count: (abs(advance+(count-1)*stride_length-distances.sum()),count))
    failure = "No additional stance sequence"
    best_preview = None
    for repetitions in counts:
        try:
            if repetitions == 2 and two_cycles is not None:
                straight,stride = two_cycles,two_stride
            else:
                straight,stride = plan_replay(native,travel=interval,support_model=support_model,
                                             repetitions=repetitions)
            span = (interval[0],interval[1]+len(straight["world"])-len(native["world"]))
            _,_,_,_,options = _turn_stances(straight,stance,support_model,span,source_travel,
                                            progress,local_centre_cm,
                                            strict_location=not search_entire_transport)
            centres = _centres(straight["objects"], local_centre_cm)[:, :2]
            sequences = _rank_stop_sequences(centres, options, distances,
                                             enforce_stretch=pivot_at_object)
            if not sequences:
                raise ValueError("The route has no ordered stances separated by walking frames")
        except ValueError as exc:
            failure = exc
            continue
        for indices in sequences:
            key = pivot_at_object, repetitions, indices
            if key in tried_stops:
                continue
            tried_stops.add(key)
            try:
                placed,angles = _fit_stopped_legs(straight,stance,indices,span,points,
                    support_model,local_centre_cm,object_vertices_cm,pivot_at_object=pivot_at_object)
                plan,events,finished = join_stopped_turns(placed,stance,source,support_model,span,source_travel,
                    angles,progress,local_centre_cm,stance_indices=indices,object_vertices_cm=object_vertices_cm,
                    pivot_at_object=pivot_at_object)
                lost = _stopped_support_loss(plan,events,finished,points,support_model,local_centre_cm,tolerance_cm)
                if not lost:
                    return plan, stride, events, finished, lost
                failure = ValueError(f"The stopped route loses calibrated support in {lost} intervals")
                if stride is not None and (best_preview is None or lost < best_preview[-1]):
                    best_preview = plan, stride, events, finished, lost
            except ValueError as exc:
                failure = exc
    if best_preview is not None:
        return best_preview
    raise ValueError(f"No supported stopped route: {failure}")


def choose_corner_motion(packet, source, support_model, travel, route_xy_cm, *,
                         local_centre_cm, tolerance_cm=.1, floor_cm=0., object_vertices_cm=None,
                         stance_packet=None, keep_aligned_preview=False):
    """Try the full moving route first, then a route with supported stops."""
    points = np.asarray(route_xy_cm, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("A turned route needs at least three finite XY points")
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if min(lengths) <= 1.e-6:
        raise ValueError("Consecutive route points must differ")
    headings = np.arctan2(segments[:, 1], segments[:, 0])
    changes = np.diff(headings)
    angles = np.degrees(np.arctan2(np.sin(changes), np.cos(changes)))
    parameters = dict(local_centre_cm=local_centre_cm, tolerance_cm=tolerance_cm,
                      support_model=support_model, object_vertices_cm=object_vertices_cm)
    try:
        plan, stride = plan_curved_replay(packet, travel=travel, route_xy_cm=points,
                                          floor_cm=floor_cm, **parameters)
    except ValueError as rolling_error:
        corners = np.flatnonzero(np.abs(angles) > 1.e-7)
        if source is None or not len(corners):
            raise
        # Work in floor-relative coordinates for the existing stance solver.
        ground = np.broadcast_to([0., 0., floor_cm], (len(packet["world"]), 3))
        native = _translate_packet(packet, -ground) if floor_cm else packet
        stance = packet if stance_packet is None else stance_packet
        if floor_cm:
            stance = _translate_packet(stance, -ground)
        native, interval, _ = clean_transport(native, travel, support_model,
                                              object_vertices_cm=object_vertices_cm)
        targets = points[np.r_[0, corners+1, len(points)-1]]
        best = None
        failures = []
        tried_stops = set()
        # The nearby-stance search is fast. If it fails, an object-centred
        # turn lets the fit bound prune the full transport interval exactly.
        for pivot_at_object, search_entire_transport in ((False, False), (True, False), (True, True)):
            try:
                candidate = _plan_stopped_route(native, stance, source, support_model, interval, travel, targets,
                    local_centre_cm=local_centre_cm, tolerance_cm=tolerance_cm,
                    object_vertices_cm=object_vertices_cm, tried_stops=tried_stops,
                    pivot_at_object=pivot_at_object, search_entire_transport=search_entire_transport)
            except ValueError as stop_error:
                failures.append(str(stop_error))
                continue
            if best is None or candidate[-1] < best[-1]:
                best = candidate
            if best[-1] == 0:
                break
        if best is None:
            raise ValueError(f"Moving route: {rolling_error}. Stopped routes: {'; '.join(failures)}") from rolling_error
        plan,stride,events,finished,lost = best
        if lost:
            plan, lost = repair_stopped_route_support(plan, events, finished, support_model,
                                                     object_vertices_cm=object_vertices_cm)
            if lost and not keep_aligned_preview:
                raise ValueError(f"The stopped route loses calibrated support in {lost} intervals") from rolling_error
        if floor_cm:
            plan = _translate_packet(plan, np.broadcast_to(ground[0], (len(plan["world"]), 3)))
        return plan, stride, dict(mode="stopped", events=events, reason=str(rolling_error),
                                  isolated_turn=False, unsupported_intervals=lost)
    return plan, stride, dict(mode="rolling", heading_change_degrees=float(angles.sum()), isolated_turn=False)


def stopped_turn(packet, source, support_model, travel, turn_degrees, *, stance_frame=None,
                 pivot_xy_cm=None):
    """Turn about a settled stance using the retarget leg solver.

    Start with a pose observed during transport. Hold one foot through each
    swing and rotate the loaded upper body about the stance centre. The
    object uses the same source frame and rigid placement as the upper body.
    """
    from moveanyx.retarget.support_posture import Leg, SIDES, foot, mat, source_leg

    angle=np.radians(turn_degrees)
    if not np.isfinite(angle) or not 0.<abs(angle)<=np.pi:
        raise ValueError("A stopped turn must change heading by at most 180 degrees")
    fps=float(packet["fps"])
    world=np.asarray(packet["world"])
    feet=measure_soles(packet,support_model)
    first,last=travel
    _,_,length,planted,_,_,_,_,_=_observe(world,packet["objects"],feet,travel,
        fps=fps,floor_cm=0.)
    static=_static_roots(world,packet.get("parents"))
    root=np.flatnonzero(~static)[0]
    window=np.arange(first,last+1)
    if "contact_flags" in packet:
        grasp=np.asarray(packet["contact_flags"],dtype=bool).any(axis=1)
        window=window[grasp[window]]
    if not len(window):
        raise ValueError("A loaded turn requires an observed grasp during transport")
    lowest=feet[window,...,2].min(axis=2)
    sole_axis=feet[window,:,-1]-feet[window,:,0]
    balance=np.linalg.norm(world[window,root,:2]-feet[window,:,:,:2].mean(axis=(1,2)),axis=1)
    score=(np.abs(lowest).sum(axis=1)+np.abs(sole_axis[...,2]).sum(axis=1)
           +.15*balance+length*(~planted[window]).sum(axis=1))
    frame=int(window[np.argmin(score)]) if stance_frame is None else int(stance_frame)
    if frame not in window:
        raise ValueError("Turn stance must be a loaded pose in the transport phase")
    foot_bones=[foot(packet,support_model,side)[0] for side in SIDES]
    ankle=world[frame,foot_bones,:3]
    reference_rotation=mat(world[frame,foot_bones,3:7])
    pivot=world[frame,root,:3].copy()
    pivot[:2]=feet[frame,:,:,:2].mean(axis=(0,1)) if pivot_xy_cm is None else pivot_xy_cm
    pivot[2]=0.

    # Use alternating pairs of steps. Limiting foot-to-foot heading change
    # keeps the swing within the stance width instead of crossing the legs.
    step_pairs=int(np.ceil(abs(turn_degrees)/45.))
    if pivot_xy_cm is not None:
        radius = np.linalg.norm(ankle[:, :2] - pivot[:2], axis=1).max()
        step_pairs = max(step_pairs, int(np.ceil(radius * abs(angle) / (1.5 * length))))
    steps=2*step_pairs
    step_frames=max(8,round(.42*fps))
    hold=max(2,round(.16*fps))
    time=np.full((2*hold+steps*step_frames+1,),angle)
    time[:hold]=0.
    n=len(time)
    initial_gap=np.maximum(.12,feet[frame,:,:,2].min(axis=1))
    landing_gap=np.minimum(initial_gap,.025*length)
    gap=np.broadcast_to(initial_gap,(n,2)).copy()
    target=np.broadcast_to(ankle,(n,2,3)).copy()
    sole_yaw=np.zeros((n,2))
    shift=np.zeros((n,3))
    airborne=np.zeros((n,2),dtype=bool)
    last_targets=ankle.copy()
    last_angles=np.zeros(2)
    last_gaps=initial_gap.copy()
    stance_width=np.linalg.norm(ankle[1,:2]-ankle[0,:2])
    lead=int(np.argmax(initial_gap)) if initial_gap.max()>.05*length else int(angle>0.)
    for step in range(steps):
        side=(lead+step)%2
        support=1-side
        section=slice(hold+step*step_frames,hold+(step+1)*step_frames)
        phase=np.arange(step_frames)/step_frames
        u=phase**2*(3.-2.*phase)
        lift=np.sin(np.pi*phase)**2
        a0,a1=angle*np.array([step,step+1])/steps
        landing_angle=angle*min(step+2,steps)/steps
        goal=pivot+Rotation.from_rotvec([0.,0.,landing_angle]).apply(ankle[side]-pivot)
        target[section]=last_targets
        target[section,side]=(1.-u[:,None])*last_targets[side]+u[:,None]*goal
        sole_yaw[section]=last_angles
        sole_yaw[section,side]=(1.-u)*last_angles[side]+u*landing_angle
        gap[section]=last_gaps
        gap[section,side]=(1.-u)*last_gaps[side]+u*landing_gap[side]+.14*length*lift
        airborne[section,side]=lift>1.e-3
        time[section]=a0+(a1-a0)*u
        weight=last_targets[support,:2]-pivot[:2]
        shift[section,:2]=lift[:,None]*weight*min(.25, .12*stance_width/max(np.linalg.norm(weight),1.e-6))
        last_angles[side]=landing_angle
        last_targets[side]=goal
        last_gaps[side]=landing_gap[side]
    target[-hold-1:]=last_targets
    sole_yaw[-hold-1:]=last_angles
    gap[-hold-1:]=last_gaps

    rotations=Rotation.from_rotvec(time[:,None]*[0.,0.,1.])
    placement=pivot-rotations.apply(pivot)+shift
    rotations_copies=Rotation.from_quat(np.repeat(rotations.as_quat(),(~static).sum(),axis=0))
    body=np.broadcast_to(world[frame],(n,*world.shape[1:])).copy()
    body[:,~static,:3]=np.einsum("tij,kj->tki",rotations.as_matrix(),world[frame,~static,:3])+placement[:,None]
    body[:,~static,3:7]=(rotations_copies*Rotation.from_quat(
        np.tile(world[frame,~static,3:7],(n,1)))).as_quat().reshape(n,-1,4)
    prop=np.repeat(packet["objects"][frame:frame+1],n,axis=0)
    prop[:,:3]=rotations.apply(prop[:,:3])+placement
    prop[:,3:7]=(rotations*Rotation.from_quat(prop[:,3:7])).as_quat()
    clock=np.full(n,packet["source_frames"][frame],dtype=int)
    input_clock=np.full(n,np.asarray(packet.get("input_frames",packet["source_frames"]))[frame],dtype=int)
    source_placement=np.asarray(packet.get("placement_cm",np.zeros((len(world),3))))[frame]
    playback_placement=placement+rotations.apply(source_placement)
    seed=dict(names=packet["names"],parents=packet["parents"],fps=fps,world=body,objects=prop,
        input_frames=input_clock,source_frames=clock,blend_frames=clock.copy(),blend_alpha=np.zeros(n),
        placement_cm=playback_placement,yaw_degrees=np.degrees(time))
    if "qpos" in packet:
        seed["qpos"]=np.repeat(packet["qpos"][frame:frame+1],n,axis=0)
    sample=dict(source,positions=np.repeat(source["positions"][frame:frame+1],n,axis=0))
    result=dict(seed,world=body.copy())
    if "qpos" in seed:
        result["qpos"]=seed["qpos"].copy()
    for side,name in enumerate(SIDES):
        leg=Leg(seed,support_model,name,source_leg(sample,name))
        leg.goals(seed,sample,1.)
        leg.goalR=Rotation.from_rotvec(sole_yaw[:,side,None]*[0.,0.,1.]).as_matrix()@reference_rotation[side]
        leg.xy=target[:,side,:2].copy()
        leg.gap=gap[:,side]
        leg.ankle_z=leg.gap-(leg.goalR[:,2]@leg.v.T).min(axis=1)
        leg.plant=(~airborne[:,side]).astype(float)
        leg.stance=leg.plant
        leg.knee=body[:,leg.k,:3]
        leg.clear_object(seed,sample,1.)
        leg.solve()
        leg.avoid()
        leg.write(result)
    result.pop("qpos",None)
    soles=measure_soles(result,support_model)
    supported=_observe(result["world"],prop,soles,(0,n-1),fps=fps,floor_cm=0.)[-1]
    return result,dict(source_frame=frame,steps=steps,frames=n,
        pivot="stance" if pivot_xy_cm is None else "object_centre",
        unsupported_intervals=int(np.count_nonzero(~supported)),
        minimum_sole_cm=float(soles[...,2].min()),heading_change_degrees=float(turn_degrees))
