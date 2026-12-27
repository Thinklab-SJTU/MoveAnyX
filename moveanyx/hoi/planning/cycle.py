"""Place and splice final UE poses without solving the limbs again.

All geometry is in cm on a level floor. A cycle [begin, end) joins two
observations of the same stance. Its end sample stays in the exit motion.
"""
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Stride:
    begin: int
    end: int
    stance: int
    advance_xy: tuple[float, float]
    seam_cm: float
    velocity_cm_s: float
    angle_deg: float
    angular_velocity_rad_s: float
    fade_frames: int = 0
    support_points: tuple[int, ...] = ()


def _static_roots(world, parents):
    """Exclude stationary coordinate roots from physical motion continuity."""
    if parents is None:
        return np.zeros(world.shape[1], dtype=bool)
    parent = np.asarray(parents, dtype=int)
    if parent.shape != (world.shape[1],):
        raise ValueError("Pose hierarchy does not match the display skeleton")
    has_children = np.isin(np.arange(len(parent)), parent[parent >= 0])
    stationary = (np.max(np.linalg.norm(world[..., :3] - world[0, :, :3], axis=-1), axis=0) < 1.e-5)
    stationary &= np.min(np.abs(np.sum(world[..., 3:7] * world[0, :, 3:7], axis=-1)), axis=0) > 1.-1.e-9
    return (parent < 0) & has_children & stationary


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def _pose_tracks(world, objects):
    bones, prop = np.asarray(world), np.asarray(objects)
    if (bones.ndim != 3 or not len(bones) or not bones.shape[1] or bones.shape[2] != 10
            or prop.shape not in ((len(bones), 7), (len(bones), 10))):
        raise ValueError("Need aligned world bones and one object per frame")
    for track in (bones, prop):
        if (track.dtype.kind != 'f' or not np.isfinite(track).all()
                or not np.allclose(np.linalg.norm(track[..., 3:7], axis=-1), 1., atol=1.e-5)
                or np.any(track[..., 7:] <= 0)):
            raise ValueError("Invalid UE pose")
    return bones, prop


def _sole_track(vertices, forward, basis, origin):
    """Sort material points once in the shoe frame, independent of world yaw."""
    local = np.asarray(vertices, float)
    if (local.ndim != 2 or local.shape[1] != 3 or len(local) < 2
            or not np.isfinite(local).all()):
        raise ValueError("Invalid sole calibration")
    longitudinal = local @ forward
    if not np.isfinite(longitudinal).all() or np.ptp(longitudinal) <= 0.:
        raise ValueError("Missing heel-to-forefoot extent")
    return local[longitudinal.argsort()] @ basis.transpose(0, 2, 1) + origin[:, None, :]


def _paired_clouds(clouds):
    # Repeat the last material point for unequal shoe hulls. Only min/max
    # reductions and the two longitudinal endpoints enter the support test.
    size = max(c.shape[1] for c in clouds)
    return np.stack([np.pad(c, ((0, 0), (0, size-c.shape[1]), (0, 0)), mode="edge")
                     for c in clouds], axis=1)


def measure_soles(packet, support_model):
    """Project the frozen retarget calibration onto its final display poses."""
    from moveanyx.retarget.support_posture import SIDES, foot

    # The display packet omits mechanical drivers after rigid placement.
    # Select the existing retarget geometry by the calibrated links, since
    # projecting those material points needs transforms alone.
    physical = packet
    if "qpos" not in packet and any(key.startswith("left_foot@") for key in support_model):
        physical = dict(packet, qpos=None)
    clouds = []
    for side in SIDES:
        index, vertices, axes = foot(physical, support_model, side)
        joint = packet["world"][:, index]
        basis = Rotation.from_quat(joint[:, 3:7]).as_matrix()
        clouds.append(_sole_track(vertices, axes[:, 0], basis, joint[:, :3]))
    return _paired_clouds(clouds)


def profiled_soles(fk_m, *, rig, links, sole_vertices_m):
    """Return UE world cm points from the very same FK used for pose export.

    Supply the left/right link names and their link-local hulls in metres.
    The rest stance defines forward in the right-handed FK frame.
    """
    fk, rest = np.asarray(fk_m, float), np.asarray(rig.rest, float)
    if (fk.ndim != 4 or not len(fk) or fk.shape[1:] != (len(rig.names), 4, 4)
            or rest.shape != fk.shape[1:] or len(links) != 2 or len(sole_vertices_m) != 2):
        raise ValueError("Expected aligned FK and paired sole calibrations")
    left, right = (list(rig.names).index(link) for link in links)
    forward = np.cross(rest[left, :3, 3] - rest[right, :3, 3], [0., 0., 1.])
    clouds = []
    for index, vertices in zip((left, right), sole_vertices_m, strict=True):
        local_forward = rest[index, :3, :3].T @ forward
        joint = fk[:, index]
        clouds.append(_sole_track(vertices, local_forward, joint[:, :3, :3], joint[:, :3, 3]))
    return _paired_clouds(clouds) * [100., -100., 100.]


def _world_soles(packet, support_model, soles):
    if (support_model is None) == (soles is None):
        raise ValueError("Supply a sole calibration or measured points, not both or neither")
    return measure_soles(packet, support_model) if soles is None else soles


def _supported_travel_fraction(feet, travel, fps, displacement):
    """Allocate a small route correction within the native rolling-foot motion.

    The same sole geometry and speed bound used for support observation define
    the feasible displacement of every original frame interval. Smooth the
    resulting correction rate while keeping the exact requested displacement.
    """
    from scipy.optimize import LinearConstraint, minimize

    first, last = travel
    amount = float(np.linalg.norm(displacement))
    if amount < 1.e-9:
        return None
    direction = np.r_[displacement / amount, 0.]
    samples = feet[first:last+1]
    length = float(np.median(np.linalg.norm(feet[:, :, -1]-feet[:, :, 0], axis=-1)))
    low = np.abs(samples[..., 2]) <= .05 * length
    delta = np.diff(samples, axis=0)
    speed = .30 * length / fps
    along = delta @ direction
    squared = np.sum(delta**2, axis=-1)
    original_contact = low[:-1] & low[1:] & (squared <= speed**2)
    remaining = np.sqrt(np.maximum(speed**2 - squared + along**2, 0.)) - along
    capacity = np.max(np.where(original_contact, np.maximum(remaining-1.e-7, 0.), 0.), axis=(1, 2))
    if capacity.sum() < amount:
        return None
    intervals = last-first
    time = np.linspace(0., 1., intervals+1)
    preferred = amount * np.diff(time*time*(3.-2.*time))

    def loss(increments):
        change = increments-preferred
        rate = np.diff(np.r_[0., increments, 0.])
        gradient = 2.*change + 8.*(rate[:-1]-rate[1:])
        return float(change@change+4.*(rate@rate)), gradient

    result = minimize(loss, capacity * amount / capacity.sum(), jac=True,
        method="SLSQP", bounds=list(zip(np.zeros(intervals), capacity, strict=True)),
        constraints=LinearConstraint(np.ones((1, intervals)), amount, amount),
        options={"ftol": 1.e-10, "maxiter": 200})
    if not result.success or abs(result.x.sum()-amount) > 1.e-6:
        return None
    fraction = np.ones(len(feet))
    fraction[:first+1] = 0.
    fraction[first+1:last] = np.cumsum(result.x)[:-1] / amount
    return fraction


def warp_travel_distance(packet, travel, local_centre_cm, target_distance_cm, *, support_model=None):
    """Change the horizontal travel of a native clip before refitting support.

    Both bookends keep their exact relative transforms. The object and the
    physical body move together, and the unscaled object mesh is untouched.
    The returned per-frame placement is also the UE prop playback offset.
    """
    bones,objects = _pose_tracks(packet["world"],packet["objects"])
    first,last = travel
    local = np.asarray(local_centre_cm,float)
    if not 0 <= first < last < len(bones) or local.shape != (3,):
        raise ValueError("Invalid original travel or object centre")
    ends = objects[[0,-1]]
    local = local*ends[:,7:] if objects.shape[1] == 10 else local
    centres = ends[:,:3]+Rotation.from_quat(ends[:,3:7]).apply(local)
    delta = centres[1,:2]-centres[0,:2]
    distance = np.linalg.norm(delta)
    if not np.isfinite(target_distance_cm) or min(distance,target_distance_cm) <= 0.:
        raise ValueError("The scene task needs nonzero finite travel")
    if abs(target_distance_cm-distance) > .5*distance:
        raise ValueError("The native clip needs a different whole-cycle count before stride adaptation")
    time = np.clip((np.arange(len(bones))-first)/(last-first),0.,1.)
    fraction = time*time*(3.-2.*time)
    displacement = delta*(target_distance_cm/distance-1.)
    if support_model is not None:
        supported = _supported_travel_fraction(measure_soles(packet,support_model),travel,
                                                float(packet["fps"]),displacement)
        if supported is not None:
            fraction = supported
    shift = np.column_stack((fraction[:,None]*displacement,np.zeros(len(bones))))
    return _translate_packet(packet, shift)


def _translate_packet(packet, shift):
    world,prop = packet["world"].copy(),packet["objects"].copy()
    world[:,~_static_roots(world,packet.get("parents")),:3] += shift[:,None,:]
    prop[:,:3] += shift
    warped = dict(packet,world=world,objects=prop,
                  placement_cm=np.asarray(packet.get("placement_cm",np.zeros_like(shift)))+shift)
    if "qpos" in packet:
        warped["qpos"] = packet["qpos"].copy()
        warped["qpos"][:,:3] += shift*[.01,-.01,.01]
    return warped


def stabilize_travel_translation(packet, support_model, travel, *, floor_cm=0.,
                                 object_vertices_cm=None, contact_refinements=0, _contact_seed=None):
    """Correct small common contact drift while retaining the native pose.

    Each interval is constrained by the actual low material points of both
    soles. A least-displacement contact supplies a feasible velocity disc
    for the whole body and prop. The smooth correction closes at zero at
    both ends, so the pickup, placement and requested route endpoints stay
    exact. A vertical correction is allowed only with verified object-floor
    clearance and the calibrated sole height constraints. Short repair
    windows can reselect contacts when the initial choices conflict.
    """
    from scipy.optimize import Bounds, NonlinearConstraint, minimize
    from scipy.sparse import csr_matrix, diags, eye, kron

    feet=measure_soles(packet,support_model)
    first,last=travel
    fps=float(packet["fps"])
    _,_,length,_,still_speed,_,_,_,continuous=_observe(
        packet["world"],packet["objects"],feet,travel,
        fps=fps,floor_cm=floor_cm)
    before=int(np.count_nonzero(~continuous[first:last]))
    report=dict(applied=False,original_unsupported_intervals=before,unsupported_intervals=before,
                maximum_correction_cm=0.)
    if not before:
        return packet,report

    samples=feet[first:last+1]
    n=last-first
    delta=np.diff(samples,axis=0).reshape(n,-1,3)
    gap=samples[...,2]-floor_cm
    low=np.abs(gap)<=.05*length
    correction_limit=.15*length
    limit=still_speed/fps
    low_pair=(low[:-1]&low[1:]).reshape(n,-1)
    feasible=low_pair&(np.abs(delta[...,2])<limit)
    radius=np.sqrt(np.maximum(limit**2-delta[...,2]**2,0.))
    dimension=2
    if object_vertices_cm is not None and not feasible.any(axis=1).all():
        prop=packet["objects"][first:last+1]
        vertices=np.asarray(object_vertices_cm,float)
        scale=prop[:,None,7:10] if prop.shape[1]==10 else 1.
        height=np.einsum("ti,tvi->tv",Rotation.from_quat(prop[:,3:7]).as_matrix()[:,2],
                         np.broadcast_to(vertices[None]*scale,(n+1,len(vertices),3)))
        prop_gap=height.min(axis=1)+prop[:,2]-floor_cm
        airborne=prop_gap>2.5
        clear=airborne[:-1]&airborne[1:]
        near=np.abs(gap)<=.05*length+correction_limit
        needs_vertical=~feasible.any(axis=1)&clear
        recoverable=(near[:-1]&near[1:]).reshape(n,-1)&needs_vertical[:,None]
        has_low_contact=(low_pair&needs_vertical[:,None]).any()
        if has_low_contact or recoverable.any():
            dimension=3
            feasible=low_pair&(clear[:,None]|(np.abs(delta[...,2])<limit))
            if not has_low_contact:
                feasible|=recoverable
            radius=np.full_like(radius,limit)
            # A slowly moving point above the active sole cannot provide
            # contact if reaching the floor would push another point into it.
            minimum=gap.min(axis=(1,2))
            z_min=np.maximum(-np.minimum(np.maximum(minimum,0.),np.maximum(prop_gap,0.)),
                             -correction_limit)
            z_max=np.where(airborne,.05*length,0.)
            z_min[~airborne]=0.
            z_min[[0,-1]]=z_max[[0,-1]]=0.
            point_height=gap.reshape(n+1,-1)
            point_min=np.maximum(z_min[:,None],-.05*length-point_height)
            point_max=np.minimum(z_max[:,None],.05*length-point_height)
            reachable=point_min<=point_max
            feasible&=reachable[:-1]&reachable[1:]
            vertical_min=delta[...,2]+point_min[1:]-point_max[:-1]
            vertical_max=delta[...,2]+point_max[1:]-point_min[:-1]
            feasible&=(vertical_min<limit)&(vertical_max>-limit)
    # Choose the least disruptive velocity correction over every material
    # point, including heel-to-forefoot roll and changes of supporting foot.
    required=np.linalg.norm(delta[...,:dimension],axis=-1)-radius
    if _contact_seed is not None and dimension==3:
        # Reconsider neighbouring contacts against the same proposed motion
        # when independently chosen points cannot share a feasible shift.
        velocity=np.diff(_contact_seed,axis=0)
        height=_contact_seed[:,2,None]
        height_error=np.maximum(np.maximum(point_min-height,height-point_max),0.)
        speed_error=np.linalg.norm(delta+velocity[:,None,:],axis=-1)-limit
        required=np.maximum(speed_error,0.)+height_error[:-1]+height_error[1:]
    points=np.argmin(np.where(feasible,required,np.inf),axis=1)
    intervals=np.flatnonzero(feasible.any(axis=1))
    if not len(intervals) or n < 2:
        return packet,report
    centre=-delta[intervals,points[intervals],:dimension]
    bound=radius[intervals,points[intervals]]*.999

    # Solve for interior positions. The two fixed endpoints enforce closure,
    # and velocity and acceleration involve only adjacent samples.
    step=diags((1.,-1.),(0,-1),shape=(n,n-1),format="csr")
    accel=diags((1.,-1.),(0,-1),shape=(n+1,n),format="csr")@step
    stiffness=2.*(step.T@step+.12*eye(n-1)+4.*(accel.T@accel))
    axes=eye(dimension,format="csr")
    hessian=kron(stiffness,axes,format="csr")
    contact=kron(step[intervals,:],axes,format="csr")
    lower=np.full((n-1,dimension),-np.inf)
    upper=np.full((n-1,dimension),np.inf)
    if dimension==3:
        for t in intervals:
            for frame in (t,t+1):
                z_min[frame]=max(z_min[frame],point_min[frame,points[t]])
                z_max[frame]=min(z_max[frame],point_max[frame,points[t]])
        lower[:,2],upper[:,2]=z_min[1:-1],z_max[1:-1]
    if np.any(lower>upper):
        return packet,report

    lo,hi=lower.ravel(),upper.ravel()
    free=lo!=hi
    fixed=np.where(free,0.,lo)
    linear=(hessian@fixed)[free]
    hessian=hessian[free,:][:,free]
    target=centre.ravel()-contact@fixed
    contact=contact[:,free]
    rows=np.repeat(np.arange(len(intervals)),dimension)
    columns=np.arange(len(rows))

    def objective(pos):
        gradient=hessian@pos
        return float(pos@(.5*gradient+linear)),gradient+linear

    def constraint(pos):
        error=(contact@pos-target).reshape(-1,dimension)
        return bound**2-np.sum(error**2,axis=1)

    def jacobian(pos):
        error=contact@pos-target
        return csr_matrix((-2.*error,(rows,columns)),shape=(len(intervals),len(rows)))@contact

    def curvature(pos, multiplier):
        return contact.T@diags(-2.*np.repeat(multiplier,dimension))@contact

    result=minimize(objective,np.clip(np.zeros(free.sum()),lo[free],hi[free]),
        jac=True,hess=lambda _:hessian,method="trust-constr",bounds=Bounds(lo[free],hi[free]),
        constraints=[NonlinearConstraint(constraint,0.,np.inf,jac=jacobian,hess=curvature)],
        options={"maxiter":420,"gtol":1.e-8,"sparse_jacobian":True,
                 "initial_barrier_parameter":1.e-4,"initial_barrier_tolerance":1.e-4})
    fixed[free]=result.x
    displacement=fixed.reshape(n-1,dimension)
    maximum=np.linalg.norm(displacement,axis=1).max()
    report["support_constraint_residual_cm2"]=float(np.minimum(constraint(result.x),0.).min())
    if not np.isfinite(displacement).all():
        report["proposed_correction_cm"]=float(maximum)
        return packet,report
    if dimension==3 and contact_refinements>0 and result.constr_violation>1.e-7:
        seed=np.vstack((np.zeros((1,3)),displacement,np.zeros((1,3))))
        candidate,refined=stabilize_travel_translation(packet,support_model,travel,floor_cm=floor_cm,
            object_vertices_cm=object_vertices_cm,contact_refinements=contact_refinements-1,
            _contact_seed=seed)
        if refined["applied"]:
            return candidate,refined
    if maximum > correction_limit:
        # Retain the usable part of a correction that exceeds the local
        # placement radius. Projection leaves both locked endpoints fixed.
        norms = np.linalg.norm(displacement, axis=1, keepdims=True)
        displacement *= correction_limit / np.maximum(norms, correction_limit)
    shift=np.zeros((len(feet),3))
    shift[first+1:last,:dimension]=displacement
    if np.any(displacement<lower-1.e-6) or np.any(displacement>upper+1.e-6):
        return packet,report
    candidate=_translate_packet(packet,shift)
    corrected=measure_soles(candidate,support_model)
    observed=_observe(candidate["world"],candidate["objects"],corrected,travel,
        fps=fps,floor_cm=floor_cm)[-1]
    after=int(np.count_nonzero(~observed[first:last]))
    old_steps=np.linalg.norm(np.diff(samples,axis=0),axis=-1)
    new_steps=np.linalg.norm(np.diff(corrected[first:last+1],axis=0),axis=-1)
    report.update(proposed_correction_cm=float(maximum),
                  proposed_unsupported_intervals=after,
                  peak_step_change_cm=float(new_steps.max()-old_steps.max()),
                  p95_step_change_cm=float(np.percentile(new_steps,95)-np.percentile(old_steps,95)))
    if after>=before:
        return packet,report
    report.update(applied=True,unsupported_intervals=after,
                  maximum_correction_cm=float(np.linalg.norm(shift,axis=1).max()))
    return candidate,report


def _rolling_stance(legs, packet, source, scale):
    """Supply pose goals for a rolling foot to the existing support fitter.

    Integrate the no-slip displacement of the ankle from the full calibrated
    sole and its desired rotation. The existing contact anchor operates on
    this rolling coordinate, so the ankle can move while the shoe contacts
    the floor. Source ankle/toe velocities determine stance confidence.
    """
    from moveanyx.retarget.support_posture import banded_anchor, smooth

    for leg in legs:
        source_speed = np.linalg.norm(np.gradient(leg.src[:, 3:5, :2], axis=0), axis=-1).min(axis=1)
        threshold = .012 * leg.reach / leg.scale
        confidence = np.maximum(leg.plant, smooth(leg.stance / (1.+(source_speed/threshold)**4), .75))
        vertices = np.einsum("tij,pj->tpi", leg.goalR, leg.v)
        height = vertices[..., 2]-vertices[..., 2].min(axis=1, keepdims=True)
        resolution = .04 * np.linalg.norm(np.ptp(leg.v, axis=0))
        weights = np.exp(-(height[:-1]+height[1:])/(2.*resolution))
        weights /= weights.sum(axis=1, keepdims=True)
        contact = weights @ leg.v
        rolling_step = -np.einsum("tij,tj->ti",np.diff(leg.goalR,axis=0),contact)[:, :2]
        rolling = np.vstack((np.zeros((1,2)),np.cumsum(rolling_step,axis=0)))
        leg.xy = banded_anchor(leg.xy-rolling,confidence)+rolling
        leg.clear_object(packet,source,scale)


def repair_travel_support(packet, source, support_model, travel, *, object_vertices_cm=None):
    """Reuse the retarget support solver only when the authored travel loses support.

    The original bookends and object remain intact. The candidate is a display
    skeleton and is accepted only if calibrated support holds throughout travel.
    """
    from moveanyx.retarget.support_posture import fit_support

    fps = float(packet["fps"])
    first, last = travel
    packet,translation_report=stabilize_travel_translation(packet,support_model,travel)
    vertical_report=None
    if translation_report["unsupported_intervals"] and object_vertices_cm is not None:
        packet,vertical_report=stabilize_travel_translation(
            packet,support_model,travel,object_vertices_cm=object_vertices_cm)
    translated=translation_report["applied"] or bool(vertical_report and vertical_report["applied"])
    original = measure_soles(packet, support_model)
    continuous = _observe(packet["world"], packet["objects"], original, travel,
                          fps=fps, floor_cm=0.)[-1]
    before = int(np.count_nonzero(~continuous[first:last]))
    if not before:
        return packet, dict(applied=translated,
            method="root_translation" if translated else None,
            original_unsupported_intervals=translation_report["original_unsupported_intervals"],
            unsupported_intervals=0,translation=translation_report,clearance_translation=vertical_report)

    fade = max(1, min(round(.13 * fps), (last - first) // 4))
    index = np.arange(first + 1, last)
    envelope = np.minimum(1., np.minimum(index - first, last - index) / fade)
    missed = np.flatnonzero(~continuous[first:last]) + first
    nearby = np.unique(np.r_[missed, missed + 1])
    right = np.searchsorted(nearby, index)
    distance = np.minimum(
        np.abs(index-nearby[np.maximum(0,right-1)]),
        np.abs(index-nearby[np.minimum(right,len(nearby)-1)]))
    local = np.minimum(envelope, np.maximum(0., 1.-distance/(2.*fade)))
    envelopes = [("local", local)]
    if not np.array_equal(envelope, local):
        envelopes.append(("transport", envelope))
    minimum = float(original[first:last+1,...,2].min())
    best, count, method = packet, before, None
    native_seed = packet
    reasons = []
    attempts = []
    for index_pass, stance in enumerate((None, _rolling_stance, _rolling_stance)):
        if index_pass == 2 and (count == before or count > .10*(last-first)):
            break
        try:
            fitted, _ = fit_support(native_seed if index_pass == 2 else packet,
                                    source, support_model, stance=stance)
            np.testing.assert_array_equal(fitted["objects"], packet["objects"])
            label = "rolling_foot" if stance is not None else "retarget_support"
            for scope, blend in envelopes:
                active = blend > 0.
                frames = index[active]
                if not len(frames):
                    continue
                weight = blend[active]
                weight = weight * weight * (3.-2.*weight)
                world = packet["world"].copy()
                world[frames] = _blend_local(world[frames], fitted["world"][frames],
                                             weight, packet["parents"])
                # Blended display poses no longer share the native driver clock.
                candidate = {key: value for key, value in packet.items()
                             if key not in ("qpos", "finger_angles", "finger_joint_names")}
                candidate["world"] = world
                corrected = measure_soles(candidate, support_model)
                support = _observe(world, candidate["objects"], corrected, travel,
                                   fps=fps, floor_cm=0.)[-1]
                after = int(np.count_nonzero(~support[first:last]))
                steps = np.linalg.norm(np.diff(corrected[first:last+1],axis=0),axis=-1)
                step, p95 = steps.max(), np.percentile(steps,95)
                bottom = corrected[first:last+1,...,2].min()
                attempts.append(dict(method=label,scope=scope,unsupported_intervals=after,
                                     maximum_step_cm=float(step),p95_step_cm=float(p95),
                                     minimum_height_cm=float(bottom)))
                if after < count and bottom >= min(minimum, 0.)-1.e-6:
                    best, count = candidate, after
                    method = label
                    native_seed = fitted
                if not count:
                    break
            if not count:
                break
        except ValueError as exc:
            reasons.append(str(exc))
    if count and best is not packet:
        best,residual=stabilize_travel_translation(best,support_model,travel,
                                                 object_vertices_cm=object_vertices_cm)
        count=residual["unsupported_intervals"]
    else:
        residual=None
    return best, dict(applied=best is not packet or translated,
                      method=method or ("root_translation" if translated else None),
                      original_unsupported_intervals=translation_report["original_unsupported_intervals"],
                      unsupported_intervals=count,translation=translation_report,clearance_translation=vertical_report,
                      residual_translation=residual,attempts=attempts,reasons=reasons)


def _observe(world, objects, soles, travel, *, fps, floor_cm):
    """Measure support and motion across the entire inclusive travel interval.

    soles[t, side] holds material points ordered from heel to forefoot.
    The splice requires a stationary contact region of the calibrated sole.
    A rolling foot can support the intervening steps.
    """
    bones, prop = _pose_tracks(world, objects)
    feet = np.asarray(soles, float)
    first, last = travel
    n = len(bones)
    if (feet.ndim != 4 or feet.shape[:2] != (n, 2) or feet.shape[2] < 2
            or feet.shape[3] != 3 or not np.isfinite(feet).all()
            or not all(isinstance(t, (int, np.integer)) for t in (first, last))
            or not 0 <= first < last < n or not np.isfinite([floor_cm, fps]).all() or fps <= 0):
        raise ValueError("Invalid stride observations")
    axis = feet[:, :, -1] - feet[:, :, 0]
    lengths = np.linalg.norm(axis, axis=-1)
    if np.any(lengths <= 0.):
        raise ValueError("Heel and forefoot must be distinct")
    length = float(np.median(lengths))
    gap = feet[..., 2] - floor_cm
    low = np.abs(gap) <= .05 * length
    speeds = np.linalg.norm(np.diff(feet, axis=0), axis=-1) * fps
    still_speed = .30 * length
    still = speeds <= still_speed
    # A rolling foot has a real material footprint even when its heel is
    # raised. A single stationary vertex has no footprint for a splice.
    patch = low.copy()
    patch[1:] &= still
    patch[:-1] &= still
    high = np.max(feet, axis=2, where=patch[..., None], initial=-np.inf)
    bottom = np.min(feet, axis=2, where=patch[..., None], initial=np.inf)
    span = np.linalg.norm(np.maximum(high-bottom, 0.), axis=-1)
    planted = span >= .10 * lengths
    planted[:first] = planted[last+1:] = False
    # Each interval must have at least one stationary contact point.
    supported = (low[:-1] & low[1:] & still).any(axis=(1, 2))
    supported &= np.minimum(gap[:-1], gap[1:]).min(axis=(1, 2)) >= -.01 * length
    poses = np.concatenate((bones[..., :7], prop[:, None, :7]), axis=1)
    xyz, quat = poses[..., :3], poses[..., 3:7]
    return feet, axis, length, planted, still_speed, xyz, quat, patch, supported


def _seam_spin(quat, before, after, fps):
    """Largest change in angular velocity across the two sides of a splice."""
    prev, left, right, following = (
        Rotation.from_quat(quat[t]) for t in (before-1, before, after, after+1)
    )
    incoming = left * prev.inv()
    seam = right * left.inv()
    outgoing = following * right.inv()
    return fps * max((seam * incoming.inv()).magnitude().max(),
                     (seam * outgoing.inv()).magnitude().max())


def _strides(world, objects, soles, contact_flags, travel, *, fps, floor_cm, shorten=False,
             parents=None, allow_blend=False, remove_unsupported=False, protected=None,
             support_transition=False, preview_with_support_gaps=False):
    """Repeat adjacent plants, or remove a whole block between matching plants."""
    feet, _, length, planted, still_speed, xyz, quat, patch, continuous = _observe(
        world, objects, soles, travel, fps=fps, floor_cm=floor_cm)
    flags = np.asarray(contact_flags)
    if flags.shape != (len(feet), 2) or flags.dtype != bool:
        raise ValueError("Expected observed left and right contacts on the pose clock")
    physical = np.r_[~_static_roots(np.asarray(world), parents), True]
    xyz, quat = xyz[:, physical], quat[:, physical]
    support_breaks = np.r_[0, np.cumsum(~continuous)]
    grasped = flags.any(axis=1)
    grasp_breaks = np.r_[0, np.cumsum(~grasped)]
    may_blend = parents is not None and allow_blend and (not shorten or remove_unsupported)
    for side in range(2):
        runs = _runs(planted[:, side])
        # One physical stance can contain several separate full-plant
        # observations because the foot rolls. Consider all matching plants.
        # A cut can also reconnect a single stance across a support gap.
        for (a, b), (c, d) in combinations(runs, 2):
            if not remove_unsupported and not planted[b:c, 1-side].any():
                continue
            for i, j in product(range(a, b), range(c, d)):
                if protected is not None and j+1 > protected[0] and i-1 < protected[1]:
                    continue
                # Keep ordinary repeats continuously supported. Cuts and
                # diagnostic repeats select spans with measured support gaps.
                has_gaps = support_breaks[j] != support_breaks[i]
                if has_gaps != (remove_unsupported or preview_with_support_gaps):
                    continue
                if grasp_breaks[j+1] != grasp_breaks[i] or not np.array_equal(flags[i], flags[j]):
                    continue
                if np.array_equal(planted[i], planted[j]) != (not support_transition):
                    continue
                # Match the same supported material footprint at both phases.
                # The entire shoe must also match its pose and motion.
                common = patch[i, side] & patch[j, side]
                if common.sum() < 2 or np.linalg.norm(np.ptp(feet[i, side, common], axis=0)) < .10*length:
                    continue
                step = (feet[j, side, common] - feet[i, side, common]).mean(axis=0)
                step[2] = 0.
                transport = xyz[j, -1, :2] - xyz[i, -1, :2]
                if not remove_unsupported and (np.linalg.norm(step) < length or step[:2] @ transport <= 0.):
                    continue
                before, after, shift = (i-1, j, -step) if shorten else (j-1, i, step)
                if before < 1 or after+1 >= len(feet) or (shorten and i == travel[0]):
                    continue
                error = max(np.linalg.norm(xyz[j]-xyz[i]-step,axis=-1).max(),
                            np.linalg.norm(feet[j]-feet[i]-step,axis=-1).max())
                dot = np.abs(np.sum(quat[i] * quat[j], axis=-1))
                angle = np.degrees(2. * np.arccos(np.clip(dot.min(), 0., 1.)))
                limit=min((j-i)//4,i-travel[0],travel[1]-j) if may_blend else 0
                # Prefer a longer blend for larger pose differences.
                required=max(1.5*error/(2.*length),1.5*np.radians(angle)/2.)
                contacts = patch[i] & patch[j] & planted[i, :, None]
                drift = feet[after][contacts] + shift - feet[before][contacts]
                delta = xyz[after] + shift - xyz[before]
                neighbors = np.stack((xyz[before] - xyz[before-1], xyz[after+1] - xyz[after]))
                speed = np.linalg.norm(neighbors - delta, axis=-1).max() * fps
                shoe_delta = feet[after] + shift - feet[before]
                shoe_neighbors = np.stack((feet[before]-feet[before-1], feet[after+1]-feet[after]))
                speed = max(speed, np.linalg.norm(shoe_neighbors-shoe_delta, axis=-1).max()*fps)
                spin = _seam_spin(quat, before, after, fps)
                direct = (not support_transition and np.linalg.norm(drift, axis=-1).max() * fps <= still_speed
                          and error <= .10*length and angle <= 12.)
                cost = error / (.10*length) + speed / (2.*length) + angle / 12. + spin / 2.
                points = tuple(map(int, np.flatnonzero(common)))
                if direct:
                    yield cost, Stride(i, j, side, tuple(step[:2]), error, speed, angle, spin, 0, points)
                if may_blend:
                    # Both clips use the same material footprint at the
                    # seam. The outer overlap may enter or leave that stance.
                    # Keep this option even for a direct match. The actual
                    # composed samples can lose support at a sharp splice.
                    width = min(limit, max(2, int(np.ceil(required*fps/2.))))
                    if (width < 2 or not grasped[i-width:i+width+1].all()
                            or not np.array_equal(flags[i-width:i+width+1], flags[j-width:j+width+1])):
                        continue
                    yield cost, Stride(i, j, side, tuple(step[:2]), error, speed, angle, spin, width, points)


def select_stride(world, objects, soles, contact_flags, travel, *, fps, floor_cm=0.,
                  parents=None, allow_blend=False):
    choices = _strides(world, objects, soles, contact_flags, travel, fps=fps, floor_cm=floor_cm,
                       parents=parents, allow_blend=allow_blend)
    best = min(choices, key=lambda item: item[0], default=None)
    if best is None:
        raise ValueError("No supported, phase-matched stride with a continuous grasp")
    return best[1]


def _unblended_overlap(packet, stride):
    alpha = packet.get("blend_alpha")
    width = stride.fade_frames
    if alpha is None or not width:
        return True
    return not (np.any(alpha[stride.begin-width:stride.begin+width+1])
                or np.any(alpha[stride.end-width:stride.end+width+1]))


def clean_transport(packet, travel, support_model, *, floor_cm=0., preserve_stride=None,
                    object_vertices_cm=None):
    """Remove incompatible transport blocks between matching supported phases.

    Only the transport interval can be shortened. Keep the original entry
    and exit poses, source clock and prop geometry. An accepted cut must
    strictly decrease measured support loss and have a supported new seam.
    Preserve a validated stride for subsequent repetition whenever one exists.
    """
    current, interval = packet, tuple(travel)
    removed = []
    fps = float(packet["fps"])
    protected = None
    for _ in range(3):
        feet = measure_soles(current, support_model)
        first,last = interval
        _, _, length, planted, _, _, _, _, continuous = _observe(
            current["world"],current["objects"],feet,interval,fps=fps,floor_cm=floor_cm)
        before = np.count_nonzero(~continuous[first:last])
        if not before:
            break
        if not removed:
            if preserve_stride is None:
                try:
                    _, preserve_stride = plan_replay(current,travel=interval,support_model=support_model,
                                                     floor_cm=floor_cm,repetitions=2)
                except ValueError:
                    pass
            if preserve_stride is not None:
                margin = preserve_stride.fade_frames + 1
                protected = (preserve_stride.begin-margin,preserve_stride.end+margin)
        choices = _strides(current["world"],current["objects"],feet,current["contact_flags"],
            interval,fps=fps,floor_cm=floor_cm,shorten=True,parents=current.get("parents"),
            remove_unsupported=True,allow_blend=True,protected=protected)
        # A short cut can join very different poses. Test the closest
        # geometric matches first among cuts removing the same support loss.
        candidates = [(-int(np.count_nonzero(~continuous[s.begin:s.end])),
                       s.seam_cm/(.10*length)+s.angle_deg/12.,s.end-s.begin,s)
                      for _,s in choices if last-first-(s.end-s.begin) >= round(.5*fps)
                      and (protected is None or s.end+s.fade_frames+1 <= protected[0]
                           or s.begin-s.fade_frames-1 >= protected[1])
                      and _unblended_overlap(current,s)]
        best = None
        phase = np.cumsum(planted & ~np.vstack((np.zeros((1, 2), bool), planted[:-1])), axis=0)
        # Give different stance pairs a chance before trying several
        # nearly identical frames from the same two plants.
        distinct = {}
        for cut in sorted(candidates,key=lambda x:x[:3]):
            stride = cut[-1]
            side = stride.stance
            distinct.setdefault((side,phase[stride.begin,side],phase[stride.end,side]),cut)
        for _,_,period,stride in list(distinct.values())[:12]:
            candidate = _compose(current,stride,0,Rotation.identity(),np.zeros(3),support_model=support_model)
            span = (first,last-period)
            seam_window, = _seam_windows(stride,0,interval)
            begin,end = seam_window
            supported = _observe(candidate["world"],candidate["objects"],measure_soles(candidate,support_model),
                                 span,fps=fps,floor_cm=floor_cm)[-1]
            if stride.fade_frames and not supported[begin:end].all():
                candidate = _repair_blended_seams(candidate,stride,0,interval,support_model,floor_cm)
                supported = _observe(candidate["world"],candidate["objects"],measure_soles(candidate,support_model),
                                     span,fps=fps,floor_cm=floor_cm)[-1]
            after = np.count_nonzero(~supported[span[0]:span[1]])
            if (after < before and supported[begin:end].all()
                    and (best is None or after < best[0])):
                best = after,candidate,span,stride
                if after == 0:
                    break
        if best is None:
            break
        after,candidate,span,stride = best
        clock = np.asarray(current.get("source_frames",np.arange(len(feet))))
        removed.append(dict(start_frame=int(clock[stride.begin]),end_frame=int(clock[stride.end]),
                            frames=stride.end-stride.begin,support_before=int(before),support_after=int(after)))
        if protected is not None and stride.end < protected[0]:
            period = stride.end-stride.begin
            protected = (protected[0]-period, protected[1]-period)
        current,interval = candidate,span
    if removed and removed[-1]["support_after"]:
        first,last = interval
        continuous = _observe(current["world"],current["objects"],measure_soles(current,support_model),
                              interval,fps=fps,floor_cm=floor_cm)[-1]
        unlocked = [(first,last)] if protected is None else [
            (first,max(first,protected[0])),(min(last,protected[1]),last)]
        margin = max(1,round(.13*fps))
        repairs = []
        for lo,hi in unlocked:
            for start,end in _runs(~continuous[lo:hi]):
                window = (max(lo,lo+start-margin),min(hi,lo+end+margin))
                current,report = stabilize_travel_translation(current,support_model,window,
                    floor_cm=floor_cm,object_vertices_cm=object_vertices_cm,contact_refinements=2)
                if report["applied"]:
                    repairs.append(dict(window=window,**report))
        if repairs:
            removed[-1]["support_repairs"] = repairs
    return current,interval,removed


def plan_replay(packet, *, travel=None, soles=None, support_model=None, floor_cm=0., repetitions=1,
                yaw_degrees=0., translation_cm=(0., 0., 0.), preview_with_support_gaps=False):
    """Return source indices and world-space poses for rigid placement or a straight repeat.

    One pass samples the complete original track exactly once. Repetition adds
    whole cycles before the untouched exit. Every joint and the prop receive
    the same transform, preserving all relative poses and the grasp.
    Diagnostic callers can select a stride with source support gaps. Its new
    splices still have to meet the same material support check.
    """
    bones, prop = _pose_tracks(packet["world"], packet["objects"])
    fps = float(packet["fps"])
    translation = np.asarray(translation_cm, float)
    if (not isinstance(repetitions, (int, np.integer)) or repetitions < 1
            or translation.shape != (3,) or not np.isfinite(translation).all()
            or not np.isfinite(yaw_degrees)):
        raise ValueError("Expected positive whole passes and finite placement")
    turn = Rotation.from_euler("z", yaw_degrees, degrees=True)
    if repetitions > 1:
        soles = _world_soles(packet, support_model, soles)
        if travel is None or "contact_flags" not in packet:
            raise ValueError("Repeats require a travel interval and measured hand and sole contacts")
        parents = packet.get("parents")
        # If matching plant phases fail, a blend may keep one material
        # footprint planted while the other foot enters or leaves support.
        transitions = (False, True) if support_model is not None and parents is not None else (False,)
        for support_transition in transitions:
            candidates = _strides(bones, prop, soles, packet["contact_flags"], travel,
                                  fps=fps, floor_cm=floor_cm, parents=parents,
                                  allow_blend=support_model is not None, support_transition=support_transition,
                                  preview_with_support_gaps=preview_with_support_gaps)
            usable = [stride for _, stride in sorted(candidates, key=lambda item: item[0])
                      if _unblended_overlap(packet, stride)]
            # Check unmodified joins first. A low-ranked seam can still
            # have a feasible support correction.
            for repair in (False, True):
                for stride in usable:
                    if repair and (support_model is None or not stride.fade_frames):
                        continue
                    plan = _compose(packet, stride, repetitions, turn, translation, support_model=support_model)
                    if repair:
                        plan = _repair_blended_seams(plan, stride, repetitions, travel, support_model, floor_cm)
                    if _valid_seams(plan, stride, repetitions, travel, soles, support_model, floor_cm):
                        return plan, stride
        raise ValueError("No supported, phase-matched stride with a continuous grasp")
    return _compose(packet, None, repetitions, turn, translation, support_model=support_model), None


def plan_straight_replay(packet, *, travel, start_xy_cm, goal_xy_cm, local_centre_cm,
                         tolerance_cm, support_model=None, soles=None, floor_cm=0.):
    """Place a fresh clip by its mesh centre and insert or remove whole strides.

    The task supplies its own endpoint tolerance and the unscaled local mesh
    centre. The floor and native vertical motion are unchanged. Never bend a
    clip or slide a foot to absorb a leftover fraction of a stride.
    Supply a retarget support model or aligned UE world sole samples in cm,
    shaped (frames, left/right, heel-to-forefoot material points, XYZ).
    """
    bones, prop = _pose_tracks(packet["world"], packet["objects"])
    route = np.asarray([start_xy_cm, goal_xy_cm], float)
    local = np.asarray(local_centre_cm, float)
    if (route.shape != (2, 2) or local.shape != (3,) or not np.isfinite(route).all()
            or not np.isfinite(local).all() or not np.isfinite(tolerance_cm) or tolerance_cm < 0.):
        raise ValueError("Invalid straight route or object centre")
    ends = prop[[0, -1]]
    offsets = local * ends[:, 7:] if prop.shape[1] == 10 else local
    centres = ends[:, :3] + Rotation.from_quat(ends[:, 3:7]).apply(offsets)
    native = centres[1, :2] - centres[0, :2]
    target = route[1] - route[0]
    distance = np.linalg.norm(target)
    original = np.linalg.norm(native)
    if min(original, distance) <= 0.:
        raise ValueError("Expected nonzero travel")
    stride, extra, displacement = None, 0, native
    feet = _world_soles(packet, support_model, soles)
    fps = float(packet["fps"])
    if abs(distance - original) <= tolerance_cm:
        _observe(bones, prop, feet, travel, fps=fps, floor_cm=floor_cm)
    else:
        shorten = distance < original
        candidates = _strides(bones, prop, feet, packet["contact_flags"], travel,
                              fps=fps, floor_cm=floor_cm, shorten=shorten, parents=packet.get("parents"),
                              allow_blend=support_model is not None)
        matches = []
        for cost, candidate in candidates:
            step = np.asarray(candidate.advance_xy)
            length = np.linalg.norm(step)
            along = native @ step / length
            if along <= 0.:
                continue
            if shorten:
                # The candidate already spans the full block being removed.
                counts = (-1,)
            else:
                # Solve |native + k * step| = distance for adjacent integers.
                k = (np.sqrt(distance**2 - original**2 + along**2) - along) / length
                counts = (int(k), int(k)+1)
            for count in counts:
                vector = native + count*step
                if vector @ native <= 0.:
                    continue
                error = abs(np.linalg.norm(vector) - distance)
                if error <= tolerance_cm:
                    matches.append((cost, error, candidate, count, vector))
        usable = [match for match in sorted(matches, key=lambda item: item[:2])
                  if _unblended_overlap(packet, match[2])]
        for repair in (False, True):
            for _, _, stride, extra, displacement in usable:
                if repair and (support_model is None or not stride.fade_frames):
                    continue
                yaw = np.arctan2(target[1], target[0]) - np.arctan2(displacement[1], displacement[0])
                turn = Rotation.from_euler("z", yaw)
                shift = np.r_[route[0] - turn.apply(centres[0])[:2], 0.]
                count = 1+extra
                plan = _compose(packet, stride, count, turn, shift, support_model=support_model)
                if repair:
                    plan = _repair_blended_seams(plan, stride, count, travel, support_model, floor_cm)
                if _valid_seams(plan, stride, count, travel, feet, support_model, floor_cm):
                    return plan, stride
        raise ValueError("No continuous whole stride reaches the requested endpoint tolerance")
    yaw = np.arctan2(target[1], target[0]) - np.arctan2(displacement[1], displacement[0])
    turn = Rotation.from_euler("z", yaw)
    shift = np.r_[route[0]-turn.apply(centres[0])[:2], 0.]
    return _compose(packet, stride, 1+extra, turn, shift,
                    support_model=support_model), stride


def plan_adaptive_straight_replay(packet, *, travel, start_xy_cm, goal_xy_cm,
                                  local_centre_cm, tolerance_cm, support_model,
                                  floor_cm=0., object_vertices_cm=None):
    """Use the closest whole number of native strides, then fit its remainder."""
    parameters=dict(travel=travel,start_xy_cm=start_xy_cm,goal_xy_cm=goal_xy_cm,
                    local_centre_cm=local_centre_cm,tolerance_cm=tolerance_cm,
                    support_model=support_model,floor_cm=floor_cm)
    distance=float(np.linalg.norm(np.asarray(goal_xy_cm)-start_xy_cm))
    first,last=travel

    def supported(plan):
        span=(first,last+len(plan["world"])-len(packet["world"]))
        feet=measure_soles(plan,support_model)
        continuous=_observe(plan["world"],plan["objects"],feet,span,
            fps=plan["fps"],floor_cm=floor_cm)[-1]
        return continuous[span[0]:span[1]].all()

    try:
        exact,stride=plan_straight_replay(packet,**parameters)
        if supported(exact):
            return exact,stride
    except ValueError:
        pass

    prop=np.asarray(packet["objects"])
    ends=prop[[0,-1]]
    local=np.asarray(local_centre_cm,float)
    centre=ends[:,:3]+Rotation.from_quat(ends[:,3:7]).apply(
        local*ends[:,7:10] if prop.shape[1]==10 else local)
    native=centre[1,:2]-centre[0,:2]
    target=np.asarray(goal_xy_cm)-start_xy_cm
    original=np.linalg.norm(native)
    if min(original,distance)<=0.:
        raise ValueError("Expected a nonzero native and task route")
    candidates=[(abs(original-distance),None,1,native)]
    try:
        _,stride=plan_replay(packet,travel=travel,support_model=support_model,repetitions=2,
                             floor_cm=floor_cm)
    except ValueError:
        stride=None
    if stride is not None:
        step=np.asarray(stride.advance_xy)
        length=np.linalg.norm(step)
        along=native@step/length
        discriminant=distance**2-original**2+along**2
        if discriminant>=0.:
            k=(np.sqrt(discriminant)-along)/length
            for extra in set((int(np.floor(k)),int(np.ceil(k)))):
                if extra==0 or extra<-1:
                    continue
                vector=native+extra*step
                if vector@native>0.:
                    candidates.append((abs(np.linalg.norm(vector)-distance),stride,1+extra,vector))
    feet=measure_soles(packet,support_model)
    for error,stride,count,vector in sorted(candidates,key=lambda row:row[0]):
        yaw=np.arctan2(target[1],target[0])-np.arctan2(vector[1],vector[0])
        turn=Rotation.from_euler("z",yaw)
        shift=np.r_[np.asarray(start_xy_cm)-turn.apply(centre[0])[:2],0.]
        plan=_compose(packet,stride,count,turn,shift,support_model=support_model)
        if stride is not None and not _valid_seams(plan,stride,count,travel,feet,support_model,floor_cm):
            if not stride.fade_frames:
                continue
            plan = _repair_blended_seams(plan,stride,count,travel,support_model,floor_cm)
            if not _valid_seams(plan,stride,count,travel,feet,support_model,floor_cm):
                continue
        span=(first,last+len(plan["world"])-len(packet["world"]))
        if error>tolerance_cm:
            try:
                plan=warp_travel_distance(plan,span,local_centre_cm,distance,support_model=support_model)
            except ValueError:
                continue
        if not supported(plan):
            plan,_=stabilize_travel_translation(plan,support_model,span,floor_cm=floor_cm,
                                                object_vertices_cm=object_vertices_cm)
        if supported(plan):
            return plan,stride
    raise ValueError("No whole-stride placement with a supported route remainder")


def plan_straight_transport(packet, *, travel, support_model, floor_cm=0.,
                            object_vertices_cm=None, **route):
    """Resolve unsupported source intervals before fitting the route length."""
    parameters=dict(support_model=support_model,floor_cm=floor_cm,
                    object_vertices_cm=object_vertices_cm,**route)
    cleaned,interval,cuts=clean_transport(packet,travel,support_model,floor_cm=floor_cm,
                                         object_vertices_cm=object_vertices_cm)
    if cuts:
        try:
            plan,stride=plan_adaptive_straight_replay(cleaned,travel=interval,**parameters)
            return plan,stride,cleaned,cuts
        except ValueError:
            pass
    plan,stride=plan_adaptive_straight_replay(packet,travel=travel,**parameters)
    return plan,stride,packet,[]


def rounded_object_route(waypoints):
    """Round route corners while retaining straight endpoint tangents."""
    route=np.asarray(waypoints,float)
    if route.ndim!=2 or route.shape[1]!=2 or len(route)<2 or not np.isfinite(route).all():
        raise ValueError("Expected at least two finite XY route points")
    segments=np.diff(route,axis=0)
    lengths=np.linalg.norm(segments,axis=1)
    if np.any(lengths<=1.e-6):
        raise ValueError("Consecutive route points must differ")
    axes=segments/lengths[:,None]
    limits=lengths*.45
    limits[[0,-1]]=lengths[[0,-1]]*.85
    positions=[route[:1]]
    directions=[axes[:1]]
    phase=np.linspace(0.,1.,65)[:,None]
    for i,corner in enumerate(route[1:-1],1):
        span=min(limits[i-1],limits[i])
        a,b=corner-span*axes[i-1],corner+span*axes[i]
        if axes[i-1]@axes[i] < -.999:
            raise ValueError("A reversal needs a turnaround route with clearance")
        positions.append((1.-phase)**2*a+2.*phase*(1.-phase)*corner+phase**2*b)
        directions.append((1.-phase)*axes[i-1]+phase*axes[i])
    positions.append(route[-1:])
    directions.append(axes[-1:])
    xy=np.concatenate(positions)
    tangents=np.concatenate(directions)
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    yaw=np.unwrap(np.arctan2(tangents[:,1],tangents[:,0]))
    return xy,distance,yaw


def bend_replay(plan, travel, route, local_centre_cm, *, support_model,
                floor_cm=0., object_vertices_cm=None):
    """Map an assembled replay onto a smooth object-centre route.

    One planar rigid transform per sample moves the complete character and
    object. Before and after travel it is constant, preserving source
    manipulation. Source sample indices and prop scale stay unchanged.
    """
    from .hoi_nav_plan import _route_progress_from_roots

    xy,dist,yaw=route
    bones,prop=_pose_tracks(plan["world"],plan["objects"])
    first,last=travel
    if not 0<=first<last<len(prop):
        raise ValueError("Invalid transport frame range")
    local=np.asarray(local_centre_cm,float)
    centres=prop[:,:3]+Rotation.from_quat(prop[:,3:7]).apply(
        local*prop[:,7:10] if prop.shape[1]==10 else local)
    progress=_route_progress_from_roots(centres[first:last+1])
    direction=centres[-1,:2]-centres[0,:2]
    heading=np.arctan2(direction[1],direction[0])
    static=_static_roots(bones,plan.get("parents"))
    samples=progress*dist[-1]
    angles=np.interp(samples,dist,yaw)
    delta=np.pad(angles-heading,(first,len(prop)-last-1),mode="edge")
    rotations=Rotation.from_rotvec(delta[:,None]*[0.,0.,1.])
    axis=np.column_stack([np.interp(samples,dist,v) for v in xy.T])
    offsets=centres[[first,last]]-centres[[0,-1]]
    handoff=rotations[[first,last]].apply(offsets)[:,:2]
    u=progress[:,None]
    residual=centres[first:last+1]-(1.-u)*centres[first]-u*centres[last]
    # Keep local source sway and the two rigid handoff offsets.
    target=centres.copy()
    target[first:last+1,:2]=axis+(1.-u)*handoff[0]+u*handoff[1]+rotations[first:last+1].apply(residual)[:,:2]
    for section,index,point in ((slice(None,first),0,xy[0]),(slice(last+1,None),-1,xy[-1])):
        if len(centres[section]):
            target[section,:2]=point+rotations[index].apply(centres[section]-centres[index])[:,:2]
    translation=target-rotations.apply(centres)
    matrix=rotations.as_matrix()
    world=bones.copy()
    world[:,~static,:3]=np.einsum("tij,tkj->tki",matrix,bones[:,~static,:3])+translation[:,None,:]
    world[:,~static,3:7]=(Rotation.from_quat(np.repeat(rotations.as_quat(),(~static).sum(),axis=0))
        *Rotation.from_quat(bones[:,~static,3:7].reshape(-1,4))).as_quat().reshape(len(prop),-1,4)
    objects=prop.copy()
    objects[:,:3]=rotations.apply(prop[:,:3])+translation
    objects[:,3:7]=(rotations*Rotation.from_quat(prop[:,3:7])).as_quat()
    bent=dict(plan,world=world,objects=objects,
        yaw_degrees=np.asarray(plan["yaw_degrees"])+np.degrees(delta),
        placement_cm=rotations.apply(plan["placement_cm"])+translation)
    bent,report=stabilize_travel_translation(bent,support_model,travel,floor_cm=floor_cm,
                                            object_vertices_cm=object_vertices_cm)
    return bent,report


def plan_curved_replay(packet, *, travel, route_xy_cm, local_centre_cm, tolerance_cm,
                       support_model, floor_cm=0., object_vertices_cm=None, require_support=True):
    route=rounded_object_route(route_xy_cm)
    xy,dist,_=route
    parameters=dict(
        start_xy_cm=xy[0],goal_xy_cm=xy[0]+[dist[-1],0.],
        local_centre_cm=local_centre_cm,tolerance_cm=tolerance_cm,support_model=support_model,
        floor_cm=floor_cm,object_vertices_cm=object_vertices_cm)
    straight,stride,_,_=plan_straight_transport(packet,travel=travel,**parameters)
    span=(travel[0],travel[1]+len(straight["world"])-len(packet["world"]))
    plan,report=bend_replay(straight,span,route,local_centre_cm,support_model=support_model,
                             floor_cm=floor_cm,object_vertices_cm=object_vertices_cm)
    if require_support and report["unsupported_intervals"]:
        raise ValueError(f"Turn loses calibrated support in {report['unsupported_intervals']} intervals")
    return plan,stride


def _seam_windows(stride, repetitions, travel):
    period = stride.end - stride.begin
    first, last = travel[0], travel[1] + (repetitions-1)*period
    seams = [stride.begin] if not repetitions else [stride.begin + period*r for r in range(1, repetitions)]
    return [(max(first, seam-stride.fade_frames-1), min(last, seam+stride.fade_frames+1)) for seam in seams]


def _repair_blended_seams(plan, stride, repetitions, travel, support_model, floor_cm):
    """Reuse the bounded support correction inside the blend's locked endpoints."""
    for span in _seam_windows(stride, repetitions, travel):
        if span[0] < span[1]:
            plan, _ = stabilize_travel_translation(plan, support_model, span, floor_cm=floor_cm)
    return plan


def _valid_seams(plan, stride, repetitions, travel, soles, support_model, floor_cm):
    """Check the material support of the composed track, including blended frames."""
    if support_model is not None:
        feet = measure_soles(plan, support_model)
    else:
        turn = Rotation.from_euler("z", plan["yaw_degrees"], degrees=True)
        feet = soles[plan["input_frames"]] @ turn.as_matrix().T + plan["placement_cm"][:, None, None]
    period = stride.end - stride.begin
    first, last = travel[0], travel[1] + (repetitions-1)*period
    try:
        continuous = _observe(plan["world"], plan["objects"], feet, (first, last),
                              fps=plan["fps"], floor_cm=floor_cm)[-1]
    except ValueError:
        return False
    return all(continuous[begin:end].all() for begin, end in _seam_windows(stride, repetitions, travel))


def _blend_local(a, b, alpha, parents):
    """Interpolate local bone transforms, then reconstruct the skeleton."""
    parent = np.asarray(parents, dtype=int)
    if np.any(parent >= np.arange(len(parent))):
        raise ValueError("Expected parents before children")

    def local(world):
        result = world.copy()
        for i, j in enumerate(parent):
            if j < 0:
                continue
            inverse = Rotation.from_quat(world[:, j, 3:7]).inv()
            result[:, i, :3] = inverse.apply(world[:, i, :3] - world[:, j, :3]) / world[:, j, 7:10]
            result[:, i, 3:7] = (inverse * Rotation.from_quat(world[:, i, 3:7])).as_quat()
            result[:, i, 7:10] = world[:, i, 7:10] / world[:, j, 7:10]
        return result

    result = _lerp_pose(local(a), local(b), alpha[:, None, None])
    for i, j in enumerate(parent):
        if j < 0:
            continue
        basis = Rotation.from_quat(result[:, j, 3:7])
        result[:, i, :3] = basis.apply(result[:, i, :3] * result[:, j, 7:10]) + result[:, j, :3]
        result[:, i, 3:7] = (basis * Rotation.from_quat(result[:, i, 3:7])).as_quat()
        result[:, i, 7:10] *= result[:, j, 7:10]
    return result


def _lerp_pose(a, b, weight):
    result = a * (1.-weight) + b * weight
    qa, qb = a[..., 3:7], b[..., 3:7]
    qb = np.where(np.sum(qa * qb, axis=-1, keepdims=True) < 0., -qb, qb)
    q = qa * (1.-weight) + qb * weight
    result[..., 3:7] = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return result


def _compose(packet, stride, repetitions, turn, translation, *, support_model=None):
    bones, prop = np.asarray(packet["world"]), np.asarray(packet["objects"])
    names = np.asarray(packet["names"])
    if names.shape != (bones.shape[1],) or len(np.unique(names)) != len(names):
        raise ValueError("Expected the ordered names of all display bones")
    fps = float(packet["fps"])
    if not np.isfinite(fps) or fps <= 0.:
        raise ValueError("Invalid frame rate")
    indices = np.arange(len(bones))
    base_clock = np.asarray(packet.get("input_frames", indices))
    base_placement = turn.apply(np.asarray(packet.get("placement_cm", np.zeros((len(bones),3)))))
    if base_clock.shape != indices.shape or base_placement.shape != (len(bones),3):
        raise ValueError("Invalid underlying playback clock")
    placement = np.broadcast_to(translation, (len(indices), 3)).copy()
    if stride is not None:
        a, b = stride.begin, stride.end
        indices = np.r_[indices[:a], np.tile(indices[a:b], repetitions), indices[b:]]
        copies = np.repeat(np.arange(repetitions), b-a)
        copies = np.r_[np.zeros(a), copies, np.full(len(bones)-b, repetitions-1)]
        placement = translation + copies[:, None] * turn.apply(np.r_[stride.advance_xy, 0.])
    inherited_placement = base_placement[indices].copy()

    def place(track, clock, positions):
        result = track[clock].copy()
        if turn.magnitude():
            result[..., :3] = result[..., :3] @ turn.as_matrix().T
            q = result[..., 3:7]
            q[:] = (turn * Rotation.from_quat(q.reshape(-1, 4))).as_quat().reshape(q.shape)
        result[..., :3] += positions[:, None, :]
        return result

    # This packet describes UE playback only. A translated world pose must
    # never be paired with the unplaced mechanical root from the solver.
    world = place(bones, indices, placement)
    objects = place(prop[:, None], indices, placement)[:, 0]
    static = _static_roots(bones, packet.get("parents"))
    world[:, static] = world[0, static]
    native_clock = np.asarray(packet.get("source_frames", np.arange(len(bones))))
    blend_frames = np.asarray(packet.get("blend_frames",native_clock))[indices].copy()
    alpha = np.asarray(packet.get("blend_alpha",np.zeros(len(bones))))[indices].copy()
    if stride is not None and stride.fade_frames and repetitions != 1:
        if support_model is None:
            raise ValueError("Blended strides require the bound sole geometry")
        step = turn.apply(np.r_[stride.advance_xy, 0.])
        feet = measure_soles(packet, support_model)
        half = stride.fade_frames
        seams = [(a,a,b,0,-1)] if not repetitions else [
            (a+repeat*(b-a),b,a,repeat-1,repeat) for repeat in range(1,repetitions)]
        for seam, left_origin, right_origin, left_copy, right_copy in seams:
            window = np.arange(seam-half, seam+half+1)
            offsets = window-seam
            left, right = left_origin+offsets, right_origin+offsets
            if "blend_alpha" in packet and np.any(np.asarray(packet["blend_alpha"])[np.r_[left, right]]):
                raise ValueError("A new splice cannot blend previously blended samples")
            t = (offsets+half)/(2.*half)
            # SetReplayBlend exposes a float weight in Unreal.
            weight = (t*t*(3.-2.*t)).astype(np.float32).astype(float)
            pa = np.broadcast_to(translation+left_copy*step, (len(window),3)).copy()
            pb = np.broadcast_to(translation+right_copy*step, (len(window),3)).copy()
            wa, wb = place(bones, left, pa), place(bones, right, pb)
            wa[:, static] = wb[:, static] = world[0, static]
            world[window] = _blend_local(wa, wb, weight, packet["parents"])
            oa, ob = place(prop[:,None], left, pa)[:,0], place(prop[:,None], right, pb)[:,0]
            objects[window] = _lerp_pose(oa, ob, weight[:,None])
            placement[window] = pa*(1.-weight[:,None])+pb*weight[:,None]
            inherited_placement[window] = (base_placement[left]*(1.-weight[:,None])
                                           + base_placement[right]*weight[:,None])
            # The overlapping phases share a planted sole. Align its
            # actual material footprint using one horizontal translation
            # of the entire humanoid and prop.
            points = list(stride.support_points) or [0,-1]
            reference_a = turn.apply(feet[left,stride.stance][:,points].mean(axis=1))+pa
            reference_b = turn.apply(feet[right,stride.stance][:,points].mean(axis=1))+pb
            reference = reference_a*(1.-weight[:,None])+reference_b*weight[:,None]
            actual = measure_soles(dict(packet,world=world[window]),support_model)
            shift = reference-actual[:,stride.stance][:,points].mean(axis=1)
            shift[:,2] = 0.
            world[window[:,None],np.flatnonzero(~static),:3] += shift[:,None,:]
            objects[window,:3] += shift
            placement[window] += shift
            indices[window], blend_frames[window], alpha[window] = left, native_clock[right], weight
    result = dict(names=packet["names"], fps=fps, input_frames=base_clock[indices],
                  placement_cm=placement+inherited_placement,
                  yaw_degrees=float(packet.get("yaw_degrees",0.))+float(np.degrees(turn.as_rotvec()[2])),
                  world=world, objects=objects)
    if packet.get("parents") is not None:
        result["parents"] = packet["parents"]
    for key in ("source_frames", "contact_flags", "airborne"):
        if key in packet:
            values = np.asarray(packet[key])
            if len(values) != len(bones):
                raise ValueError(f"{key} is on a different clock")
            result[key] = values[indices]
    result.setdefault("source_frames", indices)
    result["blend_frames"] = blend_frames
    result["blend_alpha"] = alpha
    return result
