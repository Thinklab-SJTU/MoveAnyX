"""Choose a single world-space approach before contact, in centimetres."""
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from moveanyx.hoi.planning.plan import _object_geometry_centres_cm, _rotate_xy_frames
from moveanyx.hoi.planning.stance import authored_object_motion_window


def _clearance_planes(observation, ankles, width, shoe):
    """Tangent bounds protect the whole translation, including a close start.

    For a convex obstacle the distance outside a tangent plane bounds the
    distance from the obstacle below. A horizontal move parallel to a plane
    is still possible when the initial margin is zero.
    """
    centre = np.asarray(observation["centre_cm"])
    points = np.vstack([np.zeros(3), ankles])
    radii = np.array([.32 * width, .5 * shoe, .5 * shoe])
    if "object_axes" in observation:
        axes = observation["object_axes"]
        half = observation["object_half_cm"]
        local = (points - centre) @ axes
        away = local - np.clip(local, -half, half)
        distances = np.linalg.norm(away, axis=1)
        normal = away / np.maximum(distances[:, None], 1.e-8)
        for i in np.flatnonzero(distances < 1.e-8):
            axis = np.argmin(half - abs(local[i]))
            normal[i, axis] = np.sign(local[i, axis])
        normal = (normal @ axes.T)[:, :2]
    else:
        horizontal = points[:, :2] - centre[:2]
        distances = np.linalg.norm(horizontal, axis=1)
        normal = horizontal / np.maximum(distances[:, None], 1.e-8)
        radii += observation["object_radius_cm"]
    return np.c_[normal, np.maximum(0., distances - radii)]


def solve_approach(approach, shoulders, elbows, wrists, hips, knees, ankles, shoe_cm, max_cm):
    """Fit one bounded horizontal translation to both arms over pickup."""
    def lengths(v):
        return np.linalg.norm(v, axis=-1)

    samples = approach.get("samples", [approach])
    shoulders, elbows, wrists, hips, knees, ankles = (
        np.asarray(x, float).reshape(len(samples), 2, 3)
        for x in (shoulders, elbows, wrists, hips, knees, ankles))
    goals = np.asarray([s["goals_cm"] for s in samples])
    weights = np.asarray([s["weights"] for s in samples], dtype=float)
    upper, lower = lengths(elbows - shoulders), lengths(wrists - elbows)
    leg = np.min(lengths(hips - knees) + lengths(knees - ankles))
    width = np.median(lengths(shoulders[:, 0] - shoulders[:, 1]))
    # Initial placement may move farther than a planted stance correction.
    persistent = bool(approach.get("persistent_stance"))
    size = (min(.5 * leg, shoe_cm, width, max_cm) if persistent
            else min(.15 * leg, .48 * shoe_cm, .36 * width, max_cm))
    if (not np.isfinite(np.r_[size, upper.ravel(), lower.ravel(), weights.ravel()]).all()
            or min(upper.min(), lower.min(), size) <= 0. or not np.any(weights > 0.)):
        return np.zeros(2), dict(applied=False, reason="insufficient approach geometry")
    arm = upper + lower
    bend = np.asarray([s["bend_rad"] for s in samples])
    reach = np.sqrt(np.maximum(0., upper**2 + lower**2 + 2.*upper*lower*np.cos(bend)))
    folded = np.abs(upper - lower)
    extended = np.maximum(folded, .97 * arm)
    preferred = np.clip(reach, folded, extended)
    near_reach = np.maximum(folded, preferred - .055 * arm)
    far_reach = np.minimum(extended, preferred + .055 * arm)
    rotations = (np.asarray(approach["flow"])[[s["index"] for s in samples]]
                 if persistent else np.broadcast_to(np.eye(2), (len(samples), 2, 2)))
    planes = []
    for sample, pair, rotation in zip(samples, ankles, rotations, strict=True):
        plane = _clearance_planes(sample, pair, width, shoe_cm)
        plane[:, :2] = plane[:, :2] @ rotation
        planes.append(plane)
    planes = np.vstack(planes)
    normals, margins = planes[:, :2], planes[:, 2] / size
    relevant = np.linalg.norm(normals, axis=1) > margins + 1.e-9
    normals, margins = normals[relevant], margins[relevant]

    def spans(x):
        shifts = np.c_[size * (rotations @ x), np.zeros(len(samples))]
        return lengths(goals - shoulders - shifts[:, None])

    def cost(x):
        span = spans(x)
        miss = (span - np.clip(span, near_reach, far_reach)) / arm
        return (weights * miss**2).sum()/weights.sum() + (.48 * size / leg)**2 * (x @ x)

    def gradient(x):
        span = spans(x)
        miss = span - np.clip(span, near_reach, far_reach)
        shift = size * (rotations @ x)
        unit = (shoulders[..., :2] + shift[:, None] - goals[..., :2]) / np.maximum(span[..., None], 1.e-9)
        derivative = (weights * miss / arm**2)[..., None] * unit
        return (2.*size * np.einsum("tij,ti->j", rotations, derivative.sum(axis=1)) / weights.sum()
                + 2.*(.48 * size / leg)**2 * x)

    # All inequalities include zero. A blocked forward component must not
    # cancel motion parallel to a nearby object. Keep a circular step limit.
    def feasible(x):
        return np.r_[1. - x @ x, margins + normals @ x]

    origin = np.zeros(2)
    result = minimize(cost, origin, method="SLSQP", jac=gradient,
                      constraints=dict(type="ineq", fun=feasible,
                                       jac=lambda x: np.vstack((-2.*x, normals))),
                      options={"maxiter": 48, "ftol": 1.e-9})
    x = result.x / max(1., np.linalg.norm(result.x))
    if not result.success or np.min(feasible(x)) < -1.e-7 or cost(x) >= cost(origin):
        x = origin
    delta = size * x
    return delta, dict(applied=bool(np.linalg.norm(delta) > 1.e-6),
                       offset_cm=delta.tolist(), leg_cm=float(leg), shoulder_span_cm=float(width),
                       shoe_cm=float(shoe_cm), arm_cm=arm[-1].tolist(), cap_cm=float(size),
                       reach_before_cm=spans(origin)[-1].tolist(), reach_after_cm=spans(x)[-1].tolist(),
                       preferred_cm=preferred[-1].tolist(), reach_min_cm=near_reach[-1].tolist(),
                       reach_max_cm=far_reach[-1].tolist(), acquisition=int(approach["index"]),
                       fit_indices=[int(s["index"]) for s in samples], planes=len(normals),
                       objective_before=float(cost(origin)), objective_after=float(cost(x)),
                       optimizer_success=bool(result.success))


def approach_flow(yaw_deg, path, index):
    # Keep the same world shift through pickup. After pickup follow the
    # route heading and fade out smoothly by the planned destination.
    yaw = np.radians(np.asarray(yaw_deg) - yaw_deg[index])
    yaw[:index] = 0.
    c, s = np.cos(yaw), np.sin(yaw)
    dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    t = np.clip((dist-dist[index])/max(dist[-1]-dist[index], 1.e-6), 0., 1.)
    fade = 1.-t**3*(10.-15.*t+6.*t*t)
    return np.stack([c, -s, s, c], axis=1).reshape(-1, 2, 2)*fade[:, None, None]


def _pickup_frames(plan, phases, poses, schedule):
    """Sample the initial grasp up to the first transport pose, never a later loop."""
    end = int(phases.get('grasp_reference_frame', phases.get('carry', [0])[0]))
    if schedule is not None:
        active = np.flatnonzero(schedule.max(axis=1) >= .5)
        if not len(active):
            return []
        start = int(active[0])
        end = max(start, end)
    else:
        try:
            onset, _ = authored_object_motion_window(poses)
        except ValueError:
            # A stationary object provides only the authored grasp sample.
            onset = end
        start = min(onset, end)
    wanted = np.unique(np.rint(np.linspace(start, end, 9)).astype(int))
    result = []
    for frame in wanted:
        indices = np.flatnonzero((np.abs(plan.source_frames - frame) < 1.e-6)
                                & (plan.source_blend_alpha < 1.e-6))
        if len(indices):
            result.append((int(indices[0]), int(frame)))
    return result


def plan_approach(plan, manifest, poses, object_centres, prop_offsets, actor_locations,
                  read_geometry, reference, geometry_only, *, scalar_reader=False,
                  persistent_stance=False):
    """Size the same pickup from the displayed skeleton on either replay path."""
    active = plan.track_role
    meshes = manifest['target_meshes']

    def mesh_index(track):
        return next(i for i, item in enumerate(meshes) if item.get('role') == track+'_object')

    idx, ref_idx = mesh_index(active), mesh_index(reference)
    schedule = manifest.get('interaction_contact_weights')
    if schedule is not None:
        schedule = np.asarray(schedule, float)
        if schedule.shape != (len(object_centres), 2):
            raise ValueError("Contact schedule does not match the authored clip")
    selected = _pickup_frames(plan, manifest.get("hoi_nav_phases", {}), poses[:, ref_idx], schedule)
    if not selected:
        return plan, dict(applied=False, reason="no unblended acquisition samples")
    if persistent_stance:
        # Sample the actual loaded phase, including its two boundaries.
        # Choose one stance in the route frame for the entire interaction.
        first, last = map(int, manifest["hoi_nav_phases"]["carry"])
        wanted = np.unique(np.rint(np.linspace(first, last, 9)).astype(int))
        for frame in wanted:
            matches = np.flatnonzero((np.abs(plan.source_frames - frame) < 1.e-6)
                                     & (plan.source_blend_alpha < 1.e-6))
            if len(matches):
                selected.append((int(matches[0]), int(frame)))
        selected = sorted(set(selected))
    if scalar_reader:
        # Older replay interfaces take a scalar frame. A consumer that
        # supplies only one target FK pose must receive that same instant.
        if geometry_only and not persistent_stance:
            selected = selected[-1:]
        measured, sizes = {}, []
        for _, f in selected:
            measured[f], length = read_geometry(f)
            sizes.append(length)
        shoe = min(sizes)
    else:
        measured, shoe = read_geometry([f for _, f in selected])
    ref_centres = _object_geometry_centres_cm(manifest, poses, reference+'_object')
    half = np.ptp(np.asarray(meshes[idx]['vertices'], float), axis=0)/2.
    observations, skeletons = [], []
    for j, frame in selected:
        sample = measured[frame]
        rot = Rotation.from_euler('z', plan.actor_yaw_degrees[j], degrees=True)

        def xyz(track, name):
            return np.asarray(sample[f'{track}_{name}'][:3])

        def pair(track, key):
            return np.stack([xyz(track, side+'_'+key) for side in ('left','right')])

        pelvis = xyz(active, 'pelvis')
        base = pelvis + plan.mesh_root_offsets_actor_cm[j]
        centre = rot.apply(object_centres[frame] + prop_offsets[j] - base)
        ref_sh, ref_el, ref_wr = [pair(reference, k) for k in ('shoulder','elbow','wrist')]
        u, v = ref_el-ref_sh, ref_wr-ref_el
        uv = np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)
        bend = np.arccos(np.clip(np.sum(u*v, axis=1)/np.maximum(uv, 1.e-6), -1., 1.))
        body_obj, ref_obj = (Rotation.from_quat(poses[frame, i, 3:]) for i in (idx, ref_idx))
        local = ref_obj.inv().apply(ref_wr - ref_centres[frame])
        axes = rot * body_obj
        if schedule is not None:
            weights = np.clip(schedule[frame], 0., 1.)
        else:
            miss = np.linalg.norm(np.maximum(abs(local)-half, 0.), axis=1)
            length = np.linalg.norm(u, axis=1) + np.linalg.norm(v, axis=1)
            weights = np.exp(-np.square(miss / np.maximum(.32*length, 1.e-6)))
            weights[weights < .05] = 0.
        observations.append(dict(index=j, weights=weights, goals_cm=centre+axes.apply(local),
                                 bend_rad=bend, centre_cm=centre, object_axes=axes.as_matrix(),
                                 object_half_cm=half, pelvis_z_cm=float(actor_locations[j,2]+base[2])))
        if not geometry_only:
            skeletons.append([rot.apply(pair(active, k)-pelvis)
                              for k in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')])
    index = observations[-1]["index"]
    flow = approach_flow(plan.actor_yaw_degrees, plan.ground_route_cm, index)
    if persistent_stance:
        angle = np.radians(plan.actor_yaw_degrees - plan.actor_yaw_degrees[observations[0]["index"]])
        c, s = np.cos(angle), np.sin(angle)
        flow = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    approach = dict(index=index, samples=observations,
                    flow=flow, persistent_stance=persistent_stance)
    if geometry_only:
        if scalar_reader and not persistent_stance:
            approach = dict(observations[-1], flow=approach["flow"])
        return replace(plan, approach=approach), dict(applied=False, source='target FK pending')
    delta, report = solve_approach(approach, *np.stack(skeletons, axis=1), shoe, np.inf)
    shifts = np.c_[approach['flow'] @ delta, np.zeros(len(plan.source_frames))]
    local_shifts = _rotate_xy_frames(shifts, -np.radians(plan.actor_yaw_degrees))
    return replace(plan, mesh_root_offsets_actor_cm=plan.mesh_root_offsets_actor_cm+local_shifts,
                   humanoid_ground_route_cm=plan.humanoid_ground_route_cm+shifts), report
