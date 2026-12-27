"""Body-specific inputs to the shared HiPHI task clock."""

from collections import deque
from dataclasses import dataclass, replace
import json
from math import isfinite
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from moveanyx.contact.box_palm_patch import MeshPalmSurface, box_palm_targets, measure_box_palm, sample_palm_pad
from moveanyx.contact.grounded_transport_support import GroundedTransportSupport
from moveanyx.hoi.planning.stride import trunk_projection
from moveanyx.contact.profiled_contact import CarriedPropFit, HeldBoxClearance, RobotPointTrack, RobotSoleClearance, fit_contact_points
from moveanyx.motion.profiled_kinematics import ProfiledKinematics
from moveanyx.replay.tracks import replay_object_indices


UE_TO_MODEL = np.array([.01, -.01, .01])
UE_QUAT_TO_MODEL = np.array([-1., 1., -1., 1.])


def _sole_sweep_gap(surface, pivot, footprint, trajectory):
    """Smallest signed shoe gap during one committed stance, in metres."""
    centre, axes, radius = footprint
    advance, inverse_turn = trajectory
    local = (surface[:, :2] - pivot) @ axes
    # Express the moving prop in the frame of a shoe turning about its
    # planted material point. The prop and shoe share the route heading.
    centres = (inverse_turn @ (centre + advance - pivot)[:, :, None])[:, :, 0] @ axes
    return (np.abs(local[None] - centres[:, None]) - radius).max(axis=2).min()


def _swept_landing(surface, footprint, trajectory):
    """Choose a landing that stays outside the moving load for one plant."""
    pivot = surface[np.argmin(surface[:, 2]), :2]
    if _sole_sweep_gap(surface, pivot, footprint, trajectory) >= 0.:
        return surface
    centre, axes, half = footprint
    advance, inverse_turn = trajectory
    # A shoe and the load rotate together about different pivots. For each
    # face, require one fixed landing translation to separate their entire
    # projected hulls on that face for every sample of the stance horizon.
    directions = np.vstack([axes.T, -axes.T])
    future = directions @ inverse_turn
    lever = (surface[:, :2] - pivot) @ directions.T
    offsets = np.einsum("tij,tj->ti", future, pivot - centre - advance)
    need = np.tile(half, 2) + 1.e-5 - lever.min(axis=0) - offsets
    # The bisector minimizes the worst loss of normal motion over the turn.
    normals = future.mean(axis=0)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-9)
    projection = np.einsum("tij,ij->ti", future, normals)
    distances = np.where(projection.min(axis=0) > 0.,
                         (need / np.maximum(projection, 1.e-9)).max(axis=0), np.inf)
    face = int(np.argmin(distances))
    if not np.isfinite(distances[face]):
        # No common separating direction over the entire horizon. Keep
        # clearing the current prop and let the measured sweep veto loading.
        return surface
    result = surface.copy()
    result[:, :2] += normals[face] * max(0., distances[face])
    return result


def _refine_stance(motion, angles, root, floor, held_box):
    """Rotate the pelvis under a fixed upper body and keep both feet continuous."""
    if not motion.support:
        return angles, root
    rig = motion.rig
    side = motion.support_side
    target = motion.support_target
    original = rig.forward(angles[None], root[None])[0]
    before = motion._foot_surfaces(original)
    error = np.linalg.norm(before[side] - target, axis=1).max()
    swing = 1 - side
    prior = motion.previous_foot_surfaces
    swing_step = 1.25 * motion.swing_speed_m_s * motion.sample_interval
    swing_unsafe = (before[swing][:,2].min() < floor - .001
                    or prior is not None and np.linalg.norm(before[swing] - prior[swing], axis=1).max() > swing_step)
    if error <= .0045 and not swing_unsafe:
        return angles, root

    paths = []
    for tip in motion.indices:
        path = []
        while tip > 0:
            path.append(tip)
            tip = rig.parents[tip]
        paths.append(path)
    # Keep the deepest common hand ancestor fixed. Exclude drivers that
    # also act above this anchor towards the hands, including mimic joints.
    waist = set(paths[0]).intersection(paths[1])
    chest = next((k for k in paths[0] if k in waist), 0)
    arm = (set(paths[0]) | set(paths[1])) - waist
    def drivers(links):
        return {d for k in links for d, f, *_ in rig.operations[k] if f}
    active = drivers(waist.union(paths[2], paths[3])) - drivers(arm)
    if swing_unsafe and error <= .0045:
        active = drivers(paths[swing+2]) - drivers(waist.union(arm,paths[side+2]))
    indices = np.array(sorted(active), dtype=int)
    previous = motion.previous_angles
    period = motion.sample_interval
    max_step = 1.30 * motion.swing_speed_m_s * period
    max_turn = 6. * period
    max_shift = 1.5 * period
    lower, upper = rig.limits[indices].T
    if previous is not None:
        speed = motion.joint_step_limit[indices]
        lower = np.maximum(lower, previous[indices] - speed)
        upper = np.minimum(upper, previous[indices] + speed)
    moving = upper > lower + 1.e-9
    if not moving.any():
        return angles, root
    indices = indices[moving]
    bounds = lower[moving], upper[moving]
    initial = angles[indices]
    waist_drivers = drivers(waist)
    penalty = np.array([.021 if d in waist_drivers else .010 for d in indices])
    previous_root = getattr(motion, "_stance_previous_root", None)
    def evaluate(values):
        q = np.tile(angles, (len(values), 1))
        q[:, indices] = values
        local = rig.forward(q, np.tile(root, (len(q), 1, 1)))
        correction = original[chest] @ np.linalg.inv(local[:, chest])
        transformed = correction[:, None] @ local
        return q, transformed

    def residual(values):
        _, poses = evaluate(values)
        pelvis = poses[:, 0]
        terms = [penalty * (values - initial)]
        def excess(delta, limit):
            return np.maximum(0., np.linalg.norm(delta.reshape(len(values), -1), axis=1, keepdims=True) - limit)
        terms += [2.*excess(pelvis[:, :3, :3] - root[:3, :3], .32),
                  6.*excess(pelvis[:, :3, 3] - root[:3, 3], .021)]
        if previous_root is not None:
            terms += [4.*excess(pelvis[:, :3, :3] - previous_root[:3, :3], 1.40 * max_turn),
                      7.*excess(pelvis[:, :3, 3] - previous_root[:3, 3], .98 * max_shift)]
        if getattr(motion,"loaded_root_target",None) is not None and motion.loaded_phase>1.e-8:
            trajectory=motion.loaded_root_target()
            phase=motion.loaded_phase
            if trajectory is not None:
                strength=np.full(3,3.5*phase)
                terms.append(strength*(pelvis[:, :3, 3]-trajectory))
            attitude=motion.loaded_attitude_target()
            if attitude is not None:
                terms.append((.55*phase)*(pelvis[:, :3, :3]-attitude.as_matrix()).reshape(len(values),-1))
        for i, link in enumerate(motion.indices[2:]):
            pose = poses[:, link]
            sole = motion.sole_surfaces[i] @ pose[:, :3, :3].transpose(0, 2, 1) + pose[:, None, :3, 3]
            goal, weight = (target, 2.) if i == side else (before[i], .18)
            if i == side and refine:
                terms.append(np.sum((sole - goal)**2, axis=-1) / (.003 * np.sqrt(sole.shape[1])))
            if i == swing and swing_unsafe:
                goal = goal.copy()
                goal[:,2] += max(0.,floor + .002 - goal[:,2].min())
            terms.append((sole - goal).reshape(len(values), -1) * (weight / np.sqrt(sole.shape[1])))
            terms.append(6. * np.minimum(sole[:, :, 2].min(axis=1, keepdims=True) - floor, 0.))
            if prior is not None:
                step = np.linalg.norm(sole - prior[i], axis=-1).max(axis=1, keepdims=True)
                terms.append(6. * np.maximum(0., step - .96 * max_step))
        return np.hstack(terms)

    refine = False
    def jacobian(value):
        samples = np.vstack((value, value + np.eye(len(value)) * 1.e-6))
        result = residual(samples)
        return (result[1:] - result[0]).T * 1.e6

    fit = least_squares(lambda x: residual(x[None])[0], np.clip(initial, *bounds),
                        jac=jacobian, bounds=bounds, max_nfev=20, ftol=1.e-5)
    q, transformed = evaluate(fit.x[None])
    if np.linalg.norm(motion._foot_surfaces(transformed[0])[side] - target, axis=1).max() > .005:
        refine = True
        fit = least_squares(lambda x: residual(x[None])[0], fit.x, jac=jacobian, bounds=bounds, max_nfev=20, ftol=1.e-5)
        q, transformed = evaluate(fit.x[None])
    candidate = transformed[0]
    pelvis = candidate[0]
    feet = motion._foot_surfaces(candidate)
    def moved(old, angle, step):
        return (Rotation.from_matrix(old[:3, :3].T @ pelvis[:3, :3]).magnitude() > angle + 1.e-9
                or np.linalg.norm(pelvis[:3, 3] - old[:3, 3]) > step)
    if (moved(root, .24, .022)
            or previous_root is not None and moved(previous_root, max_turn, max_shift)
            or prior is not None and any(np.linalg.norm(a - b, axis=1).max() > max_step
                                         for a, b in zip(feet, prior, strict=True))
            or min(v[:, 2].min() for v in feet) < floor - .003
            or np.linalg.norm(feet[side] - target, axis=1).max() > error + 1.e-8
            or not np.allclose(original[motion.indices[:2]], candidate[motion.indices[:2]], atol=1.e-8, rtol=0.)):
        return angles, root
    if held_box is not None:
        box = replace(held_box, centre_m=held_box.centre_m + motion.carried_offset)
        if box.witnesses(candidate)[1] > box.witnesses(original)[1] + 1.e-8:
            return angles, root
    return q[0], pelvis



def _sole_hull(vertices):
    """Preserve the minimum shoe height for any orientation, including planar soles."""
    from scipy.spatial import ConvexHull
    points = np.asarray(vertices, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3
            or not np.isfinite(points).all()):
        raise ValueError("Expected a finite mesh footprint for each robot sole")
    points = np.unique(points, axis=0)
    centred = points - points.mean(axis=0)
    rank = np.linalg.matrix_rank(centred)
    if rank < 2:
        raise ValueError("A single point or line cannot define a sole contact patch")
    coords = points if rank == 3 else centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
    return points[ConvexHull(coords).vertices]


def _support_samples(vertices):
    """Keep a two-dimensional patch even if all axis extrema share a diagonal."""
    indices = np.unique(np.r_[np.argmin(vertices, axis=0), np.argmax(vertices, axis=0)])
    if np.linalg.matrix_rank(vertices[indices] - vertices[indices[0]]) < 2:
        a, b = vertices[indices[:2]]
        area = np.linalg.norm(np.cross(vertices - a, b - a), axis=1)
        indices = np.union1d(indices, [int(np.argmax(area))])
    return indices


def _source_stance_rotation(replay, times):
    """Use only the human fitted in the conversion that produced this replay."""
    from hashlib import sha256
    from io import BytesIO
    folder = Path(replay).parent
    receipt = folder / "conversion.json"
    if not receipt.is_file():
        return None
    name = "smplx_fitted.npz"
    digest = json.loads(receipt.read_bytes()).get("fit_artifact_sha256", {}).get(name)
    if not digest:
        return None
    data_bytes = (folder / name).read_bytes()
    if sha256(data_bytes).hexdigest() != digest:
        raise ValueError("HOI Nav stance reference does not belong to this conversion")
    with np.load(BytesIO(data_bytes), allow_pickle=False) as data:
        orient = data["root_orient"]
        fps = float(np.asarray(data["mocap_frame_rate"]).item())
    if len(orient) < 2 or not np.isfinite(fps) or fps <= 0. or not np.isfinite(orient).all():
        raise ValueError("Invalid human stance clock or orientation")
    frame = np.asarray(times) * fps
    if frame.min() < -.501 or frame.max() > len(orient) - .499:
        raise ValueError("Source stance does not span the nominal motion")
    # SMPL-X local axes (left, up, forward) to (forward, left, up).
    axes = Rotation.from_matrix([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
    return Slerp(np.arange(len(orient)), Rotation.from_rotvec(orient) * axes)(
        np.clip(frame, 0., len(orient)-1))


def _stance_prior(nominal, reference, angles, limits, drivers, fps):
    """Bound persistent pelvis disagreement before choosing landing and reach goals."""
    from scipy.ndimage import gaussian_filter1d
    delta = nominal.inv() * reference
    # Median squared chord distance is invariant to placement and quaternion
    # sign. One constant confidence per motion avoids a posture pop at step off.
    # At 45 degrees horizontal and vertical projections are equal.
    error = np.median(1. - np.cos(delta.magnitude()))
    scale = 1. - np.cos(np.pi / 4.)
    weight = error**2 / (error**2 + scale**2)
    orientation = nominal * Rotation.from_rotvec(weight * delta.as_rotvec())
    # A sustained frame discrepancy also makes the corresponding FK stance
    # an unreliable prior. Relax its slow bias towards the rig's neutral pose,
    # preserving cyclic changes and leaving all non-chain DOFs alone.
    idx = sorted(drivers)
    low, high = limits[idx].T
    values = angles[:, idx]
    centre = gaussian_filter1d(values, .25 * fps, axis=0, mode="nearest")
    seed = angles.copy()
    seed[:, idx] = np.clip(values + weight * (np.clip(0., low, high) - centre), low, high)
    return orientation, seed


def _smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value**3 * (10. + value * (-15. + 6. * value))


def _palm_regions(rig, wrists, links, regions):
    """Include fixed palm plates between a wrist and the digit branches.

    Some bind poses label only the wrist connector. Require multiple
    independently articulated branches below an unlabelled rigid plate.
    Never propagate through a moving joint or reclassify a labelled digit.
    """
    result = np.array(regions, dtype=int, copy=True)
    articulated = np.array([bool(ops) for ops in rig.operations])
    branches = np.zeros(len(rig.parents), dtype=int)
    for i in range(len(branches)-1, 0, -1):
        if articulated[i] or branches[i]:
            branches[rig.parents[i]] += 1
    attached = set(wrists)
    for i, parent in enumerate(rig.parents):
        if parent in attached and not articulated[i]:
            attached.add(i)
            if branches[i] >= 2:
                result[(links == i) & (result == 0)] = 1
    return result


def _approaching_feet(points, soles, previous, supported, ground, height_band, step_band):
    """Guide near-stationary swing feet toward the floor before hard plant."""
    if previous is None:
        return []
    tracks = []
    for i, point in enumerate(points):
        if supported[i]:
            continue
        step = (soles[i,:2] - previous[i,:2]) / step_band
        height = max(0., soles[i,2] - ground) / height_band
        confidence = np.exp(-height**2 - step @ step)
        if confidence > np.finfo(float).eps:
            target = np.array([[*soles[i,:2],ground]])
            tracks.append(RobotPointTrack(point.link, point.local_m, target,
                                          np.array([48. * confidence])))
    return tracks


def _grasp_face(local, opposite, bounds, approach_face):
    """Resolve opposed material contacts even while approaching over a rim."""
    if opposite is None:
        return approach_face
    centre, half = bounds
    scaled = (np.array([local, opposite])-centre) / half
    span = np.abs(scaled[0]-scaled[1])
    axis = int(np.argmax(span))
    if (scaled[0,axis]*scaled[1,axis] < 0. and
            np.min(np.abs(scaled[:,axis])) > .5 and
            span[axis] > np.linalg.norm(np.delete(span,axis))):
        return axis, np.sign(scaled[0,axis])
    return approach_face


def _reach_lowering(shoulders, hand_goals, reach, weights, *, horizontal_span=0.):
    """Height needed to leave some elbow flexion during a low pickup."""
    # Reach is a sphere. A horizontal span leaves less vertical room.
    projection = np.sqrt(np.maximum((.64*reach)**2, (.87*reach)**2 - horizontal_span**2))
    deficit = shoulders[:,2] - hand_goals[:,2] - projection
    # Start moving as contact approaches. Waiting for a firmly planted
    # grasp would require an instantaneous change in knee flexion.
    return max(0.,float(np.max(deficit*_smoothstep(weights/.025))))


def _release_budget(nominal, previous, radius, cap, step):
    """Shrink each axis towards the free pose without snapping at release."""
    room = np.broadcast_to(np.asarray(radius, float), (3,)).copy()
    if previous is not None:
        delta = np.abs(np.asarray(previous)-nominal)
        room = np.maximum(room, delta-step)
    return np.minimum(room, cap)


def _loaded_grip_pressure(rig, pose, contacts, targets, weights, prop_fit, root_step):
    """Motion demand at each locked skin point if only the stance were updated."""
    # The short-horizon reference includes the moving load and its last
    # admissible velocity. This is a probe only. The actual point tracks,
    # contact geometry and the load's step/acceleration bounds stay unchanged.
    low, high = prop_fit.bounds_m[0]
    forecast = np.clip(prop_fit.previous_offset_m, low, high)
    if prop_fit.previous_residual_step_m is not None:
        limit = prop_fit.step_limit_m
        forecast = np.clip(forecast + np.clip(prop_fit.previous_residual_step_m, -limit, limit),
                           low, high)
    markers = []
    for point in contacts:
        link = pose[rig.names.index(point.link)]
        markers.append(link[:3, :3] @ point.local_m + link[:3, 3])
    residual = targets + forecast - markers
    demand = np.sum(residual**2, axis=1)
    return _smoothstep(weights) * demand / (demand + root_step**2)


def _loaded_root_prior(stance, prediction, vertical, planar, load, pressure):
    """Combine the leg fit and inertial prediction as least-squares priors."""
    # The stance is a preferred position, never a hard pelvis lock. As the
    # measured grasp falls behind, the full-body solve can use the available
    # root range. Planted patch constraints keep their original strength.
    support = 2.3 * load * (1. - float(np.max(pressure)))
    if prediction is None:
        return (stance[None].copy() if support > 0. else None), support, support
    xy = vertical if planar is None else planar
    inertia = np.array([xy, xy, vertical])**2
    total = inertia + support**2
    alpha = np.divide(support**2, total, out=np.zeros(3), where=total > 0.)
    return prediction + alpha * (stance - prediction), np.sqrt(total[2]), np.sqrt(total[0])


def _knee_flexion(leg, lowering):
    """Bend a two-link leg towards a lower hip with a stationary foot."""
    thigh, shin = np.linalg.norm(np.diff(leg,axis=0),axis=1)
    if min(thigh,shin) < 1.e-6:
        return None
    span = np.linalg.norm(leg[0]-leg[2]-[0.,0.,lowering])
    cosine = (span*span-thigh*thigh-shin*shin)/(2.*thigh*shin)
    return float(np.arccos(np.clip(cosine,-1.,1.)))


def _seat_pad(pad, finger, normal, hand, wrist, box, anchor, surface, face, *, expanded=False):
    """Place a rigid palmar support on the actual material near the source grip.

    A least-squares palm plane intersects the hand. Its first vertex can hit
    the surface long before the rest do. Try nearby support planes around
    the anatomical normal; prefer broad load distribution and low intrusion.
    The resulting contact is fixed in the prop frame for the whole grasp.
    """
    cloud, axis, sign = box_palm_targets(pad, finger, normal, wrist, box,
        anchor, 1., face=face)
    local = (cloud-box.centre_m) @ box.rotation
    centre = local.mean(axis=0)
    relative = local-centre
    outward = np.eye(3)[axis]*sign
    u,v = np.eye(3)[np.arange(3)!=axis]
    span=.50 if expanded else .28
    tilt = np.linspace(-span,span,5)
    a,b = np.meshgrid(tilt,tilt)
    angles = a.ravel()[:,None]*u+b.ravel()[:,None]*v
    rotations = Rotation.from_rotvec(angles).as_matrix()
    # Cover a physical neighbourhood comparable to a palm radius. Keep
    # the wrist close to the source grip even when the fingers protrude.
    radius = min(.055, np.linalg.norm(np.ptp(pad,axis=0))*.45)
    if surface is None:
        # On a solid box the digits must clear adjacent faces. Allow a
        # twist about the surface normal instead of bending the palm away.
        spins = Rotation.from_rotvec(np.linspace(-.65,.65,5)[:,None]*outward).as_matrix()
        rotations = (spins[:,None] @ rotations).reshape(-1,3,3)
        angles = Rotation.from_matrix(rotations).as_rotvec()
        radius = min(.06,np.linalg.norm(np.ptp(hand,axis=0))*.26)
    if getattr(surface,"solid",False):
        # The measured skin of a rigid hand may protrude beyond its palm
        # pad. A small surface-normal spin gives the complete hand room.
        spin=np.linspace(-1.15,1.15,7) if expanded else np.linspace(-.4,.4,3)
        spins=Rotation.from_rotvec(spin[:,None]*outward).as_matrix()
        rotations=(spins[:,None]@rotations).reshape(-1,3,3)
        angles=Rotation.from_matrix(rotations).as_rotvec()
    offsets = relative @ rotations.transpose(0,2,1)
    shifts = np.array([x*u+y*v for x in (-1,0,1) for y in (-1,0,1)])*radius
    centres = centre+shifts
    if surface is not None:
        # Sample the local surface in half-palm-radius increments.
        grid = np.linspace(-1.5,1.5,7)
        shifts = np.array([x*u+y*v for x in grid for y in grid])*radius
        material = (anchor-box.centre_m) @ box.rotation
        centres, _ = surface.closest(material+shifts,outward)
    samples = (centres[:,None,None,:]+offsets).reshape(-1,len(pad),3)
    penalty = np.repeat(np.linalg.norm(shifts,axis=1)/max(radius,.001),len(angles))
    penalty += np.tile(np.linalg.norm(angles,axis=1),len(shifts))
    if surface is None:
        gap = samples @ outward-box.half_extent_m[axis]
        samples += (.0008-gap.min(axis=1))[:,None,None]*outward
        # The palm and protruding fingers belong to the same rigid grasp.
        # Penalise poses that would force the clearance solver to back away.
        rotation = Rotation.align_vectors(relative,pad-pad.mean(axis=0))[0]
        fingers = rotation.apply(hand-pad.mean(axis=0)) @ rotations.transpose(0,2,1)
        origins = samples.reshape(len(shifts),len(angles),-1,3).mean(axis=2,keepdims=True)
        depths = np.stack([(box.half_extent_m-np.abs(fingers+origin)).min(axis=-1).max(axis=-1)
                           for origin in origins])
        penalty += np.maximum(0.,depths.ravel()+.0003)/.0003
        distance = np.linalg.norm(np.maximum(np.abs(samples)-box.half_extent_m,0.),axis=2)
    else:
        # Reproject after seating. On a lip the nearest triangle may
        # change when the palm moves away from the initial plane.
        for step in range(2):
            flat = samples.reshape(-1,3)
            matches = [surface.closest(flat[i:i+1536],outward) for i in range(0,len(flat),1536)]
            closest, normals = (np.concatenate(stack) for stack in zip(*matches))
            closest = closest.reshape(samples.shape)
            normals = normals.reshape(samples.shape)
            gap = ((samples-closest)*normals).sum(axis=2)
            if step == 0:
                gradient = np.maximum(normals @ outward, .5)
                advance = np.max((.0008-gap)/gradient,axis=1)
                samples += advance[:,None,None]*outward
        if hasattr(surface,"seat_rigid_hand"):
            samples=surface.seat_rigid_hand(pad,hand,relative,rotations,samples,outward)
            flat=samples.reshape(-1,3)
            matches=[surface.closest(flat[i:i+1536],outward) for i in range(0,len(flat),1536)]
            closest,normals=(np.concatenate(stack).reshape(samples.shape) for stack in zip(*matches))
            gap=((samples-closest)*normals).sum(axis=2)
        distance = np.linalg.norm(samples-closest,axis=2)
        load_axis = np.tile(rotations @ outward,(len(shifts),1))
        # A small pose change can shift first contact to a neighbouring
        # triangle. Seat the entire load-bearing patch on compatible normals.
        alignment = (normals*load_axis[:,None]).sum(axis=2)
        near = np.exp(-.5*((distance-distance.min(axis=1,keepdims=True))/.002)**2)
        mismatch = np.maximum(0., 1.-alignment)
        mean = (near*mismatch).sum(axis=1)/near.sum(axis=1)
        penalty += 220.*mean + 260.*(near*mismatch).max(axis=1)
        # Ignore disconnected rear surfaces when the nearest triangle
        # is a long way sideways. They are not opposed by this point.
        tangent2 = np.maximum(0.,distance**2-gap**2)
        intrusions = np.maximum(0.,-gap) * np.exp(-.5*tangent2/.004**2)
        penalty += intrusions.max(axis=1)/.001
        if hasattr(surface,"rigid_hand_penetration"):
            depth=surface.rigid_hand_penetration(pad,hand,relative,rotations,samples)
            penalty+=np.maximum(0.,depth-.0001)/.0003
    if surface is not None:
        clearance = (box.half_extent_m-np.abs(samples))[:,:,np.arange(3)!=axis].min(axis=2)
        # Load is carried only by vertices in the local contact layer. A
        # distant triangle or a vertex beyond the rim cannot sustain load.
        pressure = (_smoothstep((.0045 - distance)/.0025)
                    * _smoothstep((gap+.0008)/.001)
                    * _smoothstep((clearance+.001)/.006))
    else:
        pressure = np.exp(-.5*(distance/.003)**2)
    # A line of near vertices is not a supporting patch. Maximize the
    # determinant of the two-dimensional weighted contact covariance.
    uv = samples @ np.column_stack((u,v))
    load = pressure.sum(axis=1)
    mean = np.einsum('ni,nij->nj',pressure,uv)/np.maximum(load[:,None],1.e-12)
    spread = (uv-mean[:,None,:])*np.sqrt(pressure[:,:,None])
    area = np.sqrt(np.maximum(0.,np.linalg.det(spread.transpose(0,2,1)@spread)))
    quality = (area * np.exp(-.15*penalty) if surface is not None else
               (area + load*1.e-5) * np.exp(-.22*penalty))
    if not np.any(quality):
        quality = -penalty - distance.mean(axis=1)/.003
    selected=int(np.argmax(quality))
    if getattr(surface,"solid",False) and hasattr(surface,"rigid_hand_penetration"):
        # The covariance is a robust coarse score, but it can reward a
        # narrow band of nearby landmarks. Check the actual supporting hull.
        from scipy.spatial import ConvexHull, QhullError
        tangent=np.arange(3)!=axis
        near=((distance<=.005)&(gap>=-.001)&(gap<=.005)
              &(np.abs(samples[:,:,tangent])<=box.half_extent_m[tangent]+.0001).all(axis=2))
        local_normal=Rotation.align_vectors(relative,pad-pad.mean(axis=0))[0].apply(normal)
        normal_options=rotations@local_normal
        actual_outward=normals[np.arange(len(samples)),distance.argmin(axis=1)]
        acceptable=((-np.sum(normal_options[np.arange(len(samples))%len(rotations)]*actual_outward,axis=1)
                     >=np.cos(np.deg2rad(25.)))&(depth<=.0002)&(near.sum(axis=1)>=3))
        def footprint(index):
            if not acceptable[index]:
                return 0.
            try:
                return ConvexHull(samples[index,near[index]][:,tangent]).volume*10000.
            except QhullError:
                return 0.
        best=footprint(selected)
        if best<2.3:
            for i in np.argsort(quality)[::-1]:
                if not acceptable[i]:
                    continue
                contact=footprint(i)
                if contact>best:
                    selected,best=int(i),contact
                if contact>=2.3:
                    break
            if best<2.3 and not expanded:
                wide_axis,wide_sign,wide=_seat_pad(pad,finger,normal,hand,wrist,box,anchor,surface,face,expanded=True)
                orientation=Rotation.align_vectors(wide-wide.mean(0),pad-pad.mean(0))[0]
                material=orientation.apply(hand-pad.mean(0))+wide.mean(0)
                wide_pose=measure_box_palm(wide@box.rotation.T+box.centre_m,
                    box.rotation@orientation.apply(normal),box,wide_axis,wide_sign,surface)
                if (wide_pose["area_cm2"]>best and wide_pose["normal_error_degrees"]<=25.
                        and surface.depths(material[None])[0]<=.0002):
                    return wide_axis,wide_sign,wide
    return axis, sign, samples[selected]


@dataclass(frozen=True)
class RigPoint:
    link: str
    local_m: tuple[float, float, float]


@dataclass(frozen=True)
class ProfiledHoiBody:
    """A target rig and a resolver for nominal, source-clock robot motion.

    The resolver receives the HiPHI action and its source replay directory.
    It loads or retargets the unplaced source clip, independently of task
    routes, destinations, output cameras and target meshes.

    For surface-aware grounding, supply the visual foot hull vertices in
    metres in the corresponding sole link frames, ordered left then right.
    """

    kinematics: Path
    nominal_motion: Callable[[object, Path], Path]
    hands: tuple[RigPoint, RigPoint]
    soles: tuple[RigPoint, RigPoint]
    head: str
    contact_root_slack_m: float = .32
    head_clearance_cm: float = 0.
    pose_factory: Callable[..., "ProfiledHoiPose"] | None = None
    sole_vertices_m: tuple = ()

    @classmethod
    def from_manifest(cls, kinematics, manifest, embodiment, *, nominal_motion):
        with Path(manifest).open(encoding="utf-8") as source:
            config = json.load(source)[embodiment]
        def points(role):
            return tuple(RigPoint(link,tuple(xyz)) for link,xyz in config[role])
        return cls(Path(kinematics),nominal_motion,points("hands"),points("soles"),
                   config["head"],float(config.get("contact_root_slack_m",.32)),
                   float(config.get("head_clearance_cm",0.)),
                   sole_vertices_m=tuple(config.get("sole_vertices_m", ())))


class ProfiledHoiPose:
    def __init__(self, profile, action, manifest, plan, *, contact, grounding, locking,
                 ground_height_cm, object_route):
        self.rig = ProfiledKinematics(profile.kinematics)
        self.contact = contact
        self.grounding = grounding
        self.locking = locking
        interaction = manifest.get("hoi_nav_interaction_type")
        self.carry_contact = contact and interaction == "carry"
        self.grounded_contact = contact and interaction in {"push", "pull", "shove", "drag"}
        self.profile = profile
        if (len(profile.hands)!=2 or len(profile.soles)!=2 or not isfinite(profile.contact_root_slack_m)
                or profile.contact_root_slack_m<0 or not isfinite(profile.head_clearance_cm)
                or profile.head_clearance_cm<0):
            raise ValueError("A target profile requires paired hands, paired feet and a nonnegative root bound")
        self.indices = np.asarray([self.rig.names.index(point.link)
                                   for point in (*profile.hands, *profile.soles)])
        self.local = np.asarray([point.local_m for point in (*profile.hands, *profile.soles)])
        if self.local.shape!=(4,3) or not np.isfinite(self.local).all():
            raise ValueError("Contact offsets must be finite three-dimensional points in metres")
        self.rig.names.index(profile.head)
        sole_to_sole = (self.rig.rest[self.indices[2],:3,3]-self.rig.rest[self.indices[3],:3,3])
        self.body_lateral_axis = self.rig.rest[0,:3,:3].T @ sole_to_sole
        joints = set()
        chain_drivers = []
        chains = []
        for index in self.indices:
            drivers = set()
            chain = []
            while index > 0:
                chain.append(index)
                drivers.update(op[0] for op in self.rig.operations[index])
                index = self.rig.parents[index]
            joints.update(drivers)
            chain_drivers.append(drivers)
            chains.append(chain + [0])
        self.adjust = tuple(self.rig.joints[i] for i in sorted(joints))
        # The last independent branch on each side starts at the shoulder.
        # Use its own bone lengths, independent of target scale and name.
        arms = [[link for link in path if link not in chains[1-i]]
                for i,path in enumerate(chains[:2])]
        self.shoulders = [path[-1] if path else self.indices[i] for i,path in enumerate(arms)]
        self.arm_reach = np.array([
            np.linalg.norm(np.diff(self.rig.rest[path,:3,3],axis=0),axis=1).sum()
            + np.linalg.norm(self.local[i]) for i,path in enumerate(arms)])
        leg_drivers = chain_drivers[2] | chain_drivers[3]
        arm_drivers = (chain_drivers[0] ^ chain_drivers[1]) - leg_drivers
        self.carry_legs = tuple(self.rig.joints[i] for i in sorted(leg_drivers))
        self.carry_arms = tuple(self.rig.joints[i] for i in sorted(arm_drivers))

        self.carry_joint_prior = np.full(len(self.rig.joints),.055)
        self.proximal_leg_axes = []
        for link in self.indices[2:]:
            current = int(link)
            # The two axes closest to the sole can roll it onto a surface.
            # Preserve the longer hip/knee chains that define gait posture.
            encountered = 0
            axes = set()
            while current > 0:
                for driver, factor, _, _, _ in self.rig.operations[current]:
                    if factor:
                        if encountered >= 2:
                            axes.add(driver)
                        encountered += 1
                current = self.rig.parents[current]
            self.proximal_leg_axes.append(sorted(axes))
        self.ground = (np.full(len(plan.source_frames),ground_height_cm) if object_route else
                       np.asarray(plan.humanoid_ground_route_cm[:, 2]))*.01
        self.previous_soles = None
        self.planted_soles = None
        self.previous_delta = None
        self.previous_angles = None
        self.hinge_step_limit = np.full(len(self.rig.joints), np.inf)
        self.hinge_flexion = {}
        self.landing_chains = [None, None]
        self.approach = getattr(plan, "approach", None)
        self.approach_offset = self.approach_report = None
        self.elbows = [None, None]
        # A contact link may be a fixed child of the wrist joint.
        self.wrists = [next((link for link in path if self.rig.operations[link]), None)
                       for path in arms]
        self.previous_landing_pose = None
        frame_interval = 1. / float(manifest["fps"])
        forward = np.cross(sole_to_sole, [0., 0., 1.])
        for chain_index, chain in enumerate(chains):
            role = "elbow" if chain_index < 2 else "knee"
            bend_direction = forward if role == "elbow" else -forward
            for link in chain:
                for operation in self.rig.operations[link]:
                    driver, factor, kind, _, _ = operation
                    role_names = f"{self.rig.names[link]} {self.rig.joints[driver]}".casefold()
                    if not factor or kind != "hinge" or role not in role_names:
                        continue
                    if role == "elbow":
                        self.elbows[chain_index] = link
                    if role == "knee":
                        proximal = chain[chain.index(link)+1:-1]
                        if proximal:
                            hip = max(proximal, key=lambda bone: np.linalg.norm(
                                self.rig.rest[bone, :3, 3] - self.rig.rest[link, :3, 3]))
                            self.landing_chains[chain_index-2] = (hip, link, chain[0])
                    limit = np.deg2rad(240.) * frame_interval / abs(factor)
                    self.hinge_step_limit[driver] = min(self.hinge_step_limit[driver], limit)
                    flexion = self.rig.flexion_bound(chain, link, operation, bend_direction)
                    if flexion is not None:
                        bounds, neutral, scale = flexion
                        self.rig.limits[driver] = bounds
                        self.hinge_flexion[driver] = (neutral, scale)
        self.joint_step_limit = self.hinge_step_limit.copy()
        self.previous_root_delta = None
        self.previous_root_rotation = None
        self._stance_previous_root = None
        self.previous_displayed_root = None
        self.displayed_root_step = None
        self.previous_source_xy = None
        self.filtered_source_step = np.zeros(2)
        self.previous_ground_correction = None
        self.root_seam_offset = np.zeros(2)
        self.support = None
        self.support_trace = []
        self.frame_interval = frame_interval
        self.carry_leg_length_m = max(np.linalg.norm(
            np.diff(self.rig.rest[chain, :3, 3], axis=0), axis=1).sum() for chain in chains[2:])
        self.needs_sole_surface = bool(self.contact and self.grounding and self.locking)

        source = action.resolve_replay()
        with np.load(profile.nominal_motion(action, source), allow_pickle=False) as motion:
            names = motion["dof_names"].tolist()
            if len(names) != len(set(names)) or set(names) != set(self.rig.joints):
                raise ValueError("Nominal robot clip has a different independent joint set")
            seed = motion["dof_pos"][:, [names.index(joint) for joint in self.rig.joints]]
            root = motion["root_pos"]
            world_rotation = motion["root_rot_xyzw"]
            source_fps = float(motion["fps"])
        if (len(seed)<2 or root.shape!=(len(seed),3) or world_rotation.shape!=(len(seed),4)
                or not isfinite(source_fps) or source_fps<=0.
                or not all(np.isfinite(track).all() for track in (seed,root,world_rotation))):
            raise ValueError("Invalid robot source transform clock")
        source_clock = np.arange(len(seed))
        replay_fps = float(manifest["fps"])

        progress = np.asarray(plan.source_progress)
        self.carry_entry_weight = _smoothstep(progress / .08)
        self.travel_weight = self.carry_entry_weight * _smoothstep((1. - progress) / .08)
        moving = np.flatnonzero((progress > 0.) & (progress < 1.))
        self.carry_arrival = moving[-1] + 1 if moving.size else len(progress)
        speed_cm_s = float(getattr(plan,"walking_speed_cm_s",0.))
        self.max_root_step = max(.06, .025*speed_cm_s/replay_fps)
        self.seam_decay = np.exp(-1./(.35*replay_fps))
        a, b = plan.source_frames, plan.source_blend_frames
        alpha = plan.source_blend_alpha[:,None]
        # A nominal clip can be retargeted at a different rate, but must
        # describe the same source segment and frame-zero.
        a = a*source_fps/replay_fps
        b = b*source_fps/replay_fps
        if min(a.min(), b.min()) < -1.e-5 or max(a.max(), b.max()) > source_clock[-1]+.501:
            raise ValueError("Nominal robot clip does not cover the HiPHI source clock")
        a, b = np.clip([a,b],0,source_clock[-1])
        seed = np.c_[seed,root[:,2]]
        def sample(coordinates):
            return np.stack([np.interp(coordinates,source_clock,column) for column in seed.T],axis=1)
        pose = (1-alpha)*sample(a)+alpha*sample(b)
        self.angles = pose[:,:-1]
        self.heights = pose[:,-1]
        rotation = Slerp(source_clock,Rotation.from_quat(world_rotation))
        first, second = rotation(a), rotation(b)
        yaw = Rotation.from_euler("z",-np.asarray(plan.actor_yaw_degrees).reshape(-1,1),degrees=True)
        self.route_heading = np.radians(-np.asarray(plan.actor_yaw_degrees))
        self.carry_route_xy = np.asarray(plan.ground_route_cm)[:, :2] * (UE_TO_MODEL[:2] * 100.)
        self.stance_route_xy = np.asarray(plan.humanoid_ground_route_cm)[:, :2] * (UE_TO_MODEL[:2] * 100.)
        travel_pose = yaw * first * Rotation.from_rotvec(alpha*(first.inv()*second).as_rotvec())
        if self.needs_sole_surface:
            stance = _source_stance_rotation(source, source_clock / source_fps)
            if stance is not None:
                reference = Slerp(source_clock, stance)
                start = reference(a)
                goal = yaw * start * Rotation.from_rotvec(alpha*(start.inv()*reference(b)).as_rotvec())
                travel_pose, self.angles = _stance_prior(
                    travel_pose, goal, self.angles, self.rig.limits, joints, replay_fps)
        self.rotations = travel_pose.as_matrix()
        if self.carry_contact:
            # A clip boundary can demand more knee flexion than one IK step.
            # Use the known route on both sides of the transition to prepare
            # the legs. Reproject the smoothed root frame to a proper rotation.
            from scipy.ndimage import gaussian_filter1d
            sigma = .075 * replay_fps
            average = gaussian_filter1d(self.rotations, sigma, axis=0, mode="nearest")
            u, _, vt = np.linalg.svd(average)
            u[:, :, -1] *= np.where(np.linalg.det(u @ vt) < 0., -1., 1.)[:, None]
            self.rotations = u @ vt
            legs = sorted(leg_drivers)
            self.angles[:, legs] = gaussian_filter1d(self.angles[:, legs], sigma, axis=0, mode="nearest")
        object_parts = [manifest["target_meshes"][i] for i in replay_object_indices(manifest)]
        self.object_index = next(index for index, part in enumerate(object_parts)
                                 if part.get("role") == "source_object")
        self.box_bounds = None
        self.grounded_palm_bounds = None
        self.grounded_palm_surface = None
        self.carry_vertices = None
        self.body_surface = None
        self.box_depth_trace_cm = []
        self.carried_offset = np.zeros(3)
        self.carried_reference = np.zeros(3)
        self.carried_residual_step = np.zeros(3)
        self.carried_local = None
        self.carried_offset_history = deque((np.zeros(3) for _ in range(3)), maxlen=3)
        self.carried_handoff = None
        self.prop_raise = 0.
        self.max_joint_limit_excess_rad = 0.
        self.max_hinge_step_excess_rad = 0.
        self.min_hinge_flexion_rad = {}
        self.grip_surface_points = [None,None]
        self.planned_box_centres = None
        self.placement_route = None
        self.placement_footprint = None
        if self.carry_contact or self.grounded_contact:
            part = object_parts[self.object_index]
            vertices = np.asarray(part["vertices"],dtype=float)*UE_TO_MODEL
            if self.carry_contact:
                self.carry_vertices = vertices
            triangles = np.asarray(part.get("triangles",()),dtype=int).reshape(-1,3)
            if len(triangles) >= 12:
                lower,upper = vertices.min(axis=0),vertices.max(axis=0)
                face = vertices[triangles]
                flat = np.stack([np.max(np.abs(face-side),axis=1)<.0001 for side in (lower,upper)],axis=1)
                is_box = np.all(upper>lower) and flat.any(axis=(1,2)).all() and flat.any(axis=0).all()
                bounds = (.5*(lower+upper),.5*(upper-lower))
                if self.grounded_contact and np.all(upper > lower):
                    self.grounded_palm_bounds = bounds
                    if not is_box:
                        self.grounded_palm_surface = MeshPalmSurface(vertices-bounds[0],triangles)
                if self.carry_contact and is_box:
                    self.box_bounds=bounds
                    if object_route:
                        self.planned_box_centres = np.asarray(plan.desired_centres_cm)
                        if self.needs_sole_surface:
                            centres = self.planned_box_centres*UE_TO_MODEL
                            remaining = np.r_[np.cumsum(np.linalg.norm(np.diff(centres[:,:2],axis=0),axis=1)[::-1])[::-1],0.]
                            self.placement_route = centres[-1],remaining
        self.anchors = manifest.get("object_relative_contacts",{})
        self.material_anchors = {}
        self.contact_weights = None
        if self.anchors:
            vertex = np.asarray(object_parts[self.object_index]["vertices"])*UE_TO_MODEL
            lower,upper = vertex.min(axis=0),vertex.max(axis=0)
            surface = None
            if manifest.get("object_relative_surface_kind")=="triangle_material_v1":
                from moveanyx.contact.object_relative_surface import surface_map
                surface = surface_map(manifest)
            for side, anchor in self.anchors.items():
                if surface is not None:
                    _, self.material_anchors[side], _ = surface.resolve(anchor)
                elif "normalized_surface" in anchor:
                    self.material_anchors[side] = (lower+upper)/2+np.asarray(anchor["normalized_surface"])*(upper-lower)/2
            source_weights = np.asarray(manifest["interaction_contact_weights"])
            clock = np.arange(len(source_weights))
            weight_a = np.stack([np.interp(plan.source_frames,clock,v) for v in source_weights.T],axis=1)
            weight_b = np.stack([np.interp(plan.source_blend_frames,clock,v) for v in source_weights.T],axis=1)
            self.contact_weights = (1-alpha)*weight_a+alpha*weight_b

    def _install_support(self, footprints):
        """Use material patches in the navigation solve, independent of the source clip."""
        if len(footprints) != 2:
            raise ValueError("Expected paired sole surfaces")
        self.sole_surfaces = tuple(_sole_hull(v) for v in footprints)
        length_cm = 100. * max(float(np.linalg.norm(np.ptp(v, axis=0))) for v in self.sole_surfaces)
        self.support = GroundedTransportSupport(length_cm, allow_short_recovery=True)
        self.support_side = None
        self.support_elapsed = 0.
        self.settle_seconds = 0.
        self.release_elapsed = 1.
        self.support_surfaces = None
        self.previous_foot_surfaces = None
        self.swing_speed_m_s = .06 * length_cm
        self.swing_lift_m = .0012 * length_cm
        self.sole_samples = tuple(_support_samples(v) for v in self.sole_surfaces)
        self.sample_interval = self.frame_interval
        for index in self.indices[2:]:
            while index > 0:
                for driver, factor, kind, _, _ in self.rig.operations[index]:
                    if factor:
                        speed = 11. if kind == "hinge" else self.swing_speed_m_s
                        limit = self.sample_interval * speed / abs(factor)
                        self.joint_step_limit[driver] = min(self.joint_step_limit[driver], limit)
                index = self.rig.parents[index]

        self.standing_patches = []
        for link, vertices in zip(self.indices[2:], self.sole_surfaces, strict=True):
            reference = self.rig.rest[link, :3, :3]
            world = vertices @ reference.T
            _, _, axes = np.linalg.svd(world[:, :2] - world[:, :2].mean(axis=0), full_matrices=False)
            length = world[:, :2] @ axes[0]
            if -length.min() > length.max():
                length = -length
            span = np.ptp(length)
            forefoot = length >= length.max() - .22*span
            heel = length <= length.min() + .22*span
            self.standing_patches.append((reference[2], heel, forefoot))
        if self.carry_contact:
            # Limit the real displayed joint step through grafted frames and
            # hand capture. Authoring discontinuities can affect upper-body
            # axes even when the leg's mechanical chain is already bounded.
            for operations in self.rig.operations:
                for driver, factor, kind, _, _ in operations:
                    if factor:
                        speed = 7.5 if kind == "hinge" else self.swing_speed_m_s
                        self.joint_step_limit[driver] = min(
                            self.joint_step_limit[driver], self.sample_interval*speed/abs(factor))

        if getattr(self, "approach", None) is not None:
            self._prepare_approach(self.approach)

    def _prepare_approach(self, approach):
        """Measure the grasp posture on the bound soles before acquiring any plant."""
        from moveanyx.hoi.planning.approach import solve_approach
        if None in self.elbows or None in self.wrists or None in self.landing_chains:
            return
        samples = approach.get("samples", [approach])
        ids = [sample["index"] for sample in samples]
        roots = np.repeat(np.eye(4)[None], len(ids), axis=0)
        roots[:, :3, :3] = self.rotations[ids]
        seed = np.clip(self.angles[ids], *self.rig.limits.T)
        poses = self.rig.forward(seed, roots)
        # Plan in the source pelvis XY frame. Absolute nominal height cancels
        # when the lowest point of the target shoe is placed on the floor.
        low = np.asarray([min(surface[:, 2].min() for surface in self._foot_surfaces(pose))
                          for pose in poses])
        xyz = poses[:, :, :3, 3] / UE_TO_MODEL
        xyz[:, :, 2] += (100. * (self.ground[ids] - low)
                          - np.asarray([sample["pelvis_z_cm"] for sample in samples]))[:, None]
        hips, knees, ankles = np.asarray(self.landing_chains).T
        delta, self.approach_report = solve_approach(
            approach, xyz[:, self.shoulders], xyz[:, self.elbows], xyz[:, self.wrists],
            xyz[:, hips], xyz[:, knees], xyz[:, ankles], self.support.foot_length_cm,
            np.inf if approach.get("persistent_stance") else 100. * self.profile.contact_root_slack_m)
        self.approach_offset = (np.asarray(approach["flow"]) @ delta) * UE_TO_MODEL[:2]

    def _bind_sole_support(self, links, local):
        # Take both contact patches from the same displayed geometry, also
        # when the profile contains an offline footprint. No prop dependency.
        if self.needs_sole_surface:
            self._install_support([local[links == link] for link in self.indices[2:]])

    def _points(self, poses):
        selected = poses[self.indices]
        return (selected[:,:3,:3] @ self.local[...,None])[...,0]+selected[:,:3,3]

    def planned_object_state(self, index, state):
        """Keep the profiled carry target on the object route.

        The hidden reference actor can move its own prop to match its hands.
        Its body-specific corrections are not targets for a second body.
        """
        if self.planned_box_centres is None:
            return state
        poses = np.array(state["object_poses"], dtype=float, copy=True)
        object_pose = poses[self.object_index]
        box_centre_cm = self.box_bounds[0] / UE_TO_MODEL
        object_pose[:3] = (self.planned_box_centres[index] -
                           Rotation.from_quat(object_pose[3:7]).apply(box_centre_cm))
        return dict(state, object_poses=poses)

    def solved_object_state(self, state):
        """Use the same solved prop position for the hand fit and the UE actor."""
        if not self.carried_offset.any():
            return state
        poses = np.array(state["object_poses"], dtype=float, copy=True)
        poses[self.object_index, :3] += self.carried_offset / UE_TO_MODEL
        return dict(state, object_poses=poses)

    def _carried_prop_reference(self, index, origin, carrier, body_weight):
        if index >= self.carry_arrival and self.carried_local is not None:
            duration = .65
            if self.carried_handoff is None:
                early, previous, last = self.carried_offset_history
                frames = duration / self.frame_interval
                self.carried_handoff = last, (last - previous) * frames, (last - 2.*previous + early) * frames**2
                # The displayed prop is the initial condition of the handoff.
                self.carried_reference = last.copy()
                self.carried_residual_step.fill(0.)
            position, velocity, acceleration = self.carried_handoff
            t = np.clip((index - self.carry_arrival + 1) * self.frame_interval / duration, 0., 1.)
            remaining = 1. - _smoothstep(t)
            # Match the last carried position, velocity and acceleration, and
            # reach the authored placement path with zero relative motion.
            correction = remaining * position + (1. - t)**3 * (
                t * (1. + 3. * t) * velocity + .5 * t**2 * acceleration)
            return correction, body_weight * remaining

        weight = body_weight * float(self.carry_entry_weight[index])
        if weight <= .02:
            return np.zeros(3), weight
        heading = Rotation.from_euler("z", self.route_heading[index])
        if self.carried_local is None:
            self.carried_local = heading.inv().apply(origin + self.carried_offset - carrier)
        return weight * (carrier + heading.apply(self.carried_local) - origin), weight

    def bind_surface(self, samples, bind_components, *, palm_axes=None):
        """Convert actual LOD0 bind vertices to each model link's coordinates."""
        values=np.asarray(samples,dtype=float)
        columns = 5 if palm_axes is not None else 4
        if values.ndim!=2 or values.shape[1]!=columns or not len(values) or not np.isfinite(values).all():
            raise ValueError("Carry box contact requires finite skinned surface samples")
        links=values[:,0].astype(int)
        if not np.array_equal(links,values[:,0]) or np.any((links<0)|(links>=len(self.rig.names))):
            raise ValueError("Carry surface sample references an unknown link")
        offset=(values[:,1:4]-bind_components[links,:3,3])*UE_TO_MODEL
        local=np.einsum("ni,nij->nj",offset,self.rig.rest[links,:3,:3])
        self._bind_sole_support(links, local)
        self.body_surface=(links,local)
        self._bind_body_samples()
        self.grounded_palms = None
        self.grounded_palm_trace = []
        self.grounded_penetration_trace = []
        if palm_axes is not None:
            axes = np.asarray(palm_axes, dtype=float) * [1., -1., 1.]
            if axes.shape != (2, 2, 3) or not np.isfinite(axes).all():
                raise ValueError("Grounded palm fitting requires two anatomical axes per wrist")
            self.grounded_palms = []
            self.grounded_palm_centres = [None, None]

            self.surface_anatomy = _palm_regions(self.rig, self.indices[:2], links, values[:,4])
            for i, wrist in enumerate(self.indices[:2]):
                finger, normal = axes[i] @ self.rig.rest[wrist,:3,:3]
                hand_indices = self.hand_samples[i]
                hand = local[hand_indices]
                hand_links = links[hand_indices]
                frames = self.rig.rest[hand_links]
                world = np.einsum("nij,nj->ni",frames[:,:3,:3],hand)+frames[:,:3,3]
                wrist_bind = self.rig.rest[wrist]
                hand = (world-wrist_bind[:3,3]) @ wrist_bind[:3,:3]
                core = hand[self.surface_anatomy[hand_indices] == 1]
                pad, fitted_normal = sample_palm_pad(core, finger, normal)
                self.grounded_palms.append((pad, finger, fitted_normal, hand))

    def _bind_body_samples(self):
        # The nearest shared hand ancestor is the torso. Arms can solve
        # independently, while a trunk or leg already inside the prop needs
        # room before the next stance foot location is chosen.
        def lineage(i):
            chain=[i]
            while chain[-1] > 0:
                chain.append(int(self.rig.parents[chain[-1]]))
            return chain

        left, right = (lineage(i) for i in self.indices[:2])
        shared = next(i for i in left if i in right)
        branch = {chain[chain.index(shared)-1] for chain in (left,right) if chain[0]!=shared}
        body_links = [i for i in range(len(self.rig.names)) if not branch.intersection(lineage(i))]
        self.body_samples = np.isin(self.body_surface[0], body_links)
        self.hand_samples = []
        for wrist in self.indices[:2]:
            descendants = [i for i in range(len(self.rig.names)) if wrist in lineage(i)]
            self.hand_samples.append(np.flatnonzero(np.isin(self.body_surface[0],descendants)))

    def _grip_surface_point(self, side, box, nominal, point, target):
        """Capture the outside of the hand facing its assigned material grip."""
        existing = self.grip_surface_points[side]
        if existing is not None:
            return existing
        indices = self.hand_samples[side]
        if not len(indices):
            return self.profile.hands[side]
        anchor = (target-box.centre_m) @ box.rotation
        face = np.argmax(np.abs(anchor)/box.half_extent_m)
        sign = 1. if anchor[face] >= 0. else -1.
        aligned = box.local_points(nominal[None],indices)[0]+(target-point)@box.rotation
        tangents = np.arange(3) != face
        nearby = (np.abs(aligned[:,tangents])<=box.half_extent_m[tangents]+.01).all(axis=1)
        if not np.any(nearby):
            return self.profile.hands[side]
        signed = aligned[:,face]*sign
        exterior = nearby & (signed <= signed[nearby].min()+.002)
        finger = indices[np.argmin(np.where(exterior,np.linalg.norm(aligned[:,tangents]-anchor[tangents],axis=1),np.inf))]
        captured = RigPoint(self.rig.names[box.links[finger]],tuple(box.samples_m[finger]))
        self.grip_surface_points[side]=captured
        return captured

    def _foot_surfaces(self, poses):
        return [vertices @ poses[link, :3, :3].T + poses[link, :3, 3]
                for link, vertices in zip(self.indices[2:], self.sole_surfaces, strict=True)]

    def _clear_placement_footprint(self, target):
        if self.placement_footprint is None:
            return target
        centre,axes,half = self.placement_footprint
        projected = (target[:,:2]-centre) @ axes
        # Move a swing goal onto the nearest clear side of the future
        # placement. The normal swing velocity/landing blend still applies.
        to_upper = half - projected.min(axis=0)
        to_lower = half + projected.max(axis=0)
        distance = np.r_[to_upper,to_lower]
        face = int(np.argmin(distance))
        if distance[face] <= 0.:
            return target
        cleared = target.copy()
        cleared[:,:2] += (1. if face < 2 else -1.) * axes[:,face%2] * distance[face]
        return cleared

    def _ground_support_targets(self, poses, floor, heading, travel=0., swing_follow=0., route_xy=None):
        surfaces = self._foot_surfaces(poses)
        low = np.asarray([surface[:, 2].min() for surface in surfaces])
        centres = [surface[:, :2].mean(axis=0) * 100. for surface in surfaces]
        last = self.previous_foot_surfaces
        carrying = getattr(self, "carry_contact", False)
        root_delta = getattr(self, "previous_root_delta", None)
        # A measured touchdown permits early release during double support.
        landed = last is None or last[self.support_side][:, 2].min() - floor <= .009
        can_land = True
        prefer_transfer = False
        if last is not None and self.placement_footprint is not None:
            stance, swing = last[self.support_side], last[1-self.support_side]
            stance_overlap = np.linalg.norm(self._clear_placement_footprint(stance)[0,:2] - stance[0,:2])
            swing_overlap = np.linalg.norm(self._clear_placement_footprint(swing)[0,:2] - swing[0,:2])
            prefer_transfer = stance_overlap > .005 and swing_overlap < 1.e-5
            if not carrying and getattr(self, 'prop_advance', None) is not None:
                # Anticipate contact during the minimum stance period. A
                # turning foot rotates about the material touchdown point.
                planted_gap = _sole_sweep_gap(
                    stance, self.support_anchor[:2], self.placement_footprint, self.prop_advance)
                touchdown = swing[np.argmin(swing[:, 2]), :2]
                landing_gap = _sole_sweep_gap(swing, touchdown, self.placement_footprint, self.prop_advance)
                can_land = landing_gap >= min(0., planted_gap)
                prefer_transfer |= (self.support_elapsed >= .14 and planted_gap < 0.
                                    and landing_gap > planted_gap and swing_overlap < 1.e-5)
        if carrying and last is not None and root_delta is not None:
            stance_side = self.support_side
            desired_pelvis = poses[0,:2,3]
            support_distance = np.linalg.norm(np.array([sole[:,:2].mean(axis=0) for sole in last])-desired_pelvis,axis=1)
            reach = self.support.reach_cm*.01
            # Give an already landed shoe priority if keeping the current
            # stance would require dragging the pelvis away from the clip.
            prefer_transfer |= (np.linalg.norm(root_delta) > .55*reach
                                and support_distance[1-stance_side] + .12*reach < support_distance[stance_side])
            # If a settled landing no longer reaches the intended path after
            # a turn, free the unloaded shoe before both legs reach their limit.
            step = self.support.carry_swing
            if step is not None and step.landing is not None:
                lateral_error = (desired_pelvis - self.previous_displayed_root[:2])
                lagging = desired_pelvis - last[1-stance_side][:,:2].mean(axis=0)
                prefer_transfer |= (np.linalg.norm(lagging) > reach and
                                    np.dot(lagging,lateral_error) > .25*reach*reach)
        landing_geometry = None
        previous_landing_pose = getattr(self, "previous_landing_pose", None)
        if previous_landing_pose is not None and last is not None:
            sole_frames = [(100. * sole[:, :2].mean(axis=0), 100. * sole[:, 2].min()) for sole in last]
            landing_geometry = (previous_landing_pose, sole_frames, (100. * floor,) * 2)
            if not carrying and self.support_elapsed >= .14:
                # A hip reaching the edge of the planted leg's shell cannot
                # continue to follow the hands. Prepare the nearer foot
                # before ankle roll and wrist drift absorb this conflict.
                hips, knees, ankles = np.moveaxis(previous_landing_pose, 1, 0)
                lengths = np.linalg.norm(hips-knees, axis=1) + np.linalg.norm(knees-ankles, axis=1)
                span = np.linalg.norm(hips-ankles, axis=1)
                distance = np.linalg.norm((hips-ankles)[:, :2], axis=1)
                planted = self.support_side
                other = 1 - planted
                residual = 100. * np.linalg.norm(last[planted] - self.support_target, axis=1).max()
                prefer_transfer |= (span[planted] + residual > lengths[planted]
                                    and distance[planted] > abs(hips[planted, 2] - ankles[planted, 2])
                                    and distance[other] + .12 * lengths[other] < distance[planted])
        projection = None
        if route_xy is not None and landing_geometry is not None:
            projection = 100.*trunk_projection(poses[0,:2,3], poses[self.shoulders,:2,3],
                                               poses[self.indices[:2],:2,3])
        support = self.support.update(centres, low * 100., self.sample_interval,
            can_transfer=can_land and self.support_elapsed >= self.settle_seconds,
            landing_clear=can_land,
            prefer_transfer=prefer_transfer,
            displayed_centres=None if last is None else [surface[:, :2].mean(axis=0)*100. for surface in last],
            displayed_gaps=None if last is None else [(surface[:, 2].min()-floor)*100. for surface in last],
            material_error_cm=self.support_trace[-1]["material_xy_drift_cm"] if last is not None else None,
            carry_travel=(poses[0, :2, 3] * 100., route_xy) if route_xy is not None else None,
            displayed_pelvis_cm=(self.previous_displayed_root[:2] * 100.
                                if route_xy is not None and getattr(self, "previous_displayed_root", None) is not None else None),
            landing_geometry=landing_geometry, projected_xy=projection)
        if prefer_transfer and not carrying and support.foot == self.support_side:
            support = replace(support, prepare_landing=True)
        self.planned_support = support
        side = support.foot
        if self.support_side != side:
            # Use the displayed pose at the contact boundary. The authored
            # pose can be far from that pose after coupled hand/root IK.
            self.support_surfaces = surfaces if last is None else last
            height_to_settle = abs(floor + .002 - self.support_surfaces[side][:, 2].min())
            self.settle_seconds = 0. if last is None else max(
                2.*self.sample_interval, 1.875 * height_to_settle / self.swing_speed_m_s)
            self.support_heading = heading
            self.support_vertex = int(np.argmin(self.support_surfaces[side][:, 2]))
            self.support_anchor = self.support_surfaces[side][self.support_vertex].copy()
            self.support_elapsed = 0.
            self.release_elapsed = 1. if last is None else 0.
            self.support_side = side
        else:
            self.support_elapsed += self.sample_interval
            self.release_elapsed += self.sample_interval
        progress = min(1., self.support_elapsed / self.settle_seconds) if self.settle_seconds else 1.
        settling = _smoothstep(progress)
        planted = self.support_surfaces[side].copy()
        turn = Rotation.from_euler("z", heading - self.support_heading)
        planted = turn.apply(planted - planted[self.support_vertex])
        if getattr(self, 'standing_patches', None):
            local = self.sole_surfaces[side]
            normal, heel, toe = self.standing_patches[side]
            attitude, _ = Rotation.align_vectors(planted-planted.mean(axis=0),local-local.mean(axis=0))
            up = attitude.apply(normal)
            correction = Rotation.align_vectors([[0.,0.,1.]],[up])[0]
            reference_roll = surfaces[side][toe,2].min() - low[side] < .003
            roll = (_smoothstep((surfaces[side][heel,2].min()-low[side]-.025)/.06)
                    * _smoothstep((floor+.04-low[1-side])/.035)) if reference_roll else 0.
            flatten = _smoothstep(self.support_elapsed/.14)*(1.-.65*roll)
            planted = Rotation.from_rotvec(flatten*correction.as_rotvec()).apply(planted)
            next_vertex = int(np.argmin(planted[:,2]))
            if last is not None and planted[self.support_vertex,2]-planted[next_vertex,2] > .007:
                # When the support rolls off its old material point, ground
                # the lowest patch from the last displayed pose.
                planted -= planted[next_vertex]
                self.support_vertex = next_vertex
                self.support_anchor = last[side][next_vertex].copy()
        planted += self.support_anchor
        planted[:, 2] += settling * (floor + .002 - planted[:, 2].min())
        self.support_target = planted
        constraints, bounds = [], []
        for i, (sole, local, indices) in enumerate(zip(self.profile.soles, self.sole_surfaces, self.sole_samples, strict=True)):
            root_follow = 0.
            if i == side:
                target = planted
                strength = 560. + 12.*travel
                if carrying:
                    strength += 1200.*(1.-travel)
                indices = np.union1d(indices, [self.support_vertex])
                self.support_track_count = len(indices)
            elif last is not None:
                # Inertialize the released foot while continuing to follow the
                # authored swing. The blend starts from the rendered foot,
                # including its orientation, and relaxes over several frames.
                # The old sole can stay briefly in double support while the
                # new one descends. Even an imperfect landing has a finite
                # deadline, so a clearance residual cannot freeze both legs.
                release = self.release_elapsed if landed else max(0., self.release_elapsed - self.settle_seconds)
                following = _smoothstep(release / max(.08, 2.*self.sample_interval))
                target = (1. - following) * self.support_surfaces[i] + following * surfaces[i]
                strength = 1. + 19. * (1. - following)
                if carrying:
                    root_follow = following*swing_follow
            else:
                target = surfaces[i]
                strength = 1.
                root_follow = swing_follow if carrying else 0.
            if not carrying and i != side and (last is None or self.release_elapsed > 0.):
                target = self._clear_placement_footprint(target)
            follow_offset = root_delta*root_follow if root_follow and root_delta is not None else np.zeros(3)
            target = target + follow_offset
            if i != side and last is not None and self.release_elapsed > 0.:
                prior = last[i]
                if support.landing_offset_cm is not None:
                    target = target.copy()
                    target[:, :2] += .01 * following * np.asarray(support.landing_offset_cm)
                if support.swing_center_cm is not None:
                    prior_frame, _ = Rotation.align_vectors(
                        prior-prior.mean(axis=0), local-local.mean(axis=0))
                    normal = prior_frame.apply(self.standing_patches[i][0])
                    level = Rotation.align_vectors([[0., 0., 1.]], [normal])[0]
                    target = Rotation.from_rotvec(_smoothstep(
                        1. - support.swing_clearance_cm / (self.support.foot_length_cm * .22)
                    ) * level.as_rotvec()).apply(prior - prior.mean(axis=0))
                    target[:, :2] += np.asarray(support.swing_center_cm) * .01
                    target[:, 2] += floor + .002 + .01 * support.swing_clearance_cm - target[:, 2].min()
                    target = self._clear_placement_footprint(target)
                    root_follow = 0.
                    follow_offset.fill(0.)
                    strength = max(strength, 14.)
                elif support.prepare_landing:
                    # The shoe has advanced far enough relative to the
                    # planted shoe. Set it down where it actually arrived
                    # before transferring the world-space support anchor.
                    target = self._clear_placement_footprint(prior).copy()
                    target[:, 2] += floor + .002 - target[:, 2].min()
                    root_follow = 0.
                    follow_offset.fill(0.)
                elif carrying and self.placement_footprint is not None and target[:,2].min() < floor+.025:
                    target = self._clear_placement_footprint(target)
                if not carrying:
                    target = self._clear_placement_footprint(target)
                    if self.placement_footprint is not None and getattr(self, "prop_advance", None) is not None:
                        target = _swept_landing(target, self.placement_footprint, self.prop_advance)
                offset = target - prior
                planar = np.linalg.norm(offset[:, :2].mean(axis=0))
                step_limit = self.swing_speed_m_s * self.sample_interval
                # Extra lift is only useful when the swing goal would drag
                # along the floor. Keep a stationary foot and the original
                # swing height when they already satisfy this condition.
                gap = target[:, 2].min() - floor
                lift = (self.swing_lift_m * _smoothstep((planar / step_limit - .12) / .88)
                        if landed and not support.prepare_landing and support.swing_center_cm is None else 0.)
                target = target.copy()
                target[:, 2] += max(0., lift - gap)
                offset = target - prior
                distance = np.linalg.norm(offset, axis=1).max()
                target = prior + offset * min(1., step_limit / max(distance, 1.e-9))
                strength = max(8.-5.*swing_follow if carrying else 8., strength)
            if i != side and getattr(self, "standing_patches", None):
                # A swing foot is about to support weight. Guide its sole
                # towards level well before reaching the floor, preserving
                # this step's planned bottom height and stride.
                sole_up = self.standing_patches[i][0]
                rotation = Rotation.align_vectors(target-target.mean(axis=0), local-local.mean(axis=0))[0]
                level = Rotation.align_vectors([[0.,0.,1.]],[rotation.apply(sole_up)])[0]
                h = target[:,2].min()
                alpha = _smoothstep(1.-max(0.,h-floor)/(.5*self.support.foot_length_cm*.01))
                middle = target.mean(axis=0)
                target = middle + Rotation.from_rotvec(alpha*level.as_rotvec()).apply(target-middle)
                target[:,2] += h - target[:,2].min()
                if carrying:
                    # Keep the measured swing goal in world coordinates.
                    # A second root-follow correction inside the IK solve
                    # would add the pelvis displacement back into this step.
                    max_swing = floor + .45 * self.support.foot_length_cm * .01
                    target[:, 2] += min(0., max_swing - h)
                    root_follow = 0.
                    follow_offset.fill(0.)
                    strength = max(strength, 10.)
            for k in indices:
                # A fixed prop induces more torque at the feet than a moving
                # grasp. Spread this load over the patch to resist ankle roll.
                point_strength = 3. * strength if i == side and k == self.support_vertex else strength
                constraints.append(RobotPointTrack(sole.link,local[k],(target[k]-follow_offset)[None],
                                                   np.array([point_strength]),root_follow))
            bounds.append(RobotSoleClearance(sole.link, local, np.array([floor + .002]),
                None if last is None else last[i], self.swing_speed_m_s * self.sample_interval))
        return constraints, bounds

    def frame(self, index, state):
        if self.needs_sole_surface and self.support is None:
            # Offline runners may supply the same link-space geometry directly.
            vertices = getattr(getattr(self, "profile", None), "sole_vertices_m", ())
            if not vertices:
                raise ValueError("HOI Nav foot locking requires both sole surfaces before playback")
            self._install_support(vertices)
        root = np.eye(4)
        root[:3,:3] = self.rotations[index]
        if self.support:
            rotation = Rotation.from_matrix(root[:3,:3])
            filter_attitude=getattr(self,"loaded_limit_attitude",None)
            if filter_attitude is not None:
                rotation=filter_attitude(rotation,6.*self.sample_interval)
            elif self.previous_root_rotation is not None:
                turn = (self.previous_root_rotation.inv() * rotation).as_rotvec()
                maximum_turn = 6. * self.sample_interval
                rotation = self.previous_root_rotation * Rotation.from_rotvec(
                    turn * min(1., maximum_turn / max(np.linalg.norm(turn), 1.e-9)))
            self.previous_root_rotation = rotation
            root[:3,:3] = rotation.as_matrix()
        # Grounding a source preview may correct its pelvis to suit that
        # skeleton. Plan this rig from the ungrounded route, then let its
        # own loaded feet determine any required support displacement.
        base = state.get("uncorrected_source_pelvis")
        if base is None:
            base = state["source_pelvis"]
        root[:3,3] = np.asarray(base[:3])*UE_TO_MODEL
        source_xy = root[:2,3].copy()
        self.root_seam_offset *= self.seam_decay
        if self.previous_source_xy is not None:
            discontinuity = source_xy-self.previous_source_xy
            step = np.linalg.norm(discontinuity)
            if step>self.max_root_step:
                # A phase boundary can change the source root offset in one
                # frame. Maintain continuity and release that offset gradually.
                self.root_seam_offset -= discontinuity*(1.-self.max_root_step/step)
            if self.carry_contact:
                measured = discontinuity*min(1.,self.max_root_step/max(step,1.e-9))
                self.filtered_source_step += .35*(measured-self.filtered_source_step)
        root[:2,3] += self.root_seam_offset
        approach_offset = getattr(self, "approach_offset", None)
        if approach_offset is not None:
            root[:2, 3] += approach_offset[index]
        self.previous_source_xy = source_xy
        root[2,3] = self.heights[index]
        lower, upper = self.rig.limits.T
        seed = np.clip(self.angles[index], lower, upper)
        authored_seed = seed
        nominal = self.rig.forward(seed[None],root[None])[0]
        points = self._points(nominal)
        if self.grounding:
            lowest = min(foot[:, 2].min() for foot in self._foot_surfaces(nominal)) if self.support else points[2:, 2].min()
            correction = self.ground[index] - float(lowest)
            if self.carry_contact and self.previous_ground_correction is not None:
                # A distant nominal foot can suddenly become the lowest
                # vertex. Keep that detector from moving the entire pelvis in
                # one frame; surface IK still enforces the actual floor.
                limit = .9 * self.frame_interval
                correction = self.previous_ground_correction + np.clip(
                    correction-self.previous_ground_correction,-limit,limit)
            self.previous_ground_correction = correction
            root[2,3] += correction
            points[:,2] += correction
            nominal[:, 2, 3] += correction

        prop = np.asarray(state["object_poses"][self.object_index])
        prop_rotation = Rotation.from_quat(prop[3:7]*UE_QUAT_TO_MODEL)
        held_box=None
        palm_box = None
        palm_bounds = getattr(self, "grounded_palm_bounds", None)
        palm_surface = getattr(self, "grounded_palm_surface", None)
        if palm_bounds is not None and self.body_surface is not None:
            centre,half = palm_bounds
            palm_box = HeldBoxClearance(*self.body_surface,prop[:3]*UE_TO_MODEL+prop_rotation.apply(centre),
                                        prop_rotation.as_matrix(),half,self.body_samples)
            if palm_surface is None:
                held_box = palm_box
                if self.support:
                    # Reserve the grounded prop's footprint for swing goals.
                    # The existing support phase, landing reach and step-speed
                    # bounds still apply to the detour.
                    basis = held_box.rotation
                    tangent = basis[:2,np.argmin(np.abs(basis[2]))]
                    tangent = tangent/np.linalg.norm(tangent)
                    axes = np.column_stack((tangent,[-tangent[1],tangent[0]]))
                    half_xy = np.abs(axes.T @ basis[:2,:]) @ half + .005
                    self.placement_footprint = held_box.centre_m[:2], axes, half_xy
                    horizon = index + max(1, round(.20/self.frame_interval))
                    future_xy = .01 * (self.carry_route_xy[index:horizon+1] - self.carry_route_xy[index])
                    yaw = self.route_heading[index] - self.route_heading[index:horizon+1]
                    self.prop_advance = future_xy, Rotation.from_euler("z", yaw).as_matrix()[:,:2,:2]
        if self.box_bounds is not None and self.body_surface is not None:
            centre,half=self.box_bounds
            held_box=HeldBoxClearance(*self.body_surface,prop[:3]*UE_TO_MODEL+prop_rotation.apply(centre),
                                      prop_rotation.as_matrix(),half,self.body_samples)
            self.placement_footprint = None
            if self.placement_route is not None:
                goal, remaining = self.placement_route
                basis = held_box.rotation
                extent_z = np.abs(basis[2]) @ half
                bottom = goal[2]-extent_z
                # Reserving the final footprint for the whole last metre
                # sends a crossing swing around a box that is still airborne.
                # Set down clear of it once the prop is about to reach ground.
                horizon = index+max(1,round(.32/self.frame_interval))
                next_bottom = self.planned_box_centres[index:horizon+1,2].min()*.01-extent_z
                if (bottom <= self.ground[index]+.02 and next_bottom <= self.ground[index]+.045
                        and
                        remaining[index] < 3.*self.support.reach_cm*.01 + 2.*np.linalg.norm(half[:2])):
                    axis = basis[:2,np.argmin(np.abs(basis[2]))]
                    axis = axis/np.linalg.norm(axis)
                    axes = np.column_stack((axis,[-axis[1],axis[0]]))
                    projection = np.abs(axes.T @ basis[:2,:])
                    self.placement_footprint = goal[:2], axes, projection @ half + .005
        targets = points.copy()
        contact_points = list((*self.profile.hands,*self.profile.soles))
        weights = np.zeros(4)
        palm_targets = {}
        grounding_hand_targets = {}
        palms = getattr(self, "grounded_palms", None)
        if self.contact:
            for i, side in enumerate(("left","right")):
                weight = (float(self.contact_weights[index,i]) if side in self.material_anchors else
                          float(state.get(f"source_{side}_hand_contact_alpha",0.)))
                if weight == 0.:
                    self.grip_surface_points[i] = None
                    if palms is not None:
                        self.grounded_palm_centres[i] = None
                    continue
                local = state.get(f"source_{side}_object_anchor_local")
                if local is not None:
                    local = np.asarray(local)*UE_TO_MODEL
                elif side in self.material_anchors:
                    local = self.material_anchors[side]
                else:
                    raise ValueError(f"Missing active {side} source contact anchor at task frame {index}")
                targets[i] = prop[:3]*UE_TO_MODEL+prop_rotation.apply(local)
                weights[i] = weight
                if palm_box is not None and palms is not None:
                    grounding_hand_targets[i] = targets[i].copy()
                    pad, finger, normal, hand = palms[i]
                    direction = nominal[self.indices[i]]
                    key = f"source_{side}_palm_patch_face"
                    axis, sign = state.get(key+"_axis"),state.get(key+"_sign")
                    face = None
                    if axis in (0,1,2) and sign in (-1.,1.):
                        axis = int(axis)
                        face = axis, sign * np.sign(UE_TO_MODEL[axis])
                    placement = self.grounded_palm_centres[i]
                    if placement is None:
                        other_side = ("right","left")[i]
                        other = state.get(f"source_{other_side}_object_anchor_local")
                        opposite = (np.asarray(other)*UE_TO_MODEL if other is not None
                                    else self.material_anchors.get(other_side))
                        face = _grasp_face(local,opposite,palm_bounds,face)
                        loaded_hand=getattr(self,"loaded_hand_reference",None)
                        grip_hand=loaded_hand(i) if loaded_hand is not None else hand
                        placement = _seat_pad(pad, finger, normal, grip_hand, direction, palm_box,
                            targets[i], palm_surface, face)
                        self.grounded_palm_centres[i] = placement
                    axis, sign, local_patch = placement
                    placed = palm_box.centre_m + local_patch @ palm_box.rotation.T
                    approach = pad @ direction[:3,:3].T + direction[:3,3]
                    cloud = approach + _smoothstep(weight)*(placed-approach)
                    if hasattr(palm_surface,"clear_patch"):
                        current_hand=self.loaded_hand_points(nominal,i)
                        cloud=palm_surface.clear_patch(cloud,pad,current_hand,palm_box,axis,sign)
                    contact_points[i] = RigPoint(contact_points[i].link, tuple(pad.mean(axis=0)))
                    targets[i] = cloud.mean(axis=0)
                    palm_targets[i] = cloud, axis, sign
                elif held_box is not None and weight >= .05:
                    contact_points[i] = self._grip_surface_point(i,held_box,nominal,points[i],targets[i])

        constraints, bounds = [], []
        if approach_offset is None and self.previous_angles is None and weights[:2].sum() > 0.:
            # A clip can start mid-grasp. Translate the initial stance before
            # capturing a planted sole, so the legs need not bridge the
            # difference between the reference pelvis and this rig's reach.
            predicted = np.array([nominal[self.indices[i],:2,:3] @ contact_points[i].local_m
                                  + nominal[self.indices[i],:2,3] for i in range(2)])
            start_bias = np.average(targets[:2,:2]-predicted, axis=0, weights=weights[:2])
            start_bias *= _smoothstep(weights[:2].max()) * min(
                1., self.profile.contact_root_slack_m/max(np.linalg.norm(start_bias),1.e-9))
            self.root_seam_offset += start_bias
            root[:2,3] += start_bias
            nominal[:,:2,3] += start_bias
            points[:,:2] += start_bias
            targets[2:,:2] += start_bias
        swing_follow = 0.
        approach_tracks = []
        if self.support:
            if self.carry_contact:
                lateral = (root[:3,:3] @ self.body_lateral_axis)[:2]
                scale = np.linalg.norm(lateral)*np.linalg.norm(self.filtered_source_step)
                ratio = abs(lateral @ self.filtered_source_step)/max(scale,1.e-9)
                # A lateral shuttle needs the source's closing and opening
                # legs. With forward travel, world landing goals already
                # follow the authored step and need no moving-frame bias.
                swing_follow = self.travel_weight[index]*_smoothstep((ratio-.60)/.28)
            constraints, bounds = self._ground_support_targets(
                nominal,self.ground[index],self.route_heading[index],self.travel_weight[index],swing_follow,
                self.stance_route_xy[index])
        elif self.locking:
            soles = points[2:]
            height_band, step_band = .012, .018
            supported = soles[:,2] <= self.ground[index]+height_band
            if self.previous_soles is not None:
                slow = np.linalg.norm(soles[:,:2]-self.previous_soles[:,:2],axis=1)<step_band
                supported &= slow
            if self.planted_soles is not None:
                planted = supported & np.isfinite(self.planted_soles).all(axis=1)
                targets[2:][planted] = self.planted_soles[planted]
            targets[2:][supported,2] = self.ground[index]
            self.planted_soles = np.where(supported[:,None],targets[2:],np.nan)
            approach_tracks = _approaching_feet(self.profile.soles, soles, self.previous_soles,
                                               supported, self.ground[index], height_band, step_band)
            self.previous_soles = soles.copy()
            weights[2:] = 2.*supported
            bounds = [RobotSoleClearance(sole.link, np.array([sole.local_m]), np.array([self.ground[index]]))
                      for sole in self.profile.soles]

        drop = 0.
        carried_prop = None
        predicted_root = None
        root_motion_weight = 0.
        root_xy_weight = None
        body_weight = 0.
        nominal_root_position = root[:3, 3].copy()
        # A planted foot still needs a floating pelvis when both hands release.
        # Carried loads already use a three-axis root budget. Apply the
        # planar budget to every other loaded stance, including rigid anchors.
        bound_xy = ((self.grounded_contact or self.support is not None)
                    and not self.carry_contact and self.previous_displayed_root is not None)
        root_slack = self.profile.contact_root_slack_m if weights.any() or constraints or bound_xy else 0.
        adjust_joints = self.adjust
        if self.carry_contact:
            if held_box is not None:
                bottom = held_box.centre_m[2] - np.abs(held_box.rotation[2]) @ held_box.half_extent_m
            else:
                bottom = float(prop[2]*UE_TO_MODEL[2] + (self.carry_vertices @ prop_rotation.as_matrix()[2]).min())
            freedom = _smoothstep((bottom-self.ground[index]-.015)/max(.105,.36*self.carry_leg_length_m))*min(1.,2.*weights[:2].max())
            if index == 0 or index == len(self.angles)-1:
                freedom = 0.
            body_weight = freedom if constraints and self.carry_legs and self.carry_arms else 0.
            root_slack = min(.16, root_slack)
            root_motion_weight = 2.3*float(self.travel_weight[index])
            if self.previous_displayed_root is not None and self.previous_root_delta is not None:
                # Rebase across changes in the authored route and height
                # before applying the correction-rate bound.
                drift = root[:3,3]+self.previous_root_delta-self.previous_displayed_root
                stride = .9*self.frame_interval
                self.previous_root_delta = self.previous_root_delta - (drift-np.clip(drift,-stride,stride))
            if self.displayed_root_step is not None and root_motion_weight > .01:
                predicted_root = (self.previous_displayed_root+self.displayed_root_step)[None]
            pelvis_bias = .01 * np.asarray(self.planned_support.pelvis_bias_cm) if self.support else np.zeros(2)
            if np.linalg.norm(pelvis_bias) > 1.e-4:
                if predicted_root is None:
                    predicted_root = root[None, :3, 3].copy()
                bias_size = np.linalg.norm(pelvis_bias)
                direction = pelvis_bias / bias_size
                existing = (predicted_root[0, :2] - root[:2, 3]) @ direction
                step = np.clip(bias_size - existing, 0., .18 * self.frame_interval)
                predicted_root[0, :2] += direction * step
                root_motion_weight = max(root_motion_weight, 2.3)
            # Account for the horizontal arm extension needed to hold the load.
            span = np.linalg.norm(nominal[self.shoulders,:2,3] - targets[:2,:2], axis=1)
            drop = _reach_lowering(nominal[self.shoulders,:3,3], targets[:2], self.arm_reach,
                                   weights[:2], horizontal_span=span)
            # Prepare a reachable height before the prop first rises. Allow
            # time to seat the palms without changing their contact weights.
            if not weights[:2].any() and self.planned_box_centres is not None and held_box is not None:
                z = self.planned_box_centres[:, 2] * UE_TO_MODEL[2]
                rise = np.flatnonzero(z > z[0] + .005)
                if rise.size and index < rise[0]:
                    until = (rise[0] - index) * self.frame_interval
                    top = held_box.centre_m[2] + np.abs(held_box.rotation[2]) @ held_box.half_extent_m
                    goals = np.broadcast_to(held_box.centre_m,(2,3)).copy()
                    goals[:, 2] = top
                    span = np.linalg.norm(nominal[self.shoulders,:2,3] - goals[:,:2],axis=1)
                    need = _reach_lowering(nominal[self.shoulders,:3,3],goals,self.arm_reach,
                                           np.ones(2), horizontal_span=span)
                    drop = max(0., min(self.profile.contact_root_slack_m,need) - .9*max(0.,until-.25))
            if drop > 0.:
                root_slack = min(self.profile.contact_root_slack_m,root_slack+drop)
                lowered = root[:3,3].copy()
                lowered[2] -= min(drop,root_slack)
                if predicted_root is None:
                    predicted_root = lowered[None]
                else:
                    predicted_root[0,2] = min(predicted_root[0,2],lowered[2])
                # Lowering estimates a vertical reach deficit. Keep the
                # existing horizontal prediction weight so the pelvis can
                # advance under the load while the planted sole remains fixed.
                root_xy_weight = root_motion_weight
                root_motion_weight = max(root_motion_weight,4.5*_smoothstep(drop/.08))
                if self.previous_angles is None:
                    # A straight knee has no first-order vertical response.
                    # Seed the first solve off that singularity. The same
                    # joint limits and foot constraints still apply.
                    seed = seed.copy()
                    for chain in self.landing_chains:
                        if chain is None:
                            continue
                        desired = _knee_flexion(nominal[list(chain),:3,3],min(drop,root_slack))
                        if desired is None:
                            continue
                        for driver,*_ in self.rig.operations[chain[1]]:
                            if driver in self.hinge_flexion:
                                neutral,scale = self.hinge_flexion[driver]
                                seed[driver] = neutral + desired/scale
            if root_slack > 0.:
                room = _release_budget(nominal_root_position, self.previous_displayed_root,
                                       root_slack, self.profile.contact_root_slack_m, .9*self.frame_interval)
                root_slack = room[2]
            if body_weight > 0.:
                # Resolve the planted sole and pelvis before hand/prop fitting.
                # Scale horizontal room to the leg's reach so the route can
                # advance without hauling the planted foot out of its anchor.
                planar_slack = min(self.profile.contact_root_slack_m,
                                   max(root_slack, .45 * self.carry_leg_length_m))
                body_slack = _release_budget(nominal_root_position, self.previous_displayed_root,
                    (planar_slack, planar_slack, root_slack), self.profile.contact_root_slack_m, .9*self.frame_interval)
                body_prediction,body_vertical,body_horizontal=predicted_root,root_motion_weight,root_xy_weight
                smoothing=getattr(self,"loaded_root_prediction",None)
                if smoothing is not None:
                    body_prediction,body_vertical,body_horizontal=smoothing(
                        predicted_root,root_motion_weight,root_xy_weight)
                body = fit_contact_points(
                    self.rig, seed[None], root[None], constraints, self.carry_legs,
                    joint_prior=self.carry_joint_prior, temporal_prior=.05,
                    previous_delta=self.previous_delta, root_slack_m=body_slack,
                    previous_root_delta=self.previous_root_delta, sole_clearance=bounds,
                    previous_angles=self.previous_angles, joint_step_limit=self.joint_step_limit,
                    root_step_limit_m=.90*self.frame_interval, predicted_root_m=body_prediction,
                    root_motion_weight=body_vertical, root_xy_weight=body_horizontal,
                )
                seed = (1.-body_weight)*seed + body_weight*body.angles[0]
                root[:3, 3] += body_weight*(body.roots[0, :3, 3]-root[:3, 3])

            preferred, carry_follow = self._carried_prop_reference(
                index, prop[:3]*UE_TO_MODEL, root[:3, 3], body_weight)
            slack = freedom*(np.array([.12,.12,.075])+body_weight*np.array([.15,.15,.085]))
            prop_lower = -slack
            prop_lower[2] = max(prop_lower[2], min(0.,self.ground[index]-bottom))
            preferred = np.clip(preferred,prop_lower,slack)
            # If a planted lower body and the load conflict, project the
            # load reference away from the measured torso and thigh samples.
            # The moving reference must include this geometry before imposing
            # acceleration bounds on the residual hand correction.
            if held_box is not None and held_box.body_links is not None and body_weight > 0.:
                self.prop_raise = max(0.,self.prop_raise-.30*self.frame_interval)
                unraised = preferred[2]
                preferred[2] = min(slack[2],unraised+self.prop_raise)
                torso = held_box.body_links
                location = root[:3,3]
                guess = self.carried_offset + preferred - self.carried_reference
                reference = np.clip(guess + self.carried_residual_step, prop_lower, slack)
                local = held_box.local_points(self.rig.forward(seed[None], root[None]), torso)[0]
                local -= reference @ held_box.rotation
                radial = location - held_box.centre_m - reference
                radial[2] = 0.
                inward = radial / max(np.linalg.norm(radial), 1.e-9)
                direction = inward @ held_box.rotation
                half = held_box.half_extent_m
                overlap = local[(np.abs(local) < half).all(axis=1)]
                if len(overlap):
                    gap = half - overlap * np.sign(direction)
                    escape = (gap / np.maximum(np.abs(direction),1.e-9)).min(axis=1).max()
                    preferred = np.clip(preferred - inward * min(.03, escape)*body_weight,
                                        prop_lower,slack)
                    # A radial retreat can run into the path envelope. If the
                    # remaining conflict is with the underside, raise the
                    # reachable lower face rather than forcing the shin in.
                    retreat = np.clip(reference-inward * min(.03,escape), prop_lower,slack)
                    after = overlap - (retreat-reference) @ held_box.rotation
                    blocked = after[(np.abs(after) < half - .008).all(axis=1)]
                    if len(blocked):
                        down = -held_box.rotation[2]
                        travel = (half - .006 - blocked*np.sign(down)) / np.maximum(np.abs(down),1.e-9)
                        clearance = float(travel.min(axis=1).max())
                        lift = retreat[2] + clearance
                        if lift <= slack[2]:
                            self.prop_raise += min(.90*self.frame_interval, max(0.,lift-reference[2]))
                            preferred[2] = min(slack[2], unraised+self.prop_raise)
                if self.prop_raise > 0.:
                    dz = .60*self.frame_interval
                    z0 = self.carried_reference[2]
                    preferred[2] = np.clip(np.clip(preferred[2],z0-dz,z0+dz),prop_lower[2],slack[2])
            carried_prop = CarriedPropFit(
                (0,1), np.array([[prop_lower,slack]]),
                self.carried_offset+preferred-self.carried_reference,
                (.7 - .4 * carry_follow) * self.frame_interval,
                penetration_m=.008, reference_offset_m=preferred[None],
                reference_weight=.55 + 1.75 * carry_follow,
                previous_residual_step_m=self.carried_residual_step,
                residual_acceleration_m=(.015 - .0135 * carry_follow) * (30. * self.frame_interval)**2,
            )
            self.carried_reference = preferred
        if np.any(weights) or constraints or held_box is not None or bound_xy:
            pressure = np.zeros(2)
            previous_delta = self.previous_delta
            final_room = root_slack
            if body_weight > 0.:
                # Probe the exact locked links with the last displayed arm
                # posture on this frame's support fit. Include the common
                # trunk and the distal link carrying the material contact.
                probe = seed if self.previous_angles is None else self.previous_angles
                pose = self.rig.forward(probe[None], root[None])[0]
                pressure = body_weight * _loaded_grip_pressure(
                    self.rig, pose, contact_points[:2], targets[:2], weights[:2],
                    carried_prop, .90 * self.frame_interval)
                predicted_root, root_motion_weight, root_xy_weight = _loaded_root_prior(
                    root[:3, 3], predicted_root, root_motion_weight, root_xy_weight,
                    body_weight, pressure)
                # Solve hands, trunk, knees and sole patches together. Both
                # stages use the same nominal origin and previous correction:
                # no second budget for translation and no double-counting the
                # displacement of the warm-started legs.
                root[:3, 3] = nominal_root_position
                final_room = root_slack + body_weight * (body_slack - root_slack)
                if previous_delta is not None:
                    previous_delta = previous_delta - (seed - authored_seed)
            if self.previous_angles is not None:
                fixed = np.array([joint not in adjust_joints for joint in self.rig.joints])
                seed = seed.copy()
                seed[fixed] = np.clip(seed[fixed], self.previous_angles[fixed] - self.hinge_step_limit[fixed],
                                     self.previous_angles[fixed] + self.hinge_step_limit[fixed])
            # A planted footprint uses several simultaneous material points.
            # Keep each active hand competitive with that denser observation
            # without weakening either task's world-space verification.
            solve_weights = weights.copy()
            if carried_prop is not None:
                # Keep the grip off the soft end of the least-squares objective.
                # A step-locked ankle and a carried hand are simultaneous contacts.
                # Recover grip authority as the load loses mobility near the floor.
                grip_strength = 1. + 10.*(1.-body_weight) * _smoothstep(drop/.08)
                solve_weights[:2] *= 1. + 3. * grip_strength * _smoothstep(weights[:2])
                solve_weights[:2] *= 1. + 3. * pressure
            if carried_prop is not None or palm_targets:
                # A single sole landmark must still carry the stance load
                # against a distributed palm. Mesh footprints contribute
                # separate constraints and have zero point weights here.
                solve_weights[2:] *= 24.
            if constraints:
                # Use a gentle approach while the contact confidence is low.
                # The full hand objective is active once the grasp is scored.
                # Give the fixed prop's hands priority during acquisition.
                # Fade that extra weight as travel starts, leaving the
                # support solver the same authority over its planted patch.
                entry = 1. - self.carry_entry_weight[index] if self.grounded_contact else 0.
                strength = 4. + 8. * entry
                solve_weights[:2] *= strength * np.minimum(weights[:2] / .5, 1.)**2
            tracks = [RobotPointTrack(point.link,point.local_m,target[None],np.array([weight]))
                      for point,target,weight in zip(contact_points,targets,solve_weights,strict=True)]
            # Keep the four scored tracks and hard anchors untouched.
            tracks.extend(approach_tracks)

            for side, (cloud, _, _) in palm_targets.items():
                pad = palms[side][0]
                # Keep orientation constrained over a two-dimensional patch.
                # Normalise the weight so tessellation density cannot dominate.
                # The angular Jacobian scales with the size of a palm. Give
                # orientation a consistent physical lever arm even on a
                # narrow gripper. Scaling both clouds preserves the exact
                # rigid solution and adds no freedom to move the anchor.
                centred = pad-pad.mean(axis=0)
                radius = np.sqrt(np.mean(np.sum(centred**2, axis=1)))
                lever = max(1., .065/max(radius,.005))
                local_pad = pad.mean(axis=0) + lever*centred
                goal_pad = targets[side] + lever*(cloud-targets[side])
                weight = np.array([256. * solve_weights[side] / len(pad)])
                tracks.extend(RobotPointTrack(contact_points[side].link, tuple(point), goal[None], weight, rigid_patch=True)
                              for point,goal in zip(local_pad,goal_pad,strict=True))

            # A carried object's translation applies to its full grip
            # patch. Moving only each wrist centre leaves orientation tracks
            # following a different object position.
            if (getattr(self,"loaded_grip_patch_transport",False)
                    and carried_prop is not None and palm_targets):
                patches=tuple(i for i,track in enumerate(tracks) if track.rigid_patch)
                carried_prop=replace(carried_prop,tracks=tuple(carried_prop.tracks)+patches)

            joint_prior = .015
            if self.carry_contact:
                joint_prior = self.carry_joint_prior.copy()
                if self.support:
                    joint_prior[self.proximal_leg_axes[1-self.support_side]] += .085*swing_follow
            prior_root_delta = self.previous_root_delta
            if self.carry_contact and root_slack > 0.:
                final_room = _release_budget(root[:3,3], self.previous_displayed_root,
                    final_room, self.profile.contact_root_slack_m, .9*self.frame_interval)
            if prior_root_delta is not None and body_weight > 0.:
                prior_root_delta = np.clip(prior_root_delta,-final_room,final_room)
            if self.support and palm_targets:
                # A low contact can be out of reach even with a fully extended
                # arm. Anticipate the material target during the approach, then
                # solve knees, sole patches, palms and clearance in one pose.

                goals = targets[:2].copy()
                for side, goal in grounding_hand_targets.items():
                    goals[side] = goal
                drop = min(root_slack, _reach_lowering(nominal[self.shoulders,:3,3],
                    goals, self.arm_reach, weights[:2]))
                if drop > 0.:
                    predicted_root = root[None,:3,3].copy()
                    predicted_root[0,2] -= drop
                    root_motion_weight = 2.*_smoothstep(drop/.06)
                joint_prior = np.full(len(self.rig.joints),.055)
                seed = seed.copy()
                for chain in self.landing_chains:
                    if chain is None:
                        continue
                    desired = _knee_flexion(nominal[list(chain),:3,3],drop)
                    if desired is None:
                        continue
                    for driver,*_ in self.rig.operations[chain[1]]:
                        if driver in self.hinge_flexion:
                            neutral,scale = self.hinge_flexion[driver]
                            seed[driver] = neutral + desired/scale
                            joint_prior[driver] = .3
            smoothing=getattr(self,"loaded_root_prediction",None)
            if smoothing is not None:
                predicted_root,root_motion_weight,root_xy_weight=smoothing(
                    predicted_root,root_motion_weight,root_xy_weight)
            solved = fit_contact_points(self.rig, seed[None], root[None],
                tracks + constraints, adjust_joints,
                joint_prior=joint_prior,
                temporal_prior=.05 if self.carry_contact else .008,
                previous_delta=previous_delta,
                # Point residuals scale with sqrt(weight). Match that gain
                # on box clearance to retain its priority against the grip.
                clearance_priority=np.sqrt(1. + 3. * float(np.max(pressure))),
                root_slack_m=final_room,
                previous_root_delta=prior_root_delta, sole_clearance=bounds,
                previous_angles=self.previous_angles, joint_step_limit=self.joint_step_limit,
                held_box=held_box,
                carried_prop=carried_prop, root_step_limit_m=.90*self.frame_interval if self.carry_contact else None,
                previous_root_xy_m=self.previous_displayed_root[:2] if bound_xy else None,
                max_root_xy_step_m=1.5*self.frame_interval if bound_xy else None,
                predicted_root_m=predicted_root,root_motion_weight=root_motion_weight, root_xy_weight=root_xy_weight,
                root_turn_step=5.*self.frame_interval if self.support and self.grounded_contact else None,
                previous_attitude=(self._stance_previous_root[:3,:3]
                                   if getattr(self, "_stance_previous_root", None) is not None else None))
            self.carried_offset = solved.carried_offsets_m[0] if carried_prop else np.zeros(3)
            if carried_prop is not None:
                prior = np.clip(carried_prop.previous_offset_m, prop_lower, slack)
                self.carried_residual_step = self.carried_offset - prior
            angles, root = _refine_stance(self, solved.angles[0], solved.roots[0],
                                         self.ground[index], held_box)
            if self.support:
                # For a floating base, preserve the source trajectory as the
                # next stance reference. Limit the fitted attitude separately.
                if self.carry_contact and not np.shares_memory(root, solved.roots):
                    self.previous_root_rotation = Rotation.from_matrix(root[:3,:3])
                self._stance_previous_root = root.copy()
            self.previous_delta = angles-authored_seed
            self.previous_root_delta = root[:3,3]-nominal_root_position
            error = solved.error_m[0, :4].copy()
        else:
            angles = seed
            if self.previous_angles is not None:
                angles = np.clip(angles, self.previous_angles - self.hinge_step_limit,
                                 self.previous_angles + self.hinge_step_limit)
            self.previous_delta = None
            self.previous_root_delta = None
            self.carried_offset.fill(0.)
            self.carried_reference.fill(0.)
            self.carried_residual_step.fill(0.)
            error = np.zeros(4)
        if self.carry_contact:
            self.carried_offset_history.append(self.carried_offset.copy())
        if self.support is not None or self.carry_contact or self.grounded_contact:
            displayed = root[:3,3].copy()
            if self.previous_displayed_root is not None:
                step=displayed-self.previous_displayed_root
                filter_step=getattr(self,"loaded_root_step",None)
                self.displayed_root_step=(filter_step(step,self.displayed_root_step)
                                          if filter_step is not None else step)
            self.previous_displayed_root = displayed
        fk = self.rig.forward(angles[None],root[None])

        depths = None if held_box is None else -held_box.signed_distances(fk,slice(None))[0]
        if depths is not None and palms is not None:
            peak = int(np.argmax(depths))
            link = self.rig.names[held_box.links[peak]]
            self.grounded_penetration_trace.append(dict(frame=index, link=link,
                region=("unclassified","palm","thumb","finger")[self.surface_anatomy[peak]],
                depth_cm=max(0.,float(depths[peak]*100.))))
        for side, (_, axis, sign) in palm_targets.items():
            if weights[side] < .99:
                continue
            pad, _, normal, _ = palms[side]
            wrist = fk[0,self.indices[side]]
            points_on_pad = pad @ wrist[:3,:3].T + wrist[:3,3]
            measurement = measure_box_palm(points_on_pad, wrist[:3,:3] @ normal, palm_box, axis, sign, palm_surface)
            if depths is not None:
                hand_indices = self.hand_samples[side]
                measurement["hand_penetration_cm"] = max(0.,float(depths[hand_indices].max()*100.))
                measurement["area_and_normal_passed"] = measurement["passed"]
                measurement["passed"] &= measurement["hand_penetration_cm"] <= .1
            self.grounded_palm_trace.append(dict(frame=index, side=("left", "right")[side], **measurement))
        self.max_joint_limit_excess_rad = max(self.max_joint_limit_excess_rad,
            float(np.maximum(lower-angles,angles-upper).max()))
        if self.previous_angles is not None:
            step_excess = np.abs(angles - self.previous_angles) - self.hinge_step_limit
            self.max_hinge_step_excess_rad = max(self.max_hinge_step_excess_rad, float(step_excess.max()))
        for driver, (neutral, scale) in self.hinge_flexion.items():
            name = self.rig.joints[driver]
            signed = float((angles[driver] - neutral) * scale)
            self.min_hinge_flexion_rad[name] = min(self.min_hinge_flexion_rad.get(name, signed), signed)
        self.previous_angles = angles
        if held_box is not None:
            held_box = replace(held_box, centre_m=held_box.centre_m+self.carried_offset)
            _,depth=held_box.witnesses(fk[0])
            self.box_depth_trace_cm.append(float(depth*100.))
        if self.support:
            side = self.support_side
            surfaces = self._foot_surfaces(fk[0])
            residual = np.linalg.norm(surfaces[side] - self.support_target, axis=1).max()
            weights[2 + side] = 2.
            error[2 + side] = residual
            steps = [0., 0.] if self.previous_foot_surfaces is None else [
                100. * float(np.linalg.norm(surface - last, axis=1).max())
                for surface, last in zip(surfaces, self.previous_foot_surfaces, strict=True)]
            trace = dict(frame=index, foot=("left", "right")[side],
                anchor_error_cm=100. * float(residual),
                hull_vertex_counts=[len(v) for v in surfaces],
                support_track_count=self.support_track_count,
                material_vertex=self.support_vertex,
                material_anchor_world_cm=(self.support_target[self.support_vertex] / UE_TO_MODEL).tolist(),
                material_point_world_cm=(surfaces[side][self.support_vertex] / UE_TO_MODEL).tolist(),
                material_xy_drift_cm=100. * float(np.linalg.norm(
                    (surfaces[side][self.support_vertex]-self.support_target[self.support_vertex])[:2])),
                carry_body_weight=body_weight,
                settling=bool(self.support_elapsed < self.settle_seconds), sole_step_cm=steps,
                sole_step_limit_cm=130. * self.swing_speed_m_s * self.sample_interval,
                sole_gap_cm=[100. * float(surface[:, 2].min() - self.ground[index]) for surface in surfaces])
            if self.carry_contact:
                _, heel, toe = self.standing_patches[side]
                trace["heel_ground_gap_cm"] = 100.*float(surfaces[side][heel,2].min()-self.ground[index])
                trace["forefoot_ground_gap_cm"] = 100.*float(surfaces[side][toe,2].min()-self.ground[index])
                trace["prop_route_offset_cm"] = (self.carried_offset/UE_TO_MODEL).tolist()
                trace["pelvis_world_cm"] = (root[:3,3]/UE_TO_MODEL).tolist()
                step = self.support.carry_swing
                swing = self.planned_support.swing_center_cm
                trace["swing_target_cm"] = None if swing is None else [swing[0], -swing[1]]
                trace["swing_redirected"] = None if step is None else step.redirected
                trace["swing_settling"] = self.planned_support.prepare_landing
            if all(chain is not None for chain in self.landing_chains):
                self.previous_landing_pose = 100. * fk[0, np.asarray(self.landing_chains), :3, 3]
            if self.planned_support.landing_adjustment is not None:
                trace["landing_reach"] = self.planned_support.landing_adjustment
            self.support_trace.append(trace)
            self.previous_foot_surfaces = surfaces
        return fk, weights, error
