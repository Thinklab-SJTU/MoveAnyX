"""Schedule stationary interaction samples using measured arm and load motion."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def endpoint_samples(begin, end, subdivisions, *, include_start):
    """Return [begin,end) or (begin,end] without crossing any source boundary."""
    counts = subdivisions[begin:end]
    starts = np.repeat(np.arange(begin, end), counts)
    intervals = np.arange(len(starts)) - np.repeat(np.cumsum(counts)-counts, counts)
    return starts + (intervals + int(not include_start)) / np.repeat(counts, counts)


def _turn(a, b):
    return np.degrees((a.inv() * b).magnitude())


def _unit(points):
    length = np.linalg.norm(points, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length)) or np.min(length) < 1.e-7:
        raise ValueError("Invalid arm sample")
    return points / length


def _angle(u, v):
    return np.degrees(np.arccos(np.clip(np.sum(u*v, axis=-1), -1., 1.)))


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def _place_rotation(guide, held, time, carry, motion_window, fps):
    """Predict the actor-space load as UE returns ownership to its support.

    Mirrors GetObjectHandOwnershipAlpha, CarriedBodyWeight and FollowCarryingBody
    for an acquired rigid grasp. Times are source samples, even after subdivision.
    The captured rotation is the final pickup pose in the actor frame.
    """
    first, last = carry
    onset, stop = motion_window
    if stop <= first or onset > first:
        return guide
    # UE gives support at least 0.4 s of the source clip for the hand-off.
    start = max(first, min(last, stop - 0.4*fps))
    t = np.clip((time-start)/(stop-start), 0., 1.)
    ownership = _smooth((time-onset)/max(1., fps)) * (1.-t**3*(10.+t*(-15.+6.*t)))
    # These are UE's ownership thresholds, not timing safety margins.
    weight = _smooth((ownership-0.08)/(0.85-0.08))
    return guide * Rotation.from_rotvec((guide.inv()*held).as_rotvec() * weight[:, None])


def _place_density(counts, load, held, local_goals, carry, motion_window, fps):
    """Check the actual sample spacing of the nonlinear release blend."""
    times = np.arange(len(load), dtype=float)
    guide = Slerp(times, load)
    goals = [Slerp(times, q) for q in local_goals]
    counts = counts.copy()
    while True:
        offsets = np.r_[0, counts.cumsum()]
        query = np.r_[endpoint_samples(0, len(counts), counts, include_start=True), times[-1]]
        effective = _place_rotation(guide(query), held, query+carry[1], carry, motion_window, fps)
        peak = np.zeros_like(counts, dtype=float)
        for goal in goals:
            actor = effective * goal(query)
            peak = np.maximum(peak, np.maximum.reduceat(_turn(actor[:-1], actor[1:]), offsets[:-1]))
        refinements = np.ceil(counts * peak * fps / 240. - 1.e-8).astype(int)
        if np.all(refinements <= counts):
            return counts
        # A uniformly sampled shortest arc never needs more than 180 degrees
        # per output frame. An unresolved antipodal ownership flip is a pose
        # discontinuity, not an interval we can dilate indefinitely.
        if np.any(refinements > np.ceil(180.*fps/240.) * 3):
            raise ValueError("Discontinuous prop hand-off in stationary interaction")
        counts = np.maximum(counts, refinements)


def _acquisition_counts(counts, onset, fps):
    """Preserve the half-second reach window of GetTemporalGripAlpha.

    When the beginning of a clip truncates the ramp, divide only the
    available pre-motion intervals. Keep every source boundary, including
    first motion and release, and honour the independent arm rate limits.
    """
    count = int(onset)
    target = int(np.ceil(.5 * fps))
    if not 0 < count < target or count > len(counts):
        return counts
    result = counts.copy()
    # Partition the required duration evenly with at most a one-frame
    # difference. An already slower arc can keep its extra samples.
    boundaries = np.rint(np.linspace(0, target, count + 1)).astype(int)
    result[:count] = np.maximum(result[:count], np.diff(boundaries))
    return result


def interaction_density(samples, object_xyzw, carry, fps, *, reference_track="source",
                        reference_object_xyzw=None, motion_window=None):
    """Budget orientation and bend changes on both sides of the travel interval.

    Palm and wrist rotations are measured on an identity preflight actor.
    UE constrains the wrist in actor space, so route yaw never enters here.
    The packed reference object and the active prop may be different tracks.
    """
    frames = len(object_xyzw)
    first, last = map(int, carry)
    if not 0 < first < last < frames or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid contact clock")
    if reference_track not in ("source", "target"):
        raise ValueError("Invalid grasp reference track")
    reference = object_xyzw if reference_object_xyzw is None else reference_object_xyzw
    if np.shape(reference) != (frames, 4):
        raise ValueError("Reference load must match the active load")
    samples = {s["frame"]:s for s in samples}
    density = np.ones(frames-1, dtype=int)
    for start, stop in ((0,first+1),(last,frames)):
        if stop-start < 2:
            continue
        records = [samples[i] for i in range(start,stop)]
        def field(key):
            return np.asarray([r[key] for r in records], dtype=float)
        def delta(rot):
            return _turn(rot[:-1],rot[1:])

        load = Rotation.from_quat(object_xyzw[start:stop])
        reference_load = Rotation.from_quat(reference[start:stop])
        local_goals = []
        # HOI Nav angular speeds in degrees/s. The swing direction of the
        # arm can change faster than either its hinge or the wrist rotation.
        required = delta(load) / 240.
        for side in ("left", "right"):
            palm = Rotation.from_quat(field(reference_track+"_"+side+"_palm_rotation"))
            # UpdateGraspReference: cancel the reference prop exactly once.
            semantic = reference_load.inv() * palm
            local_goals.append(semantic)
            required = np.maximum(required, delta(palm) / 240.)
            for role in ("source", "target"):
                prefix = role+"_"+side+"_"
                wrist = field(prefix+"wrist")
                shoulder = field(prefix+"ik_shoulder")[:,:3]
                elbow = field(prefix+"elbow")[:,:3]
                arm = _unit(wrist[:,:3]-shoulder)
                bend = _angle(_unit(elbow-shoulder), _unit(wrist[:,:3]-elbow))
                rotation = Rotation.from_quat(wrist[:,3:7])
                target = Rotation.from_quat(field(prefix+"palm_rotation"))
                wrist_in_object = semantic * target.inv() * rotation
                local_goals.append(wrist_in_object)
                grasp = load * wrist_in_object
                required = np.maximum.reduce([required,
                    delta(rotation)/240., delta(grasp)/240.,
                    np.abs(np.diff(bend))/240., _angle(arm[:-1],arm[1:])/360.])
        counts = np.maximum(1,np.ceil(required * fps-1.e-8).astype(int))
        if motion_window is not None:
            # As ownership changes, the displayed load can be fixed in
            # actor space even when the recorded prop is rotating. In the
            # fixed limit the local wrist turn is the entire wrist demand.
            for goal in local_goals:
                counts = np.maximum(counts, np.ceil(delta(goal)*fps/240. - 1.e-8).astype(int))
            if start == 0:
                counts = _acquisition_counts(counts, motion_window[0], fps)
                # DisplayedCarryAnchor is captured from the last displayed
                # sample before the first carry frame, not the motion origin.
                held = Slerp([0., 1.], load[-2:])(1.-1./counts[-1])
            else:
                counts = _place_density(counts, load, held, local_goals,
                                        (first, last), motion_window, fps)
        density[start:stop-1] = counts
    return density

