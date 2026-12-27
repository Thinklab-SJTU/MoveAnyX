"""Repair sustained loaded postures and discontinuities in mechanical replays.

Inputs are synchronized to the source at 30 Hz. Solve only when the source
supports a correction. Keep the object and timestamps fixed. A two-hand
discontinuity additionally needs the actual weighted skins and a closed box.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d

from ...hand_fit import _chains
from ...support_posture import (
    SIDES,
    UP,
    banded_anchor,
    coupled,
    exp,
    fit_support,
    log,
    mat,
    mv,
    norm,
    smooth,
    tr,
    unit,
)
from .box_posture import _Chain


def _windows(rel, chest, src_chest, held):
    """Bridge only bounded short gaps in one continuous grasp."""
    jump = norm(np.diff(chest, axis=0))
    original = norm(np.diff(src_chest, axis=0))
    bad = np.zeros(len(held), dtype=bool)
    if not np.any((jump > 0.10) & (jump > 3 * original)):
        return bad
    slip = norm(np.diff(rel, axis=0)).max(axis=1) > 0.032
    slip &= held[:-1] & held[1:]
    span = maximum_filter1d(np.r_[False, slip] | np.r_[slip, False], size=9)
    runs = np.flatnonzero(np.diff(np.r_[False, span, False])).reshape(-1, 2)
    for i, j in runs:
        if (
            i
            and j < len(held)
            and j - i <= 24
            and held[i - 1 : j + 1].all()
            and np.any(jump[i - 1 : j] > np.maximum(0.06, original[i - 1 : j] * 1.5))
        ):
            bad[i:j] = True
    return bad


def _bridge(values, bad):
    out = values.copy()
    if bad.any():
        t = np.arange(len(bad))
        x = out.reshape(len(t), -1)
        for col in x.T:
            col[bad] = np.interp(t[bad], t[~bad], col[~bad])
        return x.reshape(values.shape)
    return out


def _bridge_rotation(rot, bad):
    # Shortest relative rotation per gap, independent of the clip's first frame.
    out = rot.copy()
    runs = np.flatnonzero(np.diff(np.r_[False, bad, False])).reshape(-1, 2)
    for i, j in runs:
        a = np.arange(1, j - i + 1) / (j - i + 1)
        v = log(rot[j] @ tr(rot[i - 1]))
        out[i:j] = exp(a[:, None, None] * v) @ rot[i - 1]
    return out


def _box(vertices, faces):
    if vertices.shape != (8, 3) or faces.shape != (12, 3):
        return False
    lo, hi = vertices.min(0), vertices.max(0)
    edges = np.sort(np.concatenate([faces[:, pair] for pair in ((0, 1), (1, 2), (2, 0))]), axis=1)
    return (
        np.all(hi > lo)
        and np.max(np.minimum(abs(vertices - lo), abs(vertices - hi))) < 1e-5
        and len(np.unique(vertices > (lo + hi) / 2, axis=0)) == 8
        and np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    )


def _digits(packet, model, bad):
    out = _chains.clone(packet)
    q = packet["finger_angles"].astype(float)
    alpha = smooth(bad.astype(float), 1.4)
    for _, groups in _chains.specs(packet, model):
        for chain in groups.values():
            angles = _bridge(q[:, chain.idx], bad)
            chain.write(out, (angles - chain.q) * alpha[:, None])
    return out


def _clearance(packet, vertices, scale, skins, positions, rotations, wrists):
    """Project the entire hand skin, including thumb, before fitting the arms."""
    world = packet["world"]
    obj = packet["objects"][:, :3] * 0.01
    axes = mat(packet["objects"][:, 3:7])
    v = vertices * scale * [1, -1, 1]
    lo, hi = v.min(0), v.max(0)
    for j, (skin, k) in enumerate(zip(skins, wrists)):
        depth = np.zeros((len(world), 6))
        for i, frame in enumerate(world):
            pts = skin.points(frame) * [1, -1, 1]
            wrist = (pts - frame[k, :3] * 0.01) @ mat(frame[k, 3:7])
            local = (wrist @ rotations[i, j].T + positions[i, j] - obj[i]) @ axes[i]
            gap = np.concatenate((lo - local, local - hi), axis=1)
            np.maximum.at(depth[i], gap.argmax(1), -gap.max(1))
        shift = np.maximum(depth - 0.0008, 0.0)
        envelope = smooth(maximum_filter1d(shift, size=3, axis=0), 1.1)
        shift = np.maximum(shift, envelope)
        positions[:, j] += mv(axes, shift[:, 3:] - shift[:, :3])


def _chain(packet, model):
    indices = model["index"]
    joints = list(zip(indices, model["axis"], model["limit"], model.get("driver", indices)))
    return _Chain(packet, joints, dict(zip(model["frame_keys"], model["frames"])), {})


def _upright_error(shift, diff, forward, held):
    # Only suppress backward compensation when the source torso is upright.
    error = np.sum((unit(shift) - unit(diff)) * forward, axis=1)
    vertical = np.clip((unit(shift)[:, 2] - 0.86) / 0.12, 0, 1)
    strength = smooth(np.clip((error - 0.15) / 0.18, 0, 1) * vertical * held, 5.0)
    return error, strength


def _solve(
    chain,
    ids,
    shoulders,
    elbows,
    wrists,
    torso,
    lateral,
    target,
    positions,
    rotations,
    fold,
    elbow_weights,
):
    """Damped, temporally coupled IK with soft posture and hardening wrist goals."""
    c = chain
    goal, shgoal, egoal, chest, base, angles = target
    cols = np.r_[np.arange(6), 6 + ids]
    n = len(cols)
    T = c.t
    eye = np.eye(n)
    h = np.r_[[0.2] * 3, [0.05] * 3, [0.12] * 3, [0.024 if fold else 0.06] * (n - 9)]
    shoulder_width = np.median(norm(c.orig[:, shoulders[0]] - c.orig[:, shoulders[1]]))
    velocity = np.full(T - 1, 0.25)
    for it in range(93):
        c.fk()
        J, e = [], []

        def location(i, t, w):
            e.append((t - c.P[:, i]) * w)
            J.append(c.jac(i, c.P[:, i])[:, :, cols] * w)

        def aim(i, t, w):
            e.append(log(t @ tr(c.R[:, i])) * w)
            J.append(tr((c.X * c.mask[i])[:, cols]) * w)

        # First move the arm to the correct branch, then restore grip to
        # submillimetre accuracy. The angular term is a metric lever arm.
        wc = min(2000.0, 2.0 * np.exp(max(0, it - 20) * 0.12))
        for a in (0, 1):
            location(wrists[a], positions[:, a], wc)
            aim(wrists[a], rotations[:, a], wc * (0.05 if it < 8 else 0.16))
            if elbow_weights[a] > 1:
                # Constrain the upper-arm vector. An absolute elbow target
                # can be met by twisting the chest instead of rotating the arm.
                u, v = elbows[a], shoulders[a]
                w = elbow_weights[a]
                offset = egoal[:, a] - shgoal - (2 * a - 1) * lateral * shoulder_width * 0.5
                e.append((offset - (c.P[:, u] - c.P[:, v])) * w)
                jac = c.jac(u, c.P[:, u]) - c.jac(v, c.P[:, v])
                J.append(jac[:, :, cols] * w)
            else:
                location(elbows[a], egoal[:, a], elbow_weights[a])
        location(c.root, goal, 1.0)
        aim(torso, chest @ c.bind(torso).T, 0.31)
        aim(c.root, base @ c.bind(c.root).T, 0.14)
        for a, sign in enumerate((-1, 1)):
            location(shoulders[a], shgoal + sign * lateral * shoulder_width * 0.5, 0.53)

        J = np.concatenate(J, axis=1)
        e = np.concatenate(e, axis=1)
        v = np.concatenate(
            [c.p - goal, log(c.rootR @ tr(base)), c.q[:, ids] - angles[:, ids]], axis=1
        )
        H = tr(J) @ J + eye * (h * h + max(0.004, wc * wc * 0.00005))
        g = mv(tr(J), e) - v * h * h
        lo = np.maximum(
            -0.25, np.column_stack([np.full((T, 6), -0.3), c.lim[ids, 0] - c.q[:, ids]])
        )
        hi = np.minimum(0.25, np.column_stack([np.full((T, 6), 0.3), c.lim[ids, 1] - c.q[:, ids]]))
        x = v.copy()
        x[:, 6:] = c.q[:, ids]
        A = np.broadcast_to(eye[:3] * 3.0, (T, 3, n))
        step = coupled(H, g, x, A, v[:, :3] * 3.0, velocity, lo, hi, 0.25)
        step *= np.minimum(0.75, 0.11 / np.maximum(np.max(abs(step), axis=1), 0.0001))[:, None]
        c.p += step[:, :3]
        c.rootR = exp(step[:, 3:6]) @ c.rootR
        c.q[:, ids] += step[:, 6:]


def _pole(shoulders, elbows, wrists):
    """Signed outward displacement perpendicular to each shoulder-wrist ray."""
    lateral = unit((shoulders[:, 1] - shoulders[:, 0]) * [1, 1, 0])
    outward = lateral[:, None] * np.array([-1.0, 1.0])[None, :, None]
    arm = unit(wrists - shoulders)
    r = elbows - shoulders
    return np.sum((r - (r * arm).sum(-1)[..., None] * arm) * outward, axis=2)


def _plant(legs, packet, source, scale):
    """Advance the support footprint under a sustained forward lean, once per stance."""
    left, right = legs
    side = unit(smooth((right.src[:, 1] - left.src[:, 1])[:, :2], 3.0))
    forward = np.stack([side[:, 1], -side[:, 0]], axis=1)
    hip = left.orig[:, left.root, :2]
    width = ((right.xy - left.xy) * side).sum(1)
    spacing = np.maximum(0.0, 1.5 * (left.radius + right.radius) - width)
    names = [n.lower() for n in packet["names"]]
    ids = [names.index(s + "_shoulder_pitch_link") for s in SIDES]
    shoulder = left.orig[:, ids, :2].mean(1)
    load = hip + 0.44 * (shoulder - hip)
    # Reduce the static correction for a rapidly moving base.
    speed = np.median(norm(np.diff(hip, axis=0))) * 30 / left.reach
    advance = 0.75 * np.clip(0.4 / max(0.001, speed), 0.5, 1.0)
    for leg, other, sign in ((left, right, -1), (right, left, 1)):
        d = ((load - leg.xy - leg.centre) * forward).sum(1) / leg.reach
        impulse = np.clip((d - 0.08) / 0.16, 0.0, 1.0) * leg.plant
        target = smooth(maximum_filter1d(impulse, size=31), 3.0) * leg.plant
        step = min(leg.reach * 0.13, leg.radius * 2.15) * target
        single = smooth(np.clip((d - 0.14) / 0.12, 0, 1) * leg.plant * (1.0 - other.plant), 4.0)
        step += leg.reach * advance * single
        offset = forward * step[:, None] + sign * side * 0.5 * spacing[:, None]
        leg.xy += smooth(banded_anchor(offset, leg.plant), 2.5)
        leg.clear_object(packet, source, scale)


def repair_loaded_reach(
    packet, source, flags, model, *, hand_model=None, skins=(), object_scale=1.0
):
    """Optional post-pass after support/hand fitting. Return the input on no-op.

    The model contains calibrated hinge axes, limits, and ground contact hulls.
    Only the canonical 3-axis waist / paired arm hierarchy is handled here.
    """

    def skip(reason):
        return packet, {"changed": False, "reason": reason}

    n = len(packet["objects"])
    contacts = np.asarray(flags, bool)
    if contacts.shape != (n, 2):
        raise ValueError("Expected frame-aligned left and right contact flags")
    held = contacts.all(axis=1)
    if "qpos" not in packet or held.sum() < 12:
        return skip("no sustained two-hand grasp")
    if (
        len(source["positions"]) != n
        or len(packet["world"]) != n
        or not np.isfinite(object_scale)
        or object_scale <= 0
    ):
        raise ValueError("Expected matched source frames and positive object scale")
    c = _chain(packet, model)

    def pair(key):
        return [c.ix[side + "_" + key + "_link"] for side in SIDES]

    try:
        sh, el, wr, hip = map(pair, ("shoulder_pitch", "elbow", "wrist_yaw", "hip_pitch"))
    except KeyError:
        return skip("unsupported hinge topology")
    torso = c.par[sh[0]]
    if torso != c.par[sh[1]]:
        return skip("no common shoulder frame")
    waist = np.flatnonzero(c.mask[torso, 6:, 0])
    waist = waist[np.argsort(c.bones[waist])]
    arms = [np.flatnonzero(c.mask[w, 6:, 0] > c.mask[torso, 6:, 0]) for w in wr]
    if len(waist) != 3 or any(len(i) != 7 for i in arms):
        return skip("unsupported driver chain")
    ids = np.concatenate([waist, *arms])
    names = list(source["joint_names"])
    pos = source["positions"] * [1.0, -1.0, 1.0]

    def src(key):
        return pos[:, [names.index(side + key) for side in ("Left", "Right")]]

    shoulder = src("Arm")
    pelvis = src("UpLeg").mean(1)
    shift = shoulder.mean(1) - pelvis
    lat = unit(smooth((shoulder[:, 1] - shoulder[:, 0]) * [1, 1, 0], 2.0))
    fw = np.cross(lat, UP)
    thigh = c.orig[:, hip].mean(1)
    diff = c.orig[:, sh].mean(1) - thigh
    length = np.median(norm(diff))
    angle = np.arcsin(unit(shift)[:, 2])
    bias = angle - np.arcsin(unit(diff)[:, 2])
    fold = held.all() and np.median(abs(angle)) < 0.4 and np.median(bias) > 0.30
    error, strength = _upright_error(shift, diff, fw, held)
    poles = _pole(c.orig[:, sh], c.orig[:, el], c.orig[:, wr])
    ref = _pole(shoulder, src("ForeArm"), src("Hand"))
    inward = (np.median(poles[held], axis=0) < -0.10 * length) & (
        np.median(ref[held], axis=0) > 0.02
    )
    obj = packet["objects"][:, :3] * 0.01
    rot = mat(packet["objects"][:, 3:7])
    P, R = c.orig[:, wr].copy(), c.rot[:, wr].copy()
    rel = mv(tr(rot[:, None]), P - obj[:, None])
    bad = _windows(rel, c.orig[:, torso], shoulder.mean(1), held)
    if not (bad.any() or fold or inward.any() or strength.max() > 0.7):
        return skip("no source-relative discontinuity or sustained posture error")
    weights = [0.72, 0.72]
    if bad.any():
        if (
            not _box(source["object_vertices"], source["object_faces"])
            or len(skins) != 2
            or hand_model is None
            or "finger_angles" not in packet
        ):
            return skip("missing closed box or calibrated hand geometry")
        relrot = tr(rot[:, None]) @ R
        P[bad] = (obj[:, None] + mv(rot[:, None], _bridge(rel, bad)))[bad]
        R[bad] = (rot[:, None] @ _bridge_rotation(relrot, bad))[bad]
        packet_digits = _digits(packet, hand_model, bad)
        c = _chain(packet_digits, model)
        _clearance(packet_digits, source["object_vertices"], object_scale, skins, P, R, wr)
    else:
        packet_digits = packet

    center = P.mean(1)
    if fold:
        # Severe over-flexion. Use the captured spine direction and the
        # measured target torso length to seed the other IK branch.
        upright = np.stack([fw, lat, np.broadcast_to(UP, fw.shape)], axis=2)
        ctrl = shoulder - src("Hand").mean(1)[:, None]
        shgoal = center + smooth(ctrl.mean(1), 2.0) * 0.91
        goal = shgoal - length * unit(smooth(shift, 2.0))
        egoal = center[:, None] + (src("ForeArm") - src("Hand").mean(1)[:, None]) * 0.92
        pitch = np.column_stack([angle * 0, np.pi / 2 - angle, angle * 0])
        chest = upright @ exp(pitch)
        base = upright @ exp(pitch - [0.0, 0.52, 0.0])
        c.q[:, ids] = 0.0
        c.q[:, waist[-1]] = np.clip(0.51, *c.lim[waist[-1]])
        angles = c.q.copy()
        c.rootR, c.p = base.copy(), goal.copy()
    elif bad.any():
        # Reconstruct in object coordinates so a translating object never
        # freezes during the gap. Smooth only the soft body objectives.
        def filt(A):
            return exp(smooth(_bridge(log(A @ tr(A[:1])), bad), 3.0)) @ A[:1]

        goal = smooth(_bridge(thigh - obj, bad) + obj, 3.0)
        shgoal = smooth(_bridge(c.orig[:, sh].mean(1) - obj, bad) + obj, 3.0)
        egoal = smooth(_bridge(c.orig[:, el] - obj[:, None], bad) + obj[:, None], 3.0)
        chest = filt(c.rot[:, torso] @ c.bind(torso))
        base = filt(c.rootR)
        angles = smooth(_bridge(c.q, bad), 2.0)
        c.q[:, ids] = angles[:, ids]
        c.rootR = base.copy()
        c.p = smooth(_bridge(c.p, bad), 2.0)
    else:
        # Recover the source lean without towing the hands or changing the box.
        a = strength[:, None]
        turn = lat * (np.clip(error, 0.0, 0.80) * strength)[:, None]
        base = exp(turn * 0.44) @ c.rootR
        chest = exp(turn * 1.3) @ c.rot[:, torso] @ c.bind(torso)
        neutral = c.p.copy()
        neutral[:, 2] = np.quantile(c.p[:, 2], 0.72)
        clearance = 0.8 * length - np.sum((center - c.p) * fw, axis=1)
        neutral -= fw * np.maximum(clearance, 0.0)[:, None]
        goal = c.p + smooth(a * (neutral - c.p), 3.0)
        shgoal = c.orig[:, sh].mean(1)
        shgoal += a * (neutral + unit(shift) * length - shgoal)
        egoal = c.orig[:, el].copy()
        egoal += a[:, None] * (goal[:, None] + (src("ForeArm") - pelvis[:, None]) * 0.9 - egoal)
        angles = c.q.copy()
        angles[:, waist] *= 1.0 - a
        c.rootR, c.p = base.copy(), goal.copy()
        c.q[:, waist] = angles[:, waist]
        for j in np.flatnonzero(inward):
            # Avoid staying in a local minimum with the elbow across the chest.
            angles[:, arms[j]] = 0.0
            c.q[:, arms[j]] = 0.0
            egoal[:, j] = shgoal + (src("ForeArm")[:, j] - shoulder.mean(1))
            weights[j] = 1.8

    targets = goal, shgoal, egoal, chest, base, angles
    _solve(c, ids, sh, el, wr, torso, lat, targets, P, R, fold, weights)
    out = c.export(packet_digits)
    residual = norm(c.P[:, wr] - P).max()
    turn = norm(log(R @ tr(c.R[:, wr]))).max()
    if residual > 2e-5 or turn > 2e-4 or not np.isfinite(out["world"]).all():
        return skip(f"unreachable grip ({residual * 1000:.4f} mm, {turn:.5f} rad)")
    if not bad.any():
        # Remove numerical FK noise only after convergence. Preserve the
        # original wrist and all descendants, including their skin transforms.
        locked = set(wr)
        for i, parent in enumerate(c.par):
            if parent in locked:
                locked.add(i)
        out["world"][:, list(locked)] = packet["world"][:, list(locked)]
    stance = _plant if fold or bad.any() else None
    out, report = fit_support(out, source, model, object_scale, stance=stance)
    if report["after"]["both_above_3cm"]:
        return skip("support loss")
    # A better target elbow must not cause a branch switch elsewhere.
    old_step = np.abs(np.diff(packet["qpos"][:, 7:], axis=0)).max()
    new_step = np.abs(np.diff(out["qpos"][:, 7:], axis=0)).max()
    if new_step > max(np.deg2rad(15.0), old_step):
        return skip("introduced a hinge discontinuity")
    p = out["world"][..., :3] * 0.01
    if bad.any():
        peak = norm(np.diff(p[:, torso], axis=0)).max()
        if peak >= norm(np.diff(c.orig[:, torso], axis=0)).max():
            return skip("thorax jump unresolved")
    if not (bad.any() or fold) and inward.any():
        fixed = _pole(p[:, sh], p[:, el], p[:, wr])
        if np.any(np.median(fixed[held], axis=0)[inward] <= 0):
            return skip("elbow remains medial")
    if not np.array_equal(out["objects"], packet["objects"]):
        raise ValueError("Object trajectory changed")
    return out, dict(
        changed=True,
        windows=np.flatnonzero(bad).tolist(),
        fold=bool(fold),
        elbows=inward.tolist(),
        wrist_mm=float(residual * 1000),
        support=report,
    )
