"""Reconstruct step placement when moving payloads obstruct the lower body.

Input is one kinematic packet, the source geometry and joint samples, a contact
mask and a calibrated rig. Distances are in metres and angles in radians.
A complete proposal is discarded on any failed geometric or temporal test.
"""

import numpy as np

from . import gait
from . import stance_path as stance
from .articulation import constrained_step, differences
from .box_posture import _bounded
from .gait import exp, flex, intervals, log, mat, mv, norm, smooth, tr, unit

FLAT = stance.FLAT


def overlap(z, source, scale, loaded):
    """Screen lower-link segments in the frame of the moving payload.

    Only a sustained penetration of the payload envelope is worth testing
    against triangles. Its empty interior is never treated as proof.
    """
    ids = {str(b).lower(): i for i, b in enumerate(z["names"])}
    joints = np.asarray(
        [
            [ids[side + "_" + link + "_link"] for side in ("left", "right")]
            for link in ("hip_pitch", "knee", "ankle_pitch")
        ]
    )
    world = z["world"][:, joints, :3] * 0.01
    local = (world - z["objects"][:, None, None, :3] * 0.01) @ (mat(z["objects"][:, 3:7]) * gait.F)[
        :, None
    ]
    samples = np.concatenate((local, 0.5 * (local[:, 1:] + local[:, :-1])), axis=1)
    shape = source["object_vertices"] * scale
    low, high = shape.min(0), shape.max(0)
    return (np.minimum(samples - low, high - samples).min(3).max((1, 2)) > 0.0) & loaded


def prepare(g):
    """Set up smooth bilateral foot targets and unilateral clearance planes."""
    c = g.c
    g.root0 = c.rootR.copy()
    g.pos0 = c.p.copy()
    g.bend = flex(g.H, g.K, g.A)
    g.kcol = np.array([c.bybone[i] for i in g.knee])
    g.solecenter = {i: ((p.min(0) + p.max(0)) * 0.005) * FLAT for i, p, _ in g.shoe}
    side = unit(smooth((g.pelvis - g.middle) * FLAT, 2.6))
    # Allow room for a shin and its shell. Keep the redistribution constant
    # during each source stance, blending it across the swing intervals.
    g.mid = g.pelvis + 0.15 * side
    for j, i in enumerate(g.feet):
        offset = smooth(side * 0.15 + (j * 2.0 - 1.0) * g.hip_axis * FLAT * 0.04, 4.0)
        for a, b in intervals(g.planted[j]):
            offset[a:b] = np.median(offset[a:b], axis=0)
        g.FP[i] += smooth(offset, 3.5)

    # Preserve the approach until a short transition before first contact.
    # The sole keeps its original lowest point while it levels out.
    g.fixed = np.arange(c.t) < np.argmax(g.flags.any(1)) - round(0.24 / g.dt)
    n = np.maximum(0, np.arange(c.t) - g.fixed.sum() + 1)
    g.ease = gait.quintic(n * g.dt / 0.46)
    for j, (i, pts, _) in enumerate(g.shoe):
        g.FR[i] = exp(g.ease[:, None] * log(g.FR[i] @ tr(c.rot[:, i]))) @ c.rot[:, i]
        g.FP[i][:, 2] = g.floor[j] - (g.FR[i][:, 2] @ pts.T).min(1) * 0.01

    # Each exterior plane follows a weighted combination of pelvis and
    # leg approach directions. A central plane alone blocks lateral steps.
    vertices = g.d.src["object_vertices"] * g.d.scale

    def plane(n):
        h = (vertices @ mv(tr(g.geo.object_rotation), n).T).max(0)
        return n, h + (g.o * n).sum(1)

    planes = []
    for j in range(2):
        vec = (g.K[:, j] + g.A[:, j]) * 0.5 - g.middle
        planes.append(plane(unit(side + 0.25 * unit(smooth(vec * FLAT)))))
    middle = plane(side)
    g.fields = []
    c.lock = [g.hip[1]]
    right = set(gait.descendants(c))
    for i in g.lower | {c.root}:
        if i not in g.geo.mesh:
            continue
        local = g.geo.samples_on(i) @ g.geo.axis[i].T
        n, h = middle if i == c.root else planes[int(i in right)]
        g.fields.append((i, local, n, h))
    # Leave some inward hip travel in reserve at the pelvis. For a clear
    # two-axis waist bearing keep the relative roll and pitch unchanged.
    g.q_low = np.minimum(c.lim[:, 0], c.q0)
    g.q_high = np.maximum(c.lim[:, 1], c.q0)
    for j, driver in enumerate(c.drivers):
        if "_hip_roll" in str(driver):
            if str(driver).startswith("left_"):
                g.q_low[:, j] = 0.7 * min(0.0, c.lim[j, 0])
            else:
                g.q_high[:, j] = 0.7 * max(0.0, c.lim[j, 1])
    torso = c.par[g.shoulder[0]]
    waist = np.flatnonzero(c.mask[torso, 6:, 0])
    if len(waist) >= 2 and c.bones[waist[0]] in g.geo.mesh and torso in g.geo.mesh:
        free = ~g.geo.collide(c.bones[waist[0]], torso, g.geo.initial, g.active)
        for j in waist[1:]:
            g.q_low[free, j] = g.q_high[free, j] = c.q0[free, j]
    c.lock = g.wrist
    g.static = set(gait.descendants(c))


def step(g, x):
    c = g.c
    c.p += x[:, :3]
    c.rootR = exp(x[:, 3:6]) @ c.rootR
    c.q += x[:, 6:]
    c.fk()


def endpoints(g):
    """Both six-axis wrists at every frame. Foot heading remains adjustable."""
    c = g.c
    J = []
    e = []
    for i in g.wrist:
        J.extend((c.jac(i, c.P[:, i]), 0.24 * tr(c.X * c.mask[i])))
        e.extend((c.orig[:, i] - c.P[:, i], 0.24 * log(c.rot[:, i] @ tr(c.R[:, i]))))
    for i in g.feet:
        J.extend((c.jac(i, c.P[:, i])[:, 2:], 0.2 * tr(c.X * c.mask[i])[:, :2]))
        e.extend(((g.FP[i] - c.P[:, i])[:, 2:], 0.2 * log(g.FR[i] @ tr(c.R[:, i]))[:, :2]))
    return np.concatenate(J, 1), np.column_stack(e)


def limits(g):
    c = g.c
    lo = np.column_stack([np.full((c.t, 6), -1.0), g.q_low - c.q])
    hi = np.column_stack([np.full((c.t, 6), 1.0), g.q_high - c.q])
    lo[g.fixed] = hi[g.fixed] = 0.0
    return lo, hi


def balance(g, add, gain):
    """Linearize distance to the segment joining the two standing soles."""
    c = g.c
    center, K = gait.center(g)
    soles = [c.P[:, i] + mv(c.R[:, i], g.solecenter[i]) for i in g.feet]
    a, b = soles
    v = (b - a) * FLAT
    alpha = ((v * (center - a)).sum(1) / np.maximum((v * v).sum(1), 1.0e-9)).clip(0.0, 1.0)
    alpha[g.floor[0] > 0.018] = 1.0
    alpha[g.floor[1] > 0.018] = 0.0
    J = sum(c.jac(i, p) * w[:, None, None] for i, p, w in zip(g.feet, soles, [1.0 - alpha, alpha]))
    error = (center - a - v * alpha[:, None]) * FLAT
    n = unit(error)
    over = norm(error) - 0.035
    add(n[:, None] @ (K - J), -over[:, None], gain * (over > 0))


def avoid(g, add, gain):
    c = g.c
    for i, local, n, h in g.fields:
        at = local[(mv(tr(c.R[:, i]), n) @ local.T).argmin(1)]
        pos = c.P[:, i] + mv(c.R[:, i], at)
        lack = h + 0.012 - (n * pos).sum(1)
        add(n[:, None] @ c.jac(i, pos), lack[:, None], gain * (lack > 0.0))
    # Keep the legs separated during a turn and allow the feet to pass.
    for i, j, gap in [
        (g.knee[0], g.knee[1], 0.185),
        (g.feet[0], g.feet[1], 0.225),
        (g.hip[0], g.knee[1], 0.20),
        (g.hip[1], g.knee[0], 0.20),
    ]:
        v = c.P[:, i] - c.P[:, j]
        deficit = gap - norm(v)
        J = c.jac(i, c.P[:, i]) - c.jac(j, c.P[:, j])
        add(unit(v)[:, None] @ J, deficit[:, None], gain * (deficit > 0.0))
    stance.separate_feet(g, lambda A, e, w: add(A, e, np.sqrt(w)), gain**2)


def speed_limit(g, H, rhs):
    """Impose a quadratic cost beyond the joint-speed reserve."""
    c = g.c
    velocity = np.diff(c.q, axis=0)
    extra = np.maximum(0.0, abs(velocity) - 5.4 * g.dt) * np.sign(velocity)
    weight = (abs(extra) > 1.0e-6) * 400.0
    K = np.eye(c.n) * weight[:, :, None]
    H[0][1:, 6:, 6:] += K
    H[0][:-1, 6:, 6:] += K
    H[1][:, 6:, 6:] -= K
    rhs[1:, 6:] -= extra * weight
    rhs[:-1, 6:] += extra * weight


def foot_path(g, H, rhs, add):
    c = g.c
    for j, i in enumerate(g.feet):
        J = c.jac(i, c.P[:, i])[:, :2]
        add(tr(c.X * c.mask[i])[:, 2:], log(g.FR[i] @ tr(c.R[:, i]))[:, 2:], 1.0)
        add(J, (g.FP[i] - c.P[:, i])[:, :2], 4.0)
        # Penalize speed through swing and more strongly during support.
        # A second unilateral term penalizes excessive planted-foot drift.
        planted = g.planted[j][1:] & g.planted[j][:-1]
        weight = g.stance_weight * planted + 25.0
        velocity = np.diff(c.P[:, i, :2], axis=0)
        speed = norm(velocity)
        extra = ((speed > 0.016) & planted) * 180.0**2
        total = weight**2 + extra
        velocity = velocity * (1.0 - extra * 0.016 / (total * speed.clip(1.0e-9)))[:, None]
        weight = np.sqrt(total)
        left, right = J[:-1] * weight[:, None, None], J[1:] * weight[:, None, None]
        H[0][1:] += tr(right) @ right
        H[0][:-1] += tr(left) @ left
        H[1] -= tr(right) @ left
        rhs[1:] -= mv(tr(right), velocity * weight[:, None])
        rhs[:-1] += mv(tr(left), velocity * weight[:, None])


def fit(g, stabilize=False):
    c = g.c
    eye = np.eye(c.d)
    reg = np.r_[[0.45] * 3, [0.23] * 3, [0.095] * c.n]
    factors = np.r_[[4.0] * 3, [1.2] * 3, [1.0] * c.n]
    if stabilize:
        # After clearing the payload, reduce foot motion while retaining the
        # feasible joint configuration as the reference for the second pass.
        reference = np.column_stack([c.p, log(c.rootR @ tr(g.root0)), c.q])
        reg = np.r_[[10.0] * 3, [4.0] * 3, [1.5] * c.n]
        ramp = gait.quintic(np.arange(1, 46) / 31.0)
        support = 125.0 + 625.0 * ramp
        damp, cap, acceleration = 0.35, 0.04, 1100.0
    else:
        reference = np.column_stack([g.pos0, np.zeros_like(g.pos0), c.q0])
        support = np.full(85, 125.0)
        damp, cap, acceleration = 0.72, 0.14, 832.5
    weights = [w[:, None] * factors**2 for w in differences(c.t, [0.0, 3.7, acceleration])]
    blocks = [eye * w[:, :, None] for w in weights]
    for it, g.stance_weight in enumerate(support):
        pose = np.column_stack([c.p, log(c.rootR @ tr(g.root0)), c.q])
        H = [blocks[0].copy(), blocks[1].copy(), blocks[2]]
        H[0] += eye * (reg**2 + 0.008)
        rhs = -(pose - reference) * reg**2
        for lag, v in enumerate(weights):
            rhs[lag:] -= v * pose[: len(v)]
            if lag:
                rhs[: len(v)] -= v * pose[lag:]

        def add(J, e, gain):
            if not np.isscalar(gain):
                J = J * gain[:, None, None]
                e = e * gain[:, None]
                gain = 1.0
            H[0] += (tr(J) @ J) * gain**2
            rhs[:] += mv(tr(J), e) * gain**2

        def axis(ids, target, weight):
            i, j = ids
            v = c.P[:, j] - c.P[:, i]
            J = c.jac(j, c.P[:, j]) - c.jac(i, c.P[:, i])
            add(J, norm(v)[:, None] * target - v, weight)

        w = 800.0 if stabilize else min(800.0, 12.0 * 1.10**it)
        add(*endpoints(g), w)
        foot_path(g, H, rhs, add)
        axis(g.hip, g.hip_axis, 15.0)
        axis(g.shoulder, g.chest_axis, 22.5)
        for j in range(2):
            axis([g.hip[j], g.knee[j]], unit(g.K[:, j] - g.H[:, j]), 1.4)
            axis([g.shoulder[j], g.elbow[j]], unit(g.E[:, j] - g.S[:, j]), 1.8)
            axis([g.elbow[j], g.wrist[j]], unit(g.W[:, j] - g.E[:, j]), 1.2)
        line = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
        J = 0.5 * sum(c.jac(a, c.P[:, a]) - c.jac(b, c.P[:, b]) for a, b in zip(g.shoulder, g.hip))
        add(J, norm(line)[:, None] * g.U - line, 10.0)
        add(c.jac(c.root, c.p)[:, :2], (g.mid - c.p)[:, :2], 3.0)
        speed_limit(g, H, rhs)
        add(np.broadcast_to(eye[6 + g.kcol], (c.t, 2, c.d)), g.bend - c.q[:, g.kcol], 0.3)
        avoid(g, add, min(w * 0.45, 90.0) * g.ease**2)
        balance(g, add, min(150.0, w * 0.8) * g.ease**2)
        x = constrained_step(H, rhs, *limits(g))
        step(g, x * np.minimum(damp, cap / abs(x).max(1, keepdims=True).clip(0.0001)))

    # Restore the exact wrist poses and the prescribed floor height within
    # the same joint bounds. This projection is checked again after export.
    for _ in range(30):
        J, e = endpoints(g)
        e[g.fixed] = 0.0
        if abs(e).max() < 1.0e-9:
            break
        x = _bounded(tr(J) @ J + eye * 1.0e-6, mv(tr(J), e), *limits(g))
        step(g, x * np.minimum(1.0, 0.05 / abs(x).max(1, keepdims=True).clip(0.0001)))
    return c.export(g.d.z)


def motion(packet):
    W = packet["world"]
    R = mat(W[:, :, 3:7])
    spin = np.degrees(log(R[1:] @ tr(R[:-1])))
    return dict(
        link_step_cm=float(norm(np.diff(W[:, :, :3], axis=0)).max()),
        link_angle_deg=float(norm(spin).max()),
        link_acc_deg=float(norm(np.diff(spin, axis=0)).max()),
        joint_acc_deg=float(np.degrees(abs(np.diff(packet["qpos"][:, 7:], n=2, axis=0))).max()),
    )


def drift(g, packet, loaded):
    """Peak net displacement and total horizontal path, in cm per foot."""
    result = []
    for j, i in enumerate(g.feet):
        xy = packet["world"][:, i, :2]
        peak = total = 0.0
        stance_mask = g.planted[j]
        if loaded:
            stance_mask = stance_mask & g.flags.any(1)
        for a, b in intervals(stance_mask):
            peak = max(peak, float(norm(xy[b - 1] - xy[a])))
            total += float(norm(np.diff(xy[a:b], axis=0)).sum())
        result.append([peak, total])
    return result


def validate(g, candidate, alignment):
    """Test the FK solution before copying roundoff-level locked transforms."""
    c, z = g.c, g.d.z
    if not np.isfinite(candidate["qpos"]).all() or not np.isfinite(candidate["world"]).all():
        return {}, ["nonfinite"]
    fixed = sorted(g.static)
    shift = float(norm(c.P[:, fixed] - c.orig[:, fixed]).max())
    angle = float(norm(log(c.R[:, fixed] @ tr(c.rot[:, fixed]))).max())
    if not (shift < 1.0e-7 and angle < 1.0e-6):
        return dict(locked_m=shift, locked_rad=angle), ["wrist or hand"]
    for field in ("world", "qpos"):
        candidate[field][g.fixed] = z[field][g.fixed]
    candidate["world"][:, fixed] = z["world"][:, fixed]
    # The moving-pair audit in evaluate covers every non-neighbor pair
    # except immutable hand/hand and hand/prop pairs. Reject even new
    # bearing-shell contacts, which evaluate otherwise reports separately.
    stats, reasons = stance.evaluate(g, candidate, alignment)
    if stats["bearing_overlaps"]:
        reasons.append("bearing")
    stats.update(locked_m=shift, locked_rad=angle)
    before, after = motion(z), motion(candidate)
    stats.update(initial_motion=before, motion=after)
    for name, cap in [
        ("link_step_cm", 10.0),
        ("link_angle_deg", 15.0),
        ("link_acc_deg", 4.0),
        ("joint_acc_deg", 3.0),
    ]:
        if after[name] > max(cap, before[name]):
            reasons.append(name)
    # Check the whole stance and its overlap with the estimated load.
    # No increase of the worst net drift or accumulated horizontal path
    # on either side, with a 2 cm tolerance for near-stationary tracks.
    for label, loaded in [("stance", False), ("loaded", True)]:
        old = drift(g, z, loaded)
        new = drift(g, candidate, loaded)
        stats[label + "_drift_cm"] = dict(before=old, after=new)
        if np.any(np.asarray(new) > np.maximum(2.0, old)):
            reasons.append(label + " drift")

    def support(packet):
        return gait.bal.measure(g.d.rig, packet, g.d.m, True)[1]["distance_cm"]

    margin = support(candidate)
    if not np.isfinite(margin).all() or np.any(margin > np.maximum(0.0, support(z)) + 1.0e-5):
        reasons.append("new support loss")
    return stats, reasons


def solve(z, source, flags, scale, rig):
    """Try a new stance only for sustained leg obstruction while carrying."""
    report = dict(status="unchanged")
    loaded = np.any(flags, axis=1)
    if len(loaded) < 6 or not loaded.any():
        return z, report
    dt = float(np.median(np.diff(source["time_seconds"])))
    # Require a sustained obstruction during load, not a single tangency.
    duration = max(0.5, 0.20 * loaded.sum() * dt)
    if overlap(z, source, scale, loaded).sum() * dt < duration:
        return z, report
    g = stance.prepare(z, source, flags, scale, rig)
    blocked = np.logical_or.reduce(list(stance.contact(g).values()))
    report["leg_contact_frames"] = int(blocked.sum())
    if np.count_nonzero(blocked & loaded) * dt < duration:
        return z, report
    stance.source_axes(g)
    if not stance.ground(g):
        return z, dict(report, reason="insufficient sole support")
    alignment = stance.misalignment(g, g.c.orig)
    report["angles_deg"] = alignment.mean(0).tolist()
    prepare(g)
    fit(g)
    candidate = fit(g, stabilize=True)
    stats, reasons = validate(g, candidate, alignment)
    report.update(status="rejected" if reasons else "accepted", result=stats, reasons=reasons)
    return (z if reasons else candidate), report
