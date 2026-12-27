"""Recover source-relative stepping space when the legs intersect a moving prop.

All lengths are in metres and all angles in radians, unless marked otherwise.
The solver receives arrays and a rig calibration. It cannot query a task table.
"""

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ... import support_posture as sup
from . import gait, posture
from .box_posture import _bounded
from .gait import NS, F, exp, flex, log, mat, mv, norm, quintic, smooth, tr, unit
from .stride_relief import Shells

FLAT = np.array([1.0, 1.0, 0.0])


def prepare(z, source, flags, scale, rig):
    urdf = rig.urdf
    model = sup.with_urdf_leg_limits(z, rig.body, urdf)
    m = posture.complete(z, model, rig.binding, urdf)
    c = gait.chain(z, m)
    c.fk()

    def pair(name):
        return [c.ix[side + "_" + name + "_link"] for side in sup.SIDES]

    hip, knee, ankle, shoulder, elbow, wrist = map(
        pair, ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "elbow", "wrist_yaw")
    )
    shoe = [sup.foot(z, m, s) for s in sup.SIDES]
    feet = [r[0] for r in shoe]
    d = NS(z=z, m=m, src=source, scale=scale, rig=rig)
    g = NS(
        d=d,
        c=c,
        hip=hip,
        knee=knee,
        ankle=ankle,
        shoulder=shoulder,
        elbow=elbow,
        wrist=wrist,
        feet=feet,
        shoe=shoe,
        flags=flags,
        active=np.ones(c.t, bool),
        movable=np.ones(c.t, bool),
        static=set(),
    )
    geo = Shells(g)
    g.limits = c.lim.copy()
    c.lock = hip
    g.lower = set(gait.descendants(c)) & set(geo.mesh)
    g.geo = geo
    return g


def contact(g, z=None):
    geo = g.geo
    view = geo.initial if z is None else geo.transform(z)
    return {i: geo.collide(i, geo.obj, view, g.active) for i in g.lower}


def source_axes(g):
    s = g.d.src
    ori = mat(g.d.z["objects"][:, 3:7])
    o = g.geo.o
    X = mat(s["object_quat_xyzw"]) * F
    names = list(s["joint_names"])
    center = (s["object_vertices"].min(0) + s["object_vertices"].max(0)) * 0.5 * F

    def at(tag):
        p = s["positions"][:, [names.index(side + tag) for side in ("Left", "Right")]]
        return ((p - s["object_pos"][:, None]) @ X + center * (g.d.scale - 1.0)) @ tr(ori) + o[
            :, None
        ]

    g.H, g.K, g.A, g.S, g.E, g.W = map(at, ("UpLeg", "Leg", "Foot", "Arm", "ForeArm", "Hand"))
    g.toe = at("ToeBase")
    g.ori, g.o = ori, o
    g.dt = float(np.median(np.diff(s["time_seconds"])))
    g.middle = o + mv(ori, center * g.d.scale)
    g.U = unit(smooth(g.S.mean(1) - g.H.mean(1)))
    g.hip_axis = unit(smooth(g.H[:, 1] - g.H[:, 0]))
    g.chest_axis = unit(smooth(g.S[:, 1] - g.S[:, 0]))


def misalignment(g, P):
    def right(p):
        return unit((p[:, 1] - p[:, 0]) * FLAT)

    def angle(a, b):
        return np.degrees(np.arccos((unit(a) * unit(b)).sum(1).clip(-1.0, 1.0)))

    return np.stack(
        [
            angle(right(g.H), right(P[:, g.hip])),
            angle(right(g.S), right(P[:, g.shoulder])),
            angle(g.U, P[:, g.shoulder].mean(1) - P[:, g.hip].mean(1)),
        ],
        axis=1,
    )


def frame(x, y):
    f = unit(x)
    up = unit(np.cross(f, y))
    return np.stack((f, np.cross(up, f), up), axis=-1)


def ground(g):
    c = g.c
    Z = np.tile([0.0, 0.0, 1.0], (c.t, 1))
    g.ground = frame(np.cross(g.hip_axis, Z), g.hip_axis * FLAT)
    g.pelvis = g.H.mean(1)
    g.support = []
    g.FP = {}
    g.FR = {}
    g.floor = []
    g.planted = []
    g.foot_soles = []

    # A shorter kinematic chain cannot reproduce a long stride at the same
    # distance from the hand targets. Shorten the stance around the work area.
    def length(ids):
        return norm(c.orig[:, ids[0]] - c.orig[:, ids[1]]) + norm(
            c.orig[:, ids[1]] - c.orig[:, ids[2]]
        )

    leg = np.median(length([g.hip, g.knee, g.ankle]) / (norm(g.H - g.K) + norm(g.K - g.A)))
    scale = min(1.0, leg)
    # Keep the original lift profile and follow the horizontal source steps.
    # A support interval has one heading and position to avoid skating.
    for side, (i, points, binding) in enumerate(g.shoe):
        fwd = unit(smooth(g.toe[:, side] - g.A[:, side]) * FLAT)
        target = smooth(g.A[:, side] - (1.0 - scale) * (g.A[:, side] - g.middle), 1.0)
        low = (c.orig[:, i, 2] + (c.rot[:, i, 2] @ points.T).min(1) * 0.01).clip(0.0, None)
        # Use the observed source displacement to identify stationary spans.
        speed = norm(np.gradient(smooth(g.A[:, side], 1.0) * FLAT, g.dt, axis=0))
        stance = (low < 0.018) & (speed < 0.14)
        g.planted.append(stance)
        for a, b in gait.intervals(stance):
            sl = slice(a, b)
            offsets = (g.A[sl, side] - g.middle[sl]) * FLAT
            target[sl] = (
                np.median(g.A[sl, side], axis=0) - (1.0 - scale) * offsets[norm(offsets).argmax()]
            )
            fwd[sl] = np.median(fwd[sl], axis=0)
        fwd = unit(smooth(fwd, 1.4))
        yaw = frame(fwd, np.cross(Z, fwd))
        rot = yaw @ binding.T
        target = smooth(target, 1.15)
        target[:, 2] = low - (rot[:, 2] @ points.T).min(1) * 0.01
        g.FR[i] = rot
        g.FP[i] = target
        g.floor.append(low)
        g.foot_soles.append(target[:, None] + points @ tr(rot) * 0.01)
    for t in range(c.t):
        pts = np.vstack([p[t, p[t, :, 2] < 0.02, :2] for p in g.foot_soles])
        if len(pts) < 3:
            return False
        try:
            g.support.append(ConvexHull(pts).equations)
        except QhullError:
            return False
    planes = np.zeros((c.t, max(map(len, g.support)), 3))
    planes[:, :, 2] = -1.0
    for f, M in enumerate(g.support):
        planes[f, : len(M)] = M
    g.support = planes
    ids, weights, local, _ = gait.bal.inertia(g.d.rig, tuple(c.names))
    g.ids = ids
    g.local = np.stack([c.axis[c.names[i]] @ v for i, v in zip(ids, local)]) * 0.01
    g.weights = weights / weights.sum()
    g.bodies = c.mask[ids, :, 0].T * g.weights[None, :]
    g.com_bias = np.zeros(3)
    return True


def baseline(g):
    c = g.c
    # Use a neutral leg and shoulder to measure the actual robot proportions.
    c.rootR = g.ground.copy()
    c.q[:] = np.clip(0.0, c.lim[:, 0], c.lim[:, 1])
    c.p[:] = 0.0
    c.fk()
    height = np.mean(-c.P[:, g.feet, 2], axis=1)
    trunk = norm(c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1))
    root = -(c.P[:, g.hip]).mean(1)[:, 2]
    bend = flex(g.H, g.K, g.A)
    lengths = norm(c.P[:, g.elbow] - c.P[:, g.shoulder]), norm(c.P[:, g.elbow] - c.P[:, g.wrist])
    # Incline the base by the observed forward lean minus the share
    # available to the articulated spine.
    right = g.ground[:, :, 1]
    forward = g.ground[:, :, 0]
    forward_angle = np.arctan2(np.sum(forward * g.U, axis=1), g.U[:, 2].clip(0.05))
    lumbar = np.clip(forward_angle * 0.32, -0.34, 0.42)
    rot = exp((forward_angle - lumbar)[:, None] * right) @ g.ground
    tilt = rot[:, :, 2]
    p = g.pelvis.copy() + root[:, None] * tilt
    p[:, 2] = (
        height * np.cos(bend.mean(1) * 0.5)
        + np.minimum.reduce([y[:, 2] for y in g.FP.values()])
        - root * (1.0 - tilt[:, 2])
        - 0.025
    )
    q = c.q.copy()
    for j, driver in enumerate(c.drivers):
        tag = str(driver)
        side = 0 if tag.startswith("left_") else 1
        if "waist_pitch" in tag:
            q[:, j] = lumbar
        if "_hip_pitch" in tag:
            q[:, j] = -(forward_angle - lumbar) - bend[:, side] * 0.5
        if "_knee_" in tag:
            q[:, j] = np.maximum(0.45, bend[:, side])
        if "_ankle_pitch" in tag:
            q[:, j] = -np.maximum(0.22, bend[:, side] * 0.5)
        if "_elbow_" in tag:
            q[:, j] = 1.15
        if "_shoulder_pitch" in tag:
            q[:, j] = -forward_angle
        if "_shoulder_roll" in tag:
            q[:, j] = 0.26 if side == 0 else -0.26
    q = np.clip(q, c.lim[:, 0], c.lim[:, 1])
    c.p = p.copy()
    c.rootR = rot.copy()
    c.q = q.copy()
    c.fk()
    g.p_ref, g.r_ref, g.q_ref = p, rot, q
    g.trunk = trunk
    g.lengths = lengths
    g.leg_length = norm(c.P[:, g.knee] - c.P[:, g.hip])
    g.ramp = np.stack([smooth(x.astype(float), 0.12 / g.dt) for x in g.flags.T], axis=1)
    g.pressure = np.maximum(g.flags, g.ramp)
    g.preserve = g.flags.astype(float)
    for j, hand in enumerate(g.flags.T):
        for a, b in gait.intervals(~hand):
            if a > 0:
                time = np.arange(1, b - a + 1) * g.dt
                g.preserve[a:b, j] = 1.0 - quintic((time - 0.06) / 0.14)


def increment(c, x):
    c.p += x[:, :3]
    c.rootR = exp(x[:, 3:6]) @ c.rootR
    c.q[:] = np.clip(c.q + x[:, 6:], c.lim[:, 0], c.lim[:, 1])
    c.fk()


def step_bounds(c):
    limit = np.broadcast_to(np.r_[0.045, 0.045, 0.045, [0.16] * (c.d - 3)], (c.t, c.d))
    lo = -limit
    hi = limit.copy()
    lo[:, 6:] = np.maximum(lo[:, 6:], c.lim[:, 0] - c.q)
    hi[:, 6:] = np.minimum(hi[:, 6:], c.lim[:, 1] - c.q)
    return lo, hi


def clearance(g):
    """Keep the opening fingers on the exposed side of the prop on withdrawal."""
    c = g.c
    V = g.d.src["object_vertices"] * g.d.scale
    directions = np.vstack([np.eye(3), -np.eye(3)])
    stay = []
    for side, i in enumerate(g.wrist):
        c.lock = [i]
        ids = set(gait.descendants(c)) & set(g.geo.mesh)
        R, P, _ = g.geo.initial
        samples = np.concatenate(
            [g.geo.samples_on(b) @ tr(R[:, b]) + P[:, b, None] for b in sorted(ids)], axis=1
        )
        local = (samples - c.orig[:, i, None]) @ c.rot[:, i]
        cloud = (samples - g.o[:, None]) @ g.geo.object_rotation
        off = (V @ directions.T).max(0)
        dist = (cloud @ directions.T).min(1) - off
        # Pick the release side at the last loaded frame. Keep it fixed until
        # the hand is clear, even if the wrist crossed an edge in the old fit.
        best = smooth(dist).argmax(1)
        for a, b in gait.intervals(~g.flags[:, side]):
            if a > 0:
                best[a:b] = best[a - 1]
        n = mv(g.geo.object_rotation, directions[best])
        limit = off[best] + (n * g.o).sum(1) + 0.006
        gap = dist[np.arange(c.t), best]
        for a, b in gait.intervals(~g.flags[:, side]):
            if a > 0:
                limit[a:b] += min(0.0, gap[a - 1] - 0.006) * (
                    1.0 - quintic(np.arange(1, b - a + 1) * g.dt / 0.28)
                )
                # A hand already outside the envelope is free to follow the
                # source. A hand wrapped under an edge first follows the exit.
                g.preserve[a:b, side] *= quintic(-gap[a - 1] / 0.12)
        stay.append((local, n, limit))
    c.lock = g.hip
    g.guard = stay


def repel(g, add, j, i, w):
    c = g.c
    local, n, offset = g.guard[j]
    d = mv(tr(c.R[:, i]), n)
    at = local[np.arange(c.t), mv(local, d).argmin(1)]
    x = c.P[:, i] + mv(c.R[:, i], at)
    deficit = (offset - (n * x).sum(1)).clip(0.0)
    add(n[:, None] @ c.jac(i, x), deficit[:, None], (deficit > 0.0) * (~g.flags[:, j]) * w)


def separate_feet(g, add, w):
    # Convex sole separation. Account for the swing foot's height so the
    # solver can pass one foot over the other as well as around it.
    c = g.c
    (i, u, U), (j, v, V) = g.shoe
    A, B = c.R[:, i], c.R[:, j]
    Q = np.concatenate((A @ U, B @ V), axis=2)
    Q = np.concatenate((Q, -Q), axis=2)
    x = c.P[:, i, None] + u @ tr(A) * 0.01
    y = c.P[:, j, None] + v @ tr(B) * 0.01
    gap = (x @ Q).min(1) - (y @ Q).max(1)
    n = Q[np.arange(c.t), :, gap.argmax(1)]
    a = x[np.arange(c.t), mv(x, n).argmin(1)]
    b = y[np.arange(c.t), mv(y, n).argmax(1)]
    over = (0.024 - gap.max(1)).clip(0.0)
    add(n[:, None] @ (c.jac(i, a) - c.jac(j, b)), over[:, None], w * (over > 0.0))


def obstacles(g):
    # Conservative support planes anchored on the approach side. Used when
    # the first full-mesh pass detected contact during the proposed step.
    direction = unit(smooth(g.pelvis - g.middle) * FLAT)
    top = g.d.src["object_vertices"] * g.d.scale
    barrier = (top @ mv(tr(g.geo.object_rotation), direction).T).max(0) + (g.o * direction).sum(1)
    fields = []
    for idx in g.knee + g.feet:
        if idx in g.geo.mesh:
            local = g.geo.samples_on(idx) @ g.geo.axis[idx].T
            fields.append((idx, local, direction, barrier))
    g.wall = fields


def clearance_step(g, add, w):
    c = g.c
    for i, local, n, off in g.wall:
        at = local[(mv(tr(c.R[:, i]), n) @ local.T).argmin(1)]
        x = c.P[:, i] + mv(c.R[:, i], at)
        lack = (off + 0.009 - (n * x).sum(1)).clip(0.0)
        add(n[:, None] @ c.jac(i, x), lack[:, None], w * (lack > 0.0))
    # Preserve both wrists in the grasp. Once a hand is free, yield space to
    # the other hand before blending to unconstrained source motion.
    i, j = g.wrist
    delta = c.P[:, j] - c.P[:, i]
    free = (~g.flags).any(1)
    deficit = (0.21 - norm(delta)).clip(0.0)
    add(
        unit(delta)[:, None] @ (c.jac(j, c.P[:, j]) - c.jac(i, c.P[:, i])),
        deficit[:, None],
        0.09 * w * free * (deficit > 0.0),
    )


def fit(g, steps=85, strict=False):
    c = g.c
    c.lim = g.limits.copy()
    baseline(g)
    clearance(g)
    if strict:
        obstacles(g)
        for j, hand in enumerate(g.flags.T):
            local, n, offset = g.guard[j]
            for a, b in gait.intervals(~hand):
                if a > 0:
                    ids = np.minimum(b - 1, a + np.arange(b - a) * 2 + 3)
                    g.guard[j][2][a:b] = (
                        offset[ids] - (n[ids] * g.o[ids]).sum(1) + (n[a:b] * g.o[a:b]).sum(1)
                    )
        g.preserve = g.flags.astype(float)
    for j, name in enumerate(c.drivers):
        if "_knee_" in name:
            c.lim[j, 0] = max(0.08, c.lim[j, 0])
        if "_ankle_roll" in name:
            c.lim[j] *= 0.95
    eye = np.eye(c.d)
    reg = np.r_[12.0, 12.0, 8.0, [0.68] * 3, [0.06] * c.n]
    J = np.broadcast_to(eye, (c.t, c.d, c.d))
    for it in range(steps):
        d = np.column_stack([c.p - g.p_ref, log(c.rootR @ tr(g.r_ref)), c.q - g.q_ref])
        pose = np.column_stack([c.p, log(c.rootR @ tr(g.r_ref)), c.q])
        temporal = [J]
        drift = [pose]
        H = np.broadcast_to(np.diag(reg + 0.18), (c.t, c.d, c.d)).copy()
        b = -reg * d

        def add(A, e, w):
            if np.ndim(w):
                w = np.asarray(w)[:, None]
            H[:] += tr(A) @ (A * (w[..., None] if np.ndim(w) else w))
            b[:] += mv(tr(A), e * w)

        def point(i):
            return c.jac(i, c.P[:, i])

        def rot(i):
            return tr(c.X * c.mask[i])

        def segment(i, j, aim, cost):
            add(point(i) - point(j), aim - (c.P[:, i] - c.P[:, j]), cost)

        def axis(ids, n, w):
            length = norm(c.P[:, ids[1]] - c.P[:, ids[0]])
            segment(ids[1], ids[0], n * length[:, None], w)

        # The desired arm directions come from the source even after release.
        R = min(8.0e4, 15.0 * 1.22**it)
        for j, (foot, hip, knee, sh, el, wrist) in enumerate(
            zip(g.feet, g.hip, g.knee, g.shoulder, g.elbow, g.wrist)
        ):
            r = log(g.FR[foot] @ tr(c.R[:, foot]))
            add(rot(foot)[:, :2], r[:, :2], R * 0.35)
            add(rot(foot)[:, 2:], r[:, 2:], 6.0)
            v = g.FP[foot] - c.P[:, foot]
            add(point(foot)[:, :2], v[:, :2], 200.0)
            plant = np.where(g.planted[j], 26.0, 8.0)
            temporal.extend([plant[:, None, None] * point(foot)[:, :2], 2.0 * rot(foot)[:, 2:]])
            drift.extend([-plant[:, None] * v[:, :2], -2.0 * r[:, 2:]])
            add(point(foot)[:, 2:], v[:, 2:], R * 10.0)
            segment(knee, hip, g.leg_length[:, j, None] * unit(g.K[:, j] - g.H[:, j]), 6.0)
            segment(el, sh, g.lengths[0][:, j, None] * unit(g.E[:, j] - g.S[:, j]), 35.0)
            segment(wrist, el, g.lengths[1][:, j, None] * unit(g.W[:, j] - g.E[:, j]), 20.0)
            active = g.pressure[:, j]
            if strict:
                temporal.append(9.0 * point(wrist))
                drift.append(9.0 * c.P[:, wrist])
            lock = R * g.flags[:, j] + min(R, 5.0e3) * g.preserve[:, j] ** 4
            add(point(wrist), c.orig[:, wrist] - c.P[:, wrist], active**2 * 45.0 + lock)
            add(
                rot(wrist), log(c.rot[:, wrist] @ tr(c.R[:, wrist])), active**2 * 1.0 + lock * 0.025
            )
            if it >= 8:
                repel(g, add, j, wrist, min(R, 1.0e4) * (1.0 - g.preserve[:, j]) ** 2)
        if it >= 6:
            separate_feet(g, add, min(R, 8000.0))
        if strict and it >= 8:
            clearance_step(g, add, min(R, 8000.0))
        axis(g.hip, g.hip_axis, 22.0)
        axis(g.shoulder, g.chest_axis, 40.0)
        trunk = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
        A = sum(point(i) for i in g.shoulder) - sum(point(i) for i in g.hip)
        add(0.5 * A, g.trunk[:, None] * g.U - trunk, 26.0)
        com, K = gait.center(g)
        line = g.support[:, :, :2]
        m = (np.asarray(g.floor).T < 0.02).astype(float)
        m /= m.sum(1)[:, None]
        delta = sum((c.P[:, i] - g.FP[i]) * m[:, j, None] for j, i in enumerate(g.feet))
        K -= sum(point(i) * m[:, j, None, None] for j, i in enumerate(g.feet))
        over = mv(line, com[:, :2] - delta[:, :2]) + g.support[:, :, 2] + 0.015
        add((line @ K[:, :2]) * (over > 0.0)[:, :, None], -over.clip(0.0), min(1700.0, R))
        # Penalize absolute velocity as well as changes of the correction.
        lo, hi = step_bounds(c)
        x = sup.coupled(
            H,
            b,
            d,
            np.concatenate(temporal, axis=1),
            np.column_stack(drift),
            np.full(c.t - 1, 13.0),
            lo,
            hi,
            2.0,
        )
        increment(c, x * (0.8 if it < 32 else 0.36))
    for _ in range(15):
        H = np.broadcast_to(eye * 1.0e-8, (c.t, c.d, c.d)).copy()
        b = np.zeros_like(d)
        for j, i in enumerate(g.wrist):
            add(point(i), c.orig[:, i] - c.P[:, i], g.flags[:, j])
            add(rot(i), log(c.rot[:, i] @ tr(c.R[:, i])), g.flags[:, j] * 0.03)
        for i in g.feet:
            add(point(i)[:, 2:], (g.FP[i] - c.P[:, i])[:, 2:], 6.0)
            add(rot(i)[:, :2], log(g.FR[i] @ tr(c.R[:, i]))[:, :2], 0.15)
        x = _bounded(H, b, *step_bounds(c))
        increment(c, x)
        if abs(x).max() < 1.0e-7:
            break
    return c.export(g.d.z)


def evaluate(g, z, base):
    c = g.c
    P = z["world"][:, :, :3] * 0.01
    R = mat(z["world"][:, :, 3:7])
    aligned = misalignment(g, P)
    e = norm(P[:, g.wrist] - c.orig[:, g.wrist])[g.flags]
    a = norm(log(R[:, g.wrist] @ tr(c.rot[:, g.wrist])))[g.flags]
    floor = np.asarray(sup.floor_cm(z, g.d.m))
    support = gait.bal.measure(g.d.rig, z, g.d.m, True)[1]["distance_cm"]
    v = np.diff(z["qpos"][:, 7:], axis=0)
    speed = float(abs(v).max() / g.dt)
    fore = norm(np.diff(P[:, g.wrist], axis=0))
    planted = np.asarray(g.planted).T
    footprint = norm(np.diff(P[:, g.feet, :2], axis=0))[planted[:-1] & planted[1:]]
    stats = dict(
        angles_deg=aligned.mean(0).tolist(),
        max_deg=aligned.max(0).tolist(),
        max_wrist_m=float(e.max()),
        max_wrist_rad=float(a.max()),
        support_cm=float(support.max()),
        min_floor_cm=float(floor.min()),
        max_rate_rad_s=speed,
        max_wrist_step_m=float(fore.max()),
        max_stance_step_m=float(footprint.max(initial=0.0)),
    )
    reasons = []
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(z["qpos"])):
        reasons.append("nonfinite")
    if (aligned.mean(0)[1:] >= base.mean(0)[1:]).any():
        reasons.append("alignment")
    if e.max() > 1.0e-6 or a.max() > 1.0e-5:
        reasons.append("contact")
    if (floor < -0.01).any() or support.max() > 2.0:
        reasons.append("support")
    if speed > 6.5 or fore.max() / g.dt > 3.5:
        reasons.append("joint speed")
    if footprint.max(initial=0.0) > 0.025:
        reasons.append("foot sliding")
    if (c.q < c.lim[:, 0] - 1.0e-7).any() or (c.q > c.lim[:, 1] + 1.0e-7).any():
        reasons.append("limit")
    if any(frames.any() for frames in contact(g, z).values()):
        reasons.append("lower body")
    # Bearing shells around multi-axis joints may overlap even at rest.
    # Report these separately. No new hand-prop or nonlocal self intersection.
    hits = g.geo.crossings(z, g.active)
    housing = {}
    added = {}
    for (i, j), frames in hits.items():
        target = added
        if j != g.geo.obj and np.count_nonzero(c.mask[i] != c.mask[j]) == 2:
            ids = np.flatnonzero((c.mask[i] != c.mask[j])[:, 0])
            if norm(c.C[:, ids[0]] - c.C[:, ids[1]]).max() < 0.08:
                target = housing
        name = str(c.names[i]) + "/" + (str(c.names[j]) if j != g.geo.obj else "object")
        target[name] = gait.intervals(frames)
    if added:
        reasons.append("mesh")
    stats.update(added=added, bearing_overlaps=housing)
    return stats, reasons


def solve(z, source, flags, scale, rig):
    """Reconstruct a failed stance only on sustained disagreement and leg impact."""
    if not np.any(flags):
        return z, dict(status="unchanged")
    g = prepare(z, source, flags, scale, rig)
    source_axes(g)
    base = misalignment(g, g.c.orig)
    report = dict(status="unchanged", angles_deg=base.mean(0).tolist())
    # Horizontal shoulder orientation becomes ill-defined in a deep bend.
    # Require disagreement in both facing and trunk, and physical interference.
    divergent = (base[:, 1] > 60.0) & (base[:, 2] > 20.0)
    if divergent.mean() < 0.25 or divergent.sum() * g.dt < 0.3:
        return z, report
    hit = np.logical_or.reduce(list(contact(g).values()))
    report.update(leg_contact_frames=int(hit.sum()))
    if hit.sum() * g.dt < 0.15 or not ground(g):
        return z, report
    candidate = fit(g, 85)
    stats, rejected = evaluate(g, candidate, base)
    if "mesh" in rejected:
        report.update(initial=stats)
        candidate = fit(g, strict=True)
        stats, rejected = evaluate(g, candidate, base)
    report.update(status="rejected" if rejected else "accepted", result=stats, reasons=rejected)
    return (z if rejected else candidate), report
