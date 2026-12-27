"""Repair sustained upper-arm and trunk intersections with locked extremities.

Inputs are the synchronized source and robot pose, prop scale and calibration.
The reference for each arm is its observed upper/lower segment direction.
The solve retains the object, hands and feet at their input transforms.
"""

from types import SimpleNamespace as NS

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull, QhullError

from . import gait, posture
from . import stride_relief as sr
from .articulation import Arm, constrained_step, differences
from .box_posture import _bounded
from .gait import F, log, mat, mv, norm, tr, unit


def prepare(z, source, scale, rig):
    path = rig.urdf
    model = gait.sup.with_urdf_leg_limits(z, rig.body, path)
    model = posture.complete(z, model, rig.binding, path)
    c = gait.chain(z, model)
    c.fk()
    d = NS(z=z, src=source, scale=scale, rig=rig, m=model)

    def pair(name):
        return [c.ix[side + "_" + name + "_link"] for side in gait.sup.SIDES]

    basis = (mat(z["objects"][:, 3:7]) * F) @ tr(mat(source["object_quat_xyzw"]))

    def source_pair(name):
        names = list(source["joint_names"])
        return source["positions"][:, [names.index(s + name) for s in ("Left", "Right")]] @ tr(
            basis
        )

    hip, knee, ankle, shoulder, elbow, wrist = map(
        pair, ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "elbow", "wrist_yaw")
    )
    torso = c.par[shoulder[0]]
    assert c.par[shoulder[1]] == torso
    upper = [pair(n) for n in ("shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
    feet = [gait.sup.foot(z, model, s)[0] for s in gait.sup.SIDES]
    fixed = feet + wrist
    c.lock = fixed
    static = set(gait.descendants(c))
    dt = float(np.median(np.diff(source["time_seconds"])))
    H, K, A, S, E, W = map(source_pair, ("UpLeg", "Leg", "Foot", "Arm", "ForeArm", "Hand"))
    source_axis = unit(S.mean(1) - H.mean(1))
    lateral = unit(S[:, 0] - S[:, 1])
    forward = unit(np.cross(source_axis, lateral))
    chest = np.stack((forward, np.cross(source_axis, forward), source_axis), axis=-1)
    src = gait.flex(H, K, A)
    kcol = np.array([c.bybone[b] for b in knee])
    r0 = c.rootR.copy()
    p0 = c.p.copy()
    movable = active = np.ones(c.t, bool)
    g = NS(
        c=c,
        d=d,
        hip=hip,
        knee=knee,
        ankle=ankle,
        shoulder=shoulder,
        elbow=elbow,
        wrist=wrist,
        torso=torso,
        upper=upper,
        feet=feet,
        fixed=fixed,
        static=static,
        source_axis=source_axis,
        chest=chest,
        src=src,
        S=S,
        E=E,
        W=W,
        dt=dt,
        movable=movable,
        active=active,
        pair=pair,
        kcol=kcol,
        r0=r0,
        p0=p0,
    )
    geo = sr.Shells(g)
    # Include the rigid outer shell on rigs with separate torso covers.
    g.trunk = [
        i
        for i in geo.mesh
        if i != geo.obj
        and np.array_equal(c.mask[i], c.mask[torso])
        and (i == torso or np.ptp(geo.mesh[i][0].reshape(-1, 3), axis=0).max() > 0.15)
    ]
    return g, geo


def crossing(g, geo, z=None):
    view = geo.initial if z is None else geo.transform(z)
    hits = np.zeros((g.c.t, 2, len(g.upper)), bool)
    for body in g.trunk:
        for j, pair in enumerate(g.upper):
            for side, link in enumerate(pair):
                hits[:, side, j] |= geo.collide(body, link, view, g.active)
    return hits


def support(g):
    c = g.c
    d = g.d
    _, g.detail = gait.bal.measure(d.rig, d.z, d.m, True)
    area = gait.bal.footprint(d.z, d.m)
    lines = []
    for i in range(c.t):
        pts = np.vstack([v[i, v[i, :, 2] <= 2.0, :2] for v in area]) * 0.01
        if len(pts) < 3:
            return False
        try:
            lines.append(ConvexHull(pts).equations)
        except QhullError:
            return False
    g.support = np.zeros((c.t, max(map(len, lines)), 3))
    g.support[:, :, 2] = -10.0
    for i, planes in enumerate(lines):
        g.support[i, : len(planes)] = planes
    ids, weights, local, _ = gait.bal.inertia(d.rig, tuple(c.names))
    g.ids = ids
    g.local = np.stack([c.axis[c.names[i]] @ x for i, x in zip(ids, local)]) * 0.01
    g.weights = weights / weights.sum()
    g.bodies = c.mask[ids, :, 0].T * g.weights[None, :]
    g.com_bias = np.zeros((c.t, 3))
    g.com_bias = g.detail["com_cm"] * 0.01 - gait.center(g)[0]
    return True


def references(g, geo):
    c = g.c
    g.waist = np.flatnonzero(c.mask[g.torso, 6:, 0])
    g.upper_dir = unit(g.E - g.S)
    g.lower_dir = unit(g.W - g.E)
    # A lateral support plane, based on the actual shell widths. Sides
    # follow the trunk, so crossing behind a tilted chest is still detected.
    width = max(abs(geo.mesh[i][0][:, :, 1]).max() for i in g.trunk)
    radius = max(abs(geo.mesh[i][0][:, :, 1]).max() for i in g.upper[1])
    g.span = width + radius + 0.008
    g.support_margin = g.detail["distance_cm"] * 0.01
    g.legs = np.flatnonzero(np.any(c.mask[g.feet, 6:, 0], axis=0))
    g.arms = np.flatnonzero(np.any(c.mask[g.wrist, 6:, 0], axis=0) & (c.mask[g.torso, 6:, 0] == 0))
    g.lower = np.r_[np.arange(6), 6 + g.legs]


def objective(g, add, it):
    c = g.c
    w = min(600.0, 8.0 * 1.12**it)
    J, residual = sr.endpoints(g)
    add(J, residual, w)
    # Keep the torso's anatomical frame near the source, with a soft knee
    # extension term to keep grasp reach feasible.
    for i, weight in ((g.torso, 0.50), (c.root, 0.30)):
        rot = c.R[:, i] @ c.bind(i)
        add(tr(c.X * c.mask[i]), log(g.chest @ tr(rot)), weight)
    eye = np.eye(c.d)[6:][None]
    add(eye[:, g.waist], -c.q[:, g.waist], 0.2)
    add(eye[:, g.kcol], np.minimum(0.0, g.src + 0.28 - c.q[:, g.kcol]), 0.5)
    for j in range(2):
        sh, el, wr = g.shoulder[j], g.elbow[j], g.wrist[j]
        for i, k, direction, gain in (
            (sh, el, g.upper_dir[:, j], 2.6),
            (el, wr, g.lower_dir[:, j], 1.4),
        ):
            delta = c.P[:, k] - c.P[:, i]
            target = norm(delta)[:, None] * direction
            add(c.jac(k, c.P[:, k]) - c.jac(i, c.P[:, i]), target - delta, gain)
        side = c.R[:, g.torso] @ c.axis[c.names[g.torso]][:, 1] * (1.0 - 2.0 * j)
        pos = c.P[:, el]
        depth = g.span - ((pos - c.P[:, g.torso]) * side).sum(1)
        J = c.jac(el, pos) - c.jac(g.torso, pos)
        add(side[:, None] @ J, depth[:, None], (depth > 0.0) * 26.0)
    centroid, J = gait.center(g)
    A = g.support[:, :, :2]
    margins = mv(A, centroid[:, :2]) + g.support[:, :, 2] + 0.004
    add((A @ J[:, :2]) * (margins > 0.0)[:, :, None], -margins.clip(0.0), min(250.0, w))
    # Keep the knees apart in the interior of each stride, including the
    # interval where a shin sweeps past the contralateral thigh.
    for i, j in ((g.knee[0], g.knee[1]), (g.knee[0], g.hip[1]), (g.knee[1], g.hip[0])):
        delta = c.P[:, i] - c.P[:, j]
        J = c.jac(i, c.P[:, i]) - c.jac(j, c.P[:, j])
        need = np.minimum(norm(c.orig[:, i] - c.orig[:, j]) + 0.012, 0.218) - norm(delta)
        add(unit(delta)[:, None] @ J, need[:, None], (need > 0.0) * 32.0)
    for side in range(2):
        i, j, k = g.knee[side], g.hip[1 - side], g.knee[1 - side]
        v = c.P[:, k] - c.P[:, j]
        t = np.clip(((c.P[:, i] - c.P[:, j]) * v).sum(1) / (v * v).sum(1), 0.0, 0.9)
        delta = c.P[:, i] - c.P[:, j] - v * t[:, None]
        J = (
            c.jac(i, c.P[:, i])
            - c.jac(j, c.P[:, j]) * (1.0 - t[:, None, None])
            - c.jac(k, c.P[:, k]) * t[:, None, None]
        )
        need = 0.167 - norm(delta)
        add(unit(delta)[:, None] @ J, need[:, None], (need > 0.0) * 45.0)
    up = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
    axis = unit(up)
    vertical = unit(np.array([0.0, 0.0, 1.0]) - axis * axis[:, 2:3])
    excess = np.deg2rad(gait.angles(up) - np.maximum(gait.angles(g.source_axis) + 28.0, 40.0))
    J = 0.5 * sum(c.jac(i, c.P[:, i]) - c.jac(j, c.P[:, j]) for i, j in zip(g.shoulder, g.hip))
    add(vertical[:, None] @ J, (excess * norm(up))[:, None], (excess > 0.0) * 6.0)


def fit(g, blocked=None, iterations=60):
    c = g.c
    if blocked is None:
        sr.restore(g)
        # The old swivel can be trapped on the inner side of the ribcage.
        # Reopen both elbow chains from a symmetric near-extended seed.
        c.q[:, g.arms] = 0.0
        c.q[:, [c.bybone[i] for i in g.elbow]] = 1.25
        c.q[:] = np.clip(c.q, np.minimum(c.lim[:, 0], c.q0), np.maximum(c.lim[:, 1], c.q0))
        c.fk()
    lo = np.column_stack([np.full((c.t, 6), -1.0), np.minimum(c.lim[:, 0], c.q0) - c.q0])
    hi = np.column_stack([np.full((c.t, 6), 1.0), np.maximum(c.lim[:, 1], c.q0) - c.q0])
    fixed = np.r_[np.zeros(6, bool), ~np.any(c.mask[g.fixed, 6:, 0], axis=0)]
    lo[:, fixed] = hi[:, fixed] = 0.0
    # Leave head and auxiliary hinges unchanged. Keep wrist and ankle
    # covers away from joint stops without altering the held transforms.
    for tag, fraction in (("wrist_pitch", 0.75), ("wrist_yaw", 0.85), ("ankle_pitch", 0.65)):
        for link in g.pair(tag):
            i = c.bybone[link]
            lower, upper = c.lim[i] * fraction
            v = c.q0[:, i]
            if tag == "ankle_pitch":
                lower, upper = np.minimum(lower, v), np.maximum(upper, v)
                lower = np.maximum(lower, gait.smooth(lower, 1.2))
                upper = np.minimum(upper, gait.smooth(upper, 1.2))
            lo[:, 6 + i] = lower - v
            hi[:, 6 + i] = upper - v
    if blocked is not None:
        # A collision in the moving lower body constrains the admissible
        # correction locally. Re-fit within a smooth transition, holding
        # the already solved trajectory fixed outside this neighborhood.
        distance = distance_transform_edt(~blocked) * g.dt
        gate = gait.quintic((distance - 0.08) / 0.32)
        ref = sr.offset(g)
        locked = distance > 0.96
        lo[locked] = hi[locked] = ref[locked]
        radius = np.abs(ref[:, g.lower]) + np.r_[[0.02] * 3, [0.08] * 3, [0.12] * len(g.legs)]
        lo[:, g.lower] = np.maximum(lo[:, g.lower] * gate[:, None], -gate[:, None] * radius)
        hi[:, g.lower] = np.minimum(hi[:, g.lower] * gate[:, None], gate[:, None] * radius)
        sr.restore(g)
        ref[:, g.lower] *= gate[:, None]
        sr.apply(c, ref)
    reg = np.r_[[4.0] * 3, [0.55] * 3, [0.10] * c.n]
    reg[6 + g.legs] = 0.82
    reg[6 + g.kcol] = 0.36
    factors = np.r_[[5.0] * 3, [1.3] * 3, [1.0] * c.n]
    bands = differences(c.t, [0.0, 20.0, 1200.0])
    weights = [w[:, None] * factors**2 for w in bands]
    eye = np.eye(c.d)
    blocks = [eye * v[:, :, None] for v in weights]
    for it in range(iterations):
        delta = sr.offset(g)
        trajectory = np.column_stack([c.p, delta[:, 3:6], c.q])
        H = [blocks[0].copy()] + blocks[1:]
        rhs = -delta * reg**2
        H[0] += eye * (reg**2 + 0.005)
        for lag, v in enumerate(weights):
            rhs[lag:] -= v * trajectory[: len(v)]
            if lag:
                rhs[: len(v)] -= v * trajectory[lag:]

        def add(J, e, gain):
            if not np.isscalar(gain):
                J = J * gain[:, None, None]
                e = e * gain[:, None]
                gain = 1.0
            H[0][:] += (tr(J) @ J) * gain**2
            rhs[:] += mv(tr(J), e) * gain**2

        objective(g, add, it if blocked is None else it + 10)
        step = constrained_step(H, rhs, lo - delta, hi - delta)
        step *= np.minimum(0.72, 0.18 / abs(step).max(1, keepdims=True).clip(1.0e-10))
        sr.apply(c, step)
    project(g, lo, hi)
    polish(g, lo, hi, factors)
    project(g, lo, hi)
    return c.export(g.d.z)


def project(g, lo, hi):
    c = g.c
    eye = np.eye(c.d)
    for _ in range(28):
        J, residual = sr.endpoints(g)
        if abs(residual).max() < 1.0e-9:
            break
        delta = sr.offset(g)
        step = _bounded(tr(J) @ J + 1.0e-4 * eye, mv(tr(J), residual), lo - delta, hi - delta)
        step *= np.minimum(1.0, 0.04 / abs(step).max(1, keepdims=True).clip(1.0e-10))
        sr.apply(c, step)


def polish(g, lo, hi, factors):
    """Reduce velocity and acceleration peaks in the endpoint null space."""
    c = g.c
    eye = np.eye(c.d)
    start = sr.offset(g)
    weights = [w[:, None] * factors**2 for w in differences(c.t, [0.0, 0.10, 0.40])]
    blocks = [eye * v[:, :, None] for v in weights]
    for _ in range(9):
        delta = sr.offset(g)
        trajectory = np.column_stack([c.p, delta[:, 3:6], c.q])
        H = [b.copy() for b in blocks]
        rhs = -(delta - start) * factors**2
        H[0] += eye * factors**2
        for lag, v in enumerate(weights):
            rhs[lag:] -= v * trajectory[: len(v)]
            if lag:
                rhs[: len(v)] -= v * trajectory[lag:]
        # One-sided penalties affect only samples beyond the smooth zone.
        for order, radius, mass, stencil in ((1, 0.145, 6.0, (-1, 1)), (2, 0.08, 5.0, (1, -2, 1))):
            speeds = np.diff(trajectory, n=order, axis=0)
            rem = speeds - np.clip(speeds, -radius, radius)
            K = mass * (rem != 0.0)
            n = len(rem)
            for i, a in enumerate(stencil):
                rhs[i : i + n] -= K * a * rem
                for j, b in enumerate(stencil[: i + 1]):
                    H[i - j][j : j + n] += eye * (K * (a * b))[:, None]
        J, e = sr.endpoints(g)
        H[0] += (tr(J) @ J) * 1.0e6
        rhs += mv(tr(J), e) * 1.0e6
        centroid, J = gait.center(g)
        A = g.support[:, :, :2]
        margins = (
            mv(A, centroid[:, :2])
            + g.support[:, :, 2]
            + 0.001
            - np.maximum(0.0, g.support_margin[:, None])
        )
        B = (A @ J[:, :2]) * (margins > 0.0)[:, :, None]
        H[0] += (tr(B) @ B) * 250.0**2
        rhs += mv(tr(B), -margins.clip(0.0)) * 250.0**2
        step = constrained_step(H, rhs, lo - delta, hi - delta)
        sr.apply(c, step * 0.35)


def measures(g, z):
    P = z["world"][:, :, :3] * 0.01
    k = np.rad2deg(gait.flex(P[:, g.hip], P[:, g.knee], P[:, g.ankle]))
    tilt = gait.angles(P[:, g.shoulder].mean(1) - P[:, g.hip].mean(1))
    upper = unit(P[:, g.elbow] - P[:, g.shoulder])
    mismatch = np.degrees(np.arccos((upper * g.upper_dir).sum(2).clip(-1.0, 1.0)))
    q = np.rad2deg(z["qpos"][:, 7:])
    rotation = mat(z["world"][:, :, 3:7])
    turn = np.rad2deg(log(rotation[1:] @ tr(rotation[:-1])))
    return dict(
        knee=float(k.mean()),
        tilt=float(tilt.mean()),
        peak=float(tilt.max()),
        upper_error=float(mismatch.mean()),
        knee_error=float(np.abs(k - np.rad2deg(g.src)).mean()),
        hinge_step=float(np.abs(np.diff(q, axis=0)).max()),
        hinge_acc=float(np.abs(np.diff(q, axis=0, n=2)).max()),
        link_step=float(norm(turn).max()),
        link_acc=float(norm(np.diff(turn, axis=0)).max()),
        step_cm=float(norm(np.diff(P, axis=0)).max() * 100.0),
    )


def locked_error(g, t):
    # Rebuild the body and all distal attachments directly from exported
    # drivers. No copying the input transforms can conceal a bad projection.
    d = g.d
    c = gait.chain(d.z, d.m)
    c.rootR = mat(t["qpos"][:, [4, 5, 6, 3]]) * F[:, None] * F
    c.p += (t["qpos"][:, :3] - d.z["qpos"][:, :3]) * F
    c.q = t["qpos"][:, 7:]
    c.fk()
    ids = sorted(g.static)
    spin = norm(log(c.R[:, ids] @ tr(c.rot[:, ids])))
    position = norm(c.P[:, ids] - c.orig[:, ids])
    return dict(
        mm=float(position.max() * 1000.0),
        degrees=float(np.rad2deg(spin).max()),
        fk_mm=float(norm(c.P - t["world"][:, :, :3] * 0.01).max() * 1000.0),
        fk_matrix=float(np.abs(c.R - mat(t["world"][:, :, 3:7])).max()),
        limit=float(
            max(
                0.0,
                (c.q - np.maximum(c.lim[:, 1], c.q0)).max(),
                (np.minimum(c.lim[:, 0], c.q0) - c.q).max(),
            )
        ),
    )


def check(g, t, before, after, report):
    original = measures(g, g.d.z)
    corrected = measures(g, t)
    errors = locked_error(g, t)
    support_loss = sr.new_support(g, t)
    rejected = []
    if errors["mm"] > 0.001 or errors["degrees"] > 0.001:
        rejected.append("endpoints")
    if errors["limit"] > 1.0e-6 or errors["fk_mm"] > 0.002 or errors["fk_matrix"] > 1.0e-5:
        rejected.append("kinematics")
    if support_loss.any():
        rejected.append("support")
    if after[:, :, 2:].sum() >= before[:, :, 2:].sum() or after.sum() >= before.sum():
        rejected.append("arm crossing")
    if corrected["upper_error"] >= original["upper_error"]:
        rejected.append("upper arm direction")
    if corrected["knee_error"] > original["knee_error"] + 1.0:
        rejected.append("knee")
    if corrected["peak"] > max(original["peak"], 33.0) + 0.05:
        rejected.append("lean")
    for field, cap, slack in (
        ("hinge_step", 9.0, 1.0),
        ("hinge_acc", 3.0, 1.05),
        ("link_step", 15.0, 1.0),
        ("link_acc", 4.0, 1.05),
        ("step_cm", 10.0, 1.0),
    ):
        if corrected[field] > max(cap, original[field] * slack + 1.0e-4):
            rejected.append(field)
    report.update(
        proposed=after.sum(0).tolist(),
        original=original,
        corrected=corrected,
        locked=errors,
        support_loss=gait.intervals(support_loss),
        rejected=rejected,
    )
    return rejected


def swivel(g, side, needed, gate):
    """Use the free elbow swivel while holding the shoulder base and wrist."""
    c = g.c
    arm = Arm(c, gait.sup.SIDES[side])
    el = g.elbow[side]
    t, m = arm.q0.shape
    eye = np.eye(m)
    mask = c.mask[el, np.array(arm.index) + 6, 0]
    sh = c.orig[:, g.shoulder[side]]
    outward = c.rot[:, g.torso] @ c.axis[c.names[g.torso]][:, 1] * (1.0 - 2.0 * side)
    reference = c.orig[:, el]
    old = ((reference - c.orig[:, g.torso]) * outward).sum(1)
    goal = np.minimum(g.span, old + 0.09)
    target = sh + norm(reference - sh)[:, None] * g.upper_dir[:, side]
    wrist, frame = c.orig[:, arm.tip], c.rot[:, arm.tip]
    fade = gait.quintic(1.0 - distance_transform_edt(~needed) * g.dt / 0.55) * gate
    lower = np.maximum(arm.lo, arm.q0 - 0.62 * fade[:, None])
    upper = np.minimum(arm.hi, arm.q0 + 0.62 * fade[:, None])
    # Anchor the correction at both ends of the contact neighborhood.
    bands = differences(t, [0.012, 0.20, 8.0])
    blocks = [w[:, None, None] * eye for w in bands]

    def endpoint():
        arm.update()
        return (
            np.concatenate([arm.jac(arm.P), 0.24 * tr(arm.axis)], axis=1),
            np.column_stack([wrist - arm.P, 0.24 * log(frame @ tr(arm.R))]),
        )

    for it in range(26):
        J, residual = endpoint()
        weight = min(1.0e5, 80.0 * 1.5**it)
        H = [blocks[0].copy()] + blocks[1:]
        rhs = mv(tr(J), residual) * weight
        H[0] += tr(J) @ J * weight + 0.002 * eye
        delta = arm.q - arm.q0
        for lag, w in enumerate(bands):
            rhs[lag:] -= w[:, None] * delta[: len(w)]
            if lag:
                rhs[: len(w)] -= w[:, None] * delta[lag:]
        pos = c.P[:, el]
        E = arm.jac(pos) * mask
        H[0] += (tr(E) @ E) * 4.0
        rhs += mv(tr(E), target - pos) * 4.0
        distance = ((pos - c.orig[:, g.torso]) * outward).sum(1)
        S = (outward[:, None] @ E) * ((distance < goal) * fade)[:, None, None]
        H[0] += (tr(S) @ S) * 25.0
        rhs += mv(tr(S), ((goal - distance) * fade)[:, None]) * 25.0
        x = constrained_step(H, rhs, lower - arm.q, upper - arm.q)
        arm.q += x * np.minimum(0.75, 0.08 / abs(x).max(1, keepdims=True).clip(1.0e-10))
    for _ in range(12):
        J, residual = endpoint()
        if np.max(np.abs(residual)) < 1.0e-9:
            break
        x = _bounded(tr(J) @ J + 1.0e-6 * eye, mv(tr(J), residual), lower - arm.q, upper - arm.q)
        arm.q += x * np.minimum(1.0, 0.05 / abs(x).max(1, keepdims=True).clip(1.0e-10))
    c.q[:, arm.index] = arm.q
    return arm.chain[:-1], arm.index


def local(g, geo, involved):
    c = g.c
    gate = np.ones(c.t)
    static = g.static
    try:
        for _ in range(4):
            sr.restore(g)
            links, joints = [], []
            for side in range(2):
                if involved[:, side].any():
                    bones, drives = swivel(g, side, involved[:, side], gate)
                    links.extend(bones)
                    joints.extend(drives)
            # Copy just the changing hinge frames. Leave the contact and
            # support chains byte-identical, also outside the active window.
            solved = c.export(g.d.z)
            t = dict(g.d.z, world=g.d.z["world"].copy(), qpos=g.d.z["qpos"].copy())
            moving = np.any(c.q != c.q0, axis=1)
            bones = np.ix_(moving, links)
            cols = np.ix_(moving, np.array(joints) + 7)
            t["world"][bones] = solved["world"][bones]
            t["qpos"][cols] = solved["qpos"][cols]
            g.static = set(range(len(c.names))) - set(links)
            bad = np.abs(sr.endpoints(g)[1]).max(1) > 1.0e-7
            bad |= sr.new_support(g, t)
            for hit in geo.crossings(t, g.active).values():
                bad |= hit
            if not bad.any():
                return t
            window = gait.quintic((distance_transform_edt(~bad) * g.dt - 0.07) / 0.32)
            gate = np.minimum(gate, window)
            if not (involved.any(1) & (gate > 0.1)).any():
                break
        return None
    finally:
        g.static = static


def changed_pairs(g, geo, t):
    """Recheck the exported pose independently of active sets and hit caches.

    In a swivel solve the hand, prop, base, leg, and most arm frames are
    copied unchanged. Two identical world transforms cannot add a crossing.
    Compare each remaining pair directly with both sets of visual meshes.
    """
    c = g.c
    np.testing.assert_array_equal(t["objects"], g.d.z["objects"])
    moved = np.any(t["world"] != g.d.z["world"], axis=2)
    moved = np.column_stack([moved, np.zeros(c.t, bool)])
    view = geo.transform(t)
    names = list(map(str, c.names)) + ["object"]
    count = 0
    for i in geo.mesh:
        for j in geo.mesh:
            if i >= j:
                continue
            frames = moved[:, i] | moved[:, j]
            if not frames.any():
                continue
            if j != geo.obj and np.count_nonzero(c.mask[i] != c.mask[j]) <= 1:
                continue
            count += int(frames.sum())
            proposed = geo.collide(i, j, view, frames)
            if proposed.any():
                added = proposed & ~geo.collide(i, j, geo.initial, proposed)
                if added.any():
                    return dict(
                        introduced=names[i] + " / " + names[j], frames=gait.intervals(added)
                    )
    return dict(pair_frames=count)


def accept(g, geo, before, t, *, local_only=False):
    report = {}
    rejected = check(g, t, before, crossing(g, geo, t), report)
    if not rejected:
        mesh = changed_pairs(g, geo, t) if local_only else posture.audit_collision(g, t)
        report["mesh_scope"] = "changed pairs" if local_only else "full"
        if "introduced" in mesh:
            rejected.append("new mesh crossing")
            report["mesh"] = mesh
        else:
            report["checked_pairs"] = mesh["pair_frames"]
    return report


def coupled(g, geo, before):
    t = fit(g)
    # First reject an unreachable contact or a persistent crossing. Then
    # use triangle intersections to localize the second, coupled solve.
    if abs(sr.endpoints(g)[1]).max() > 1.0e-6:
        return None, dict(rejected=["endpoints"])
    if crossing(g, geo, t)[:, :, 2:].sum() >= before[:, :, 2:].sum():
        return None, dict(rejected=["arm crossing"])
    hits = geo.crossings(t, g.active)
    if hits:
        blocked = np.logical_or.reduce(list(hits.values()))
        t = fit(g, blocked, 36)
    report = accept(g, geo, before, t)
    if hits:
        report["lower_limited"] = gait.intervals(blocked)
    return t, report


def solve(z, source, flags, scale, rig):
    """Correct sustained upper-body conflicts, subject to an independent audit."""
    if len(flags) < 6:
        return z, dict(status="unchanged")
    g, geo = prepare(z, source, scale, rig)
    before = crossing(g, geo)
    report = dict(status="unchanged", crossings=before.sum(0).tolist())
    involved = before[:, :, 2:].any(2)
    if not np.any(involved.sum(0) * g.dt >= 0.2):
        return z, report
    if not support(g) or not np.isfinite(g.detail["distance_cm"]).all():
        return z, dict(report, reason="incomplete support")
    references(g, geo)
    report["status"] = "rejected"
    # A simultaneous shoulder and elbow conflict may require moving the
    # ribcage. Isolated forearm crossings can use the spare arm degree of
    # freedom without disturbing any other part of the original movement.
    proximal = involved & before[:, :, :2].any(2)
    if np.any(proximal.sum(0) * g.dt >= 0.2):
        t, attempt = coupled(g, geo, before)
        if not attempt["rejected"]:
            return t, dict(report, status="accepted", method="coupled", **attempt)
        report["coupled"] = attempt
    t = local(g, geo, involved)
    if t is None:
        return z, dict(report, rejected=["no feasible swivel"])
    report.update(accept(g, geo, before, t, local_only=True), method="swivel")
    if report["rejected"]:
        return z, report
    report["status"] = "accepted"
    return t, report
