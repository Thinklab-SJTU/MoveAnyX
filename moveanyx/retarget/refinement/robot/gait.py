"""Source-relative leg extension with four locked endpoints and support checks.

The solver consumes numeric source and target tracks, plus a mechanical
calibration. A candidate can only replace the input after an independent
FK pass, balance diagnostics and full visual mesh crossing checks.
"""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
from xml.etree import ElementTree

import numpy as np
from numba import njit
from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter1d
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from ... import support_posture as sup
from . import support as bal
from .box_posture import _Chain

F = np.array([1.0, -1.0, 1.0])


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[..., None].clip(1.0e-10)


def tr(x):
    return x.swapaxes(-1, -2)


def mv(x, y):
    return (x @ y[..., None])[..., 0]


def mat(q):
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def exp(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


def log(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*r.shape[:-2], 3)


def quintic(x):
    u = np.clip(x, 0.0, 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u * u)


def chain(z, m):
    return _Chain(
        z,
        list(zip(m["index"], m["axis"], m["limit"], m["driver"])),
        dict(zip(m["frame_keys"], m["frames"])),
        {},
    )


def smooth(v, w=1.35):
    return gaussian_filter1d(v, w, axis=0, mode="nearest")


def center(g):
    c = g.c
    pts = c.P[:, g.ids] + mv(c.R[:, g.ids], g.local)
    centroid = np.sum(pts * g.weights[None, :, None], axis=1) + g.com_bias
    vec = g.bodies @ pts - g.bodies.sum(1)[None, :, None] * c.C
    J = tr(np.cross(c.X, vec))
    J[:, :, :3] = np.eye(3)
    return centroid, J


def angles(v):
    return np.degrees(np.arccos(unit(v)[:, 2].clip(-1.0, 1.0)))


def flex(a, b, c):
    return np.arccos(np.sum(unit(a - b) * unit(b - c), axis=-1).clip(-1.0, 1.0))


def walk_window(feet, dt):
    # A stride has measurable displacement of the ankle, not toe rotation.
    # Join short double supports between consecutive strides.
    t = np.arange(len(feet))
    r = int(round(0.53 / dt))
    xy = feet[:, :, :2]
    excursion = norm(xy[np.minimum(t + r, t[-1])] - xy[np.maximum(t - r, 0)]).max(1)
    walking = excursion > 0.21
    bridge = np.ones(int(round(1.25 / dt)), bool)
    moving = walking | binary_closing(walking, structure=bridge)
    return quintic(distance_transform_edt(moving) * dt / 0.55)


def setup_walk(d):
    c = chain(d.z, d.m)
    c.fk()

    def pair(tag):
        return [c.ix[s + "_" + tag + "_link"] for s in sup.SIDES]

    hip, knee, ankle, shoulder, wrist = map(
        pair, ["hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "wrist_yaw"]
    )
    feet = [sup.foot(d.z, d.m, s)[0] for s in sup.SIDES]
    fixed = feet + wrist
    torso = c.par[shoulder[0]]
    kcol = np.array([c.bybone[b] for b in knee])
    nm = d.src["joint_names"].tolist()

    def limb(tag):
        return d.src["positions"][:, [nm.index(s + tag) for s in ("Left", "Right")]] * F

    H, K, A = map(limb, ["UpLeg", "Leg", "Foot"])
    src = smooth(flex(H, K, A), 1.35)
    source_axis = unit(smooth(limb("Arm").mean(1) - H.mean(1)))
    original = flex(c.P[:, hip], c.P[:, knee], c.P[:, ankle])
    difference = original - src
    dt = float(np.median(np.diff(d.src["time_seconds"])))
    walking = walk_window(A, dt)
    excess = quintic((smooth(difference.mean(1), 2.0) - np.radians(20.0)) / np.radians(18.0))
    alpha = walking * excess
    active = alpha > 0.0
    if not active.any():
        return None
    f = slice(max(0, np.flatnonzero(active)[0] - 1), min(c.t, np.flatnonzero(active)[-1] + 2))
    r0 = c.rootR.copy()
    p0 = c.p.copy()
    initial, detail = bal.measure(d.rig, d.z, d.m, True)
    area = bal.footprint(d.z, d.m)
    planes = {}
    for i in np.flatnonzero(active):
        pts = np.vstack([v[i, v[i, :, 2] <= 2.0, :2] for v in area]) * 0.01
        if len(pts) < 3:
            return None
        try:
            hull = ConvexHull(pts)
        except QhullError:
            return None
        planes[i] = hull.equations
    support = np.zeros((c.t, max(map(len, planes.values())), 3))
    support[:, :, 2] = -10.0
    for i, line in planes.items():
        support[i, : len(line)] = line
    ids, weights, local, _ = bal.inertia(d.rig, tuple(d.z["names"]))
    basis = dict(zip(d.m["frame_keys"], d.m["frames"]))
    local = np.stack([basis.get(c.names[i], np.eye(3)) @ v for i, v in zip(ids, local)]) * 0.01
    weights = weights / weights.sum()
    bodies = c.mask[ids, :, 0].T * weights[None, :]
    known = np.sum((c.P[:, ids] + mv(c.R[:, ids], local)) * weights[None, :, None], axis=1)
    com_bias = detail["com_cm"] * 0.01 - known
    return NS(**locals())


def diagnostics(g, z, probe):
    W = z["world"]
    P = W[:, :, :3] * 0.01
    angle = np.degrees(flex(P[:, g.hip], P[:, g.knee], P[:, g.ankle]))
    tilt = angles(P[:, g.shoulder].mean(1) - P[:, g.hip].mean(1))
    active = g.alpha > 0.95
    hold = g.fixed
    off = norm(P[:, hold] - g.c.orig[:, hold]) * 1.0e3
    rot = np.degrees(norm(log(mat(W[:, hold, 3:7]) @ tr(g.c.rot[:, hold]))))
    support, detail = bal.measure(g.d.rig, z, g.d.m, True)
    q = z["qpos"][:, 7:]
    v = np.degrees(abs(np.diff(q, axis=0)))
    spin = np.degrees(norm(log(mat(W[1:, :, 3:7]) @ tr(mat(W[:-1, :, 3:7])))))
    lim = max(
        (q - np.maximum(g.c.q0, g.c.lim[:, 1])).max(), (np.minimum(g.c.q0, g.c.lim[:, 0]) - q).max()
    )
    return dict(
        knee_deg=float(angle[active].mean()),
        deviation_deg=float(abs(angle[active] - np.degrees(g.src[active])).mean()),
        tilt_mean=float(tilt[active].mean()),
        tilt_max=float(tilt[g.active].max()),
        effect_mm=np.max(off, axis=0).round(7).tolist(),
        effect_turn=np.max(rot, axis=0).round(7).tolist(),
        limit=float(lim),
        outside5=support["outside_gt5cm"],
        walking_outside=int((detail["distance_cm"][g.active] > 0.0).sum()),
        walking_peak=float(detail["distance_cm"][g.active].max()),
        walking_p95=float(np.percentile(detail["distance_cm"][g.active], 95.0)),
        above2=support["both_above_2cm"],
        step_deg=float(v.max()),
        world_deg=float(spin.max()),
        active_step_deg=float(v[g.active[1:]].max()),
        active_world_deg=float(spin[g.active[1:]].max()),
        step_cm=float(norm(np.diff(W[:, :, :3], axis=0)).max()),
        knee_probe_deg=angle[probe].round(2).tolist(),
        hip_probe_cm=float(100.0 * P[probe, g.hip, 2].mean()),
        tilt_probe=float(tilt[probe]),
    )


def descendants(c):
    fixed = set()
    for b in c.children:
        if b in c.lock or c.par[b] in fixed:
            fixed.add(b)
    return sorted(fixed)


def audit(g, t, probe):
    d = g.d
    for k in d.z:
        if k not in ("world", "qpos"):
            np.testing.assert_array_equal(t[k], d.z[k])
    for k in ("world", "qpos"):
        np.testing.assert_array_equal(t[k][~g.active], d.z[k][~g.active])
        assert np.isfinite(t[k]).all()
    np.testing.assert_array_equal(t["world"][:, :, 7:], d.z["world"][:, :, 7:])
    c = chain(d.z, d.m)
    c.q = t["qpos"][:, 7:].astype(float)
    c.p += (t["qpos"][:, :3] - d.z["qpos"][:, :3]) * F
    c.rootR = mat(t["qpos"][:, [4, 5, 6, 3]]) * F[:, None] * F
    c.fk()
    c.lock = g.fixed
    lock = descendants(c)
    f = g.active
    fk = float(norm(c.P[f] - t["world"][f, :, :3] * 0.01).max() * 1.0e3)
    turn = float(np.max(abs(c.R[f] - mat(t["world"][f, :, 3:7]))))
    position = float(norm(c.P[:, lock] - c.orig[:, lock]).max() * 1.0e3)
    spin = float(np.degrees(norm(log(c.R[:, lock] @ tr(c.rot[:, lock])))).max())
    assert fk < 0.002 and turn < 1.0e-5, (fk, turn)
    before = diagnostics(g, d.z, probe)
    after = diagnostics(g, t, probe)
    reject = []
    if position > 0.001 or spin > 0.001:
        reject.append("endpoints")
    if after["outside5"] > before["outside5"] or after["walking_peak"] > max(
        0.0, before["walking_peak"]
    ):
        reject.append("support")
    if after["limit"] > 1.0e-6 or after["above2"] > before["above2"]:
        reject.append("mechanical")
    if after["active_step_deg"] > max(9.0, before["active_step_deg"]) or after[
        "active_world_deg"
    ] > max(15.0, before["active_world_deg"] + 0.05):
        reject.append("jump")
    if after["step_cm"] > max(10.0, before["step_cm"] + 0.05):
        reject.append("translation")
    if after["deviation_deg"] >= before["deviation_deg"] or after["tilt_max"] > max(
        33.0, before["tilt_max"]
    ):
        reject.append("posture")
    edges = np.flatnonzero(np.diff(np.r_[0, g.active, 0].astype(int))).reshape(-1, 2)
    return dict(
        frames=c.t,
        scale=d.scale,
        active_intervals=edges.tolist(),
        changed_frames=int(g.active.sum()),
        steady_frames=int((g.alpha > 0.95).sum()),
        probe=probe,
        source_probe_knee_deg=np.degrees(g.src[probe]).tolist(),
        source_probe_tilt=float(angles(g.source_axis)[probe]),
        fixed_order=[str(c.names[i]) for i in g.fixed],
        fixed_chain_mm=position,
        fixed_chain_turn_deg=spin,
        fk_mm=fk,
        fk_matrix=turn,
        original=before,
        corrected=after,
        rejected=reject,
        visual_repair_only=True,
    )


def eligible(g):
    P = g.c.orig
    # Hands and payload close to hips make the available correction space
    # too small for a reliable gait change without joint object optimization.
    u = P[:, g.hip, None]
    v = P[:, g.knee, None] - u
    offset = P[:, None, g.wrist] - u
    dist = norm(
        offset
        - v * ((offset * v).sum(-1, keepdims=True) / (v * v).sum(-1, keepdims=True)).clip(0.0, 1.0)
    ).min((1, 2))
    safe = (dist > 0.26) & g.active
    # Reject segments without enough time for both half-second ramps by
    # requiring a full smoothed envelope below. No per-clip duration cutoff.
    if not safe.any():
        return False
    g.active = safe
    g.alpha *= quintic(distance_transform_edt(np.r_[False, safe, False])[1:-1] * g.dt / 0.50)
    if g.alpha.max() < 1.0 - 1.0e-8:
        return False
    g.f = slice(max(0, np.flatnonzero(safe)[0] - 1), min(g.c.t, np.flatnonzero(safe)[-1] + 2))
    return True


def geometric_safety(g):
    from scipy.spatial import cKDTree

    c = g.c
    xyz = g.d.src["object_vertices"] * F * g.d.scale
    z = g.d.z["objects"]
    object_rotation = mat(z[:, 3:7])
    o = z[:, :3] * 0.01
    tree = cKDTree(xyz)
    target = []
    # Samples nearest the knee include both the moving thigh and the
    # shank. Keep the projected motion on the exterior of the scanned prop.
    for j, a in enumerate(g.knee):
        for b, v in [(g.ankle[j], 0.0), (g.ankle[j], 0.18), (g.hip[j], 0.23), (g.hip[j], 0.47)]:
            x = c.orig[:, a] * (1.0 - v) + c.orig[:, b] * v
            local = mv(tr(object_rotation), x - o)
            d, k = tree.query(local)
            ext = unit(local - xyz[k])
            blend = unit(ext + unit(local - xyz.mean(0)) * 0.4)
            n = mv(object_rotation, blend)
            desired = np.maximum(0.0, 0.113 - d)
            target.append((a, b, v, x, n, desired, d))
    return target


def add_safety(c, g, target, add, it):
    for a, b, v, x, n, desired, d in target:
        y = c.P[:, a] * (1.0 - v) + c.P[:, b] * v
        J = c.jac(a, c.P[:, a]) * (1.0 - v) + c.jac(b, c.P[:, b]) * v
        e = np.maximum(0.0, (desired + 0.008) * g.alpha - ((y - x) * n).sum(1))
        m = (d < 0.20) & (e > 0.0)
        add((n[:, None] @ J) * m[:, None, None], (e * m)[:, None], min(35.0, 6.0 * 1.1**it))
    for a, b in [(g.knee[0], g.knee[1]), (g.knee[1], g.hip[0]), (g.knee[0], g.hip[1])]:
        d = c.P[:, a] - c.P[:, b]
        J = c.jac(a, c.P[:, a]) - c.jac(b, c.P[:, b])
        e = np.maximum(
            0.0, np.minimum(norm(c.orig[:, a] - c.orig[:, b]) + 0.04 * g.alpha, 0.216) - norm(d)
        )
        add(
            (unit(d)[:, None] @ J) * (e > 0.0)[:, None, None], e[:, None], min(40.0, 5.0 * 1.12**it)
        )


def constrained_walk(g, extension=1.0, iterations=52, freeze_yaw=False):
    target_geo = geometric_safety(g)
    c = g.c
    f = g.f
    w = g.alpha[:, None]
    flexion = np.maximum(0.25, g.src + 0.12)
    # When knees pass close together the support leg has little room to
    # extend without sweeping through the other thigh. Taper the requested
    # extension continuously over the knee clearance band (metres).
    gap = norm(c.orig[:, g.knee[0]] - c.orig[:, g.knee[1]])
    clearance = 0.45 + 0.55 * quintic((gap - 0.13) / 0.095)
    target = (
        c.q0[:, g.kcol] - np.maximum(0.0, g.original - flexion) * w * extension * clearance[:, None]
    )
    target = np.minimum(c.q0[:, g.kcol], np.maximum(0.14, target))
    reg = np.ones(c.d) * 0.18
    reg[:3] = [0.86, 0.86, 0.34]
    reg[3:6] = 0.51
    reg[6 + g.kcol] = 0.0
    low = np.minimum(c.q0, c.lim[:, 0])
    high = np.maximum(c.q0, c.lim[:, 1])
    low[:, g.kcol] = np.minimum(c.q0[:, g.kcol], 0.115)
    waist = np.flatnonzero(c.mask[g.torso, 6:, 0])
    # Keep the load-bearing waist hinges fixed. Let the axial rotation
    # participate over a small range, retaining its original joint limits.
    yaw = waist[0]
    low[:, waist[1:]] = high[:, waist[1:]] = c.q0[:, waist[1:]]
    low[:, yaw] = np.maximum(low[:, yaw], c.q0[:, yaw] - 0.16)
    high[:, yaw] = np.minimum(high[:, yaw], c.q0[:, yaw] + 0.16)
    if freeze_yaw:
        low[:, yaw] = high[:, yaw] = c.q0[:, yaw]
    for side in sup.SIDES:
        i = c.bybone[c.ix[side + "_hip_roll_link"]]
        j = c.bybone[c.ix[side + "_hip_pitch_link"]]
        # At the roll stop, additional pitch rotates the hip shell through
        # the pelvis. Limit flexion to the measured value in this region.
        atstop = np.minimum(c.q0[:, i] - c.lim[i, 0], c.lim[i, 1] - c.q0[:, i]) < np.radians(1.5)
        low[atstop, j] = c.q0[atstop, j]
        low[:, i] = np.maximum(low[:, i], np.minimum(c.q0[:, i], -0.33))
        high[:, i] = np.minimum(high[:, i], np.maximum(c.q0[:, i], 0.33))
    amount = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
    spine = unit(unit(amount) * (1.0 - w) + g.source_axis * w)
    for it in range(iterations):
        c.fk()
        jac = []
        rhs = []

        def add(J, v, k):
            jac.append(J[f] * k)
            rhs.append(v[f] * k)

        hold = min(4000.0, 16.0 * 1.23 ** max(0, it - 7))
        for b in g.fixed:
            add(c.jac(b, c.P[:, b]), c.orig[:, b] - c.P[:, b], hold)
            add(tr(c.X * c.mask[b]), log(c.rot[:, b] @ tr(c.R[:, b])), hold * 0.24)
        add(np.broadcast_to(np.eye(c.d)[6 + g.kcol], (c.t, 2, c.d)), target - c.q[:, g.kcol], 1.95)
        spinevec = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
        spineJ = (
            sum(c.jac(a, c.P[:, a]) - c.jac(b, c.P[:, b]) for a, b in zip(g.shoulder, g.hip)) * 0.5
        )
        add(spineJ, norm(spinevec)[:, None] * spine - spinevec, 4.1)
        length = norm(spinevec)
        direction = unit(spinevec)
        axial = np.array([0.0, 0.0, 1.0])
        # Guard against trading a squat for a large torso tilt. Constrain
        # the geodesic angle to vertical only outside a source-relative cone.
        angle = np.arccos(direction[:, 2].clip(-1.0, 1.0))
        allowed = np.deg2rad(np.maximum(angles(g.source_axis) + 15.0, 25.0))
        up = unit(axial - direction * direction[:, 2:3])
        add(
            (up[:, None] @ spineJ) * (angle > allowed)[:, None, None],
            (length * np.maximum(0.0, angle - allowed))[:, None],
            13.0,
        )
        ref = unit(amount)
        before = np.arccos((ref * g.source_axis).sum(1).clip(-1.0, 1.0))
        allowed = np.maximum(np.radians(10.0), before + np.radians(2.0))
        angle = np.arccos((direction * g.source_axis).sum(1).clip(-1.0, 1.0))
        inward = unit(g.source_axis - (direction * g.source_axis).sum(1)[:, None] * direction)
        add(
            (inward[:, None] @ spineJ) * (angle > allowed)[:, None, None],
            (length * np.maximum(0.0, angle - allowed))[:, None],
            16.0,
        )
        add_safety(c, g, target_geo, add, it)
        com, J = center(g)
        add(J[:, :2], g.detail["com_cm"][:, :2] * 0.01 - com[:, :2], 2.75)
        a = g.support[:, :, :2]
        b = g.support[:, :, 2]
        error = mv(a, com[:, :2]) + b + 0.014
        add(
            (a @ J[:, :2]) * (error > 0.0)[:, :, None],
            -np.maximum(0.0, error),
            min(42.0, 6.0 * 1.1**it),
        )
        J = np.concatenate(jac, axis=1)
        e = np.concatenate(rhs, axis=1)
        delta = np.column_stack([c.p - g.p0, log(c.rootR @ tr(g.r0)), c.q - c.q0])[f]
        H = tr(J) @ J + np.eye(c.d) * (reg**2 + 0.005)
        G = mv(tr(J), e) - delta * reg**2
        fixed = ~g.active[f]
        H[fixed] += np.eye(c.d) * 1.0e6
        G[fixed] = 0.0
        box = np.ones((len(H), 6)) * 10.0
        lo = np.column_stack([-box, low[f] - c.q[f]])
        hi = np.column_stack([box, high[f] - c.q[f]])
        # Smooth the correction over time, preserving unedited endpoints.
        trace = np.tile(np.diag([3.0, 3.0, 3.0, 0.9, 0.9, 0.9])[:, :], (len(H), 1, 1))
        D = np.zeros((len(H), 6, c.d))
        D[:, :, :6] = trace
        qpath = delta + 0.25 * np.column_stack([np.zeros((c.t, 6)), c.q0])[f]
        if it >= iterations - 8:
            # Finish with a pure endpoint projection and no posture bias.
            end = 6 * len(g.fixed)
            G = mv(tr(J[:, :end]), e[:, :end])
            H = tr(J[:, :end]) @ J[:, :end] + np.eye(c.d) * 0.001
            x = sup.coupled(
                H,
                G,
                np.zeros_like(delta),
                D,
                np.zeros_like(delta[:, :6]),
                np.zeros(len(H) - 1),
                lo,
                hi,
                0.002,
            )
        else:
            # Match the stronger knee objective with a stronger velocity
            # penalty to avoid trading extension for wrist or hip jumps.
            x = sup.coupled(
                H, G, qpath, D, mv(trace, delta[:, :6]), np.ones(len(H) - 1) * 1.9, lo, hi, 85.0
            )
        x[fixed] = 0.0
        x *= np.minimum(
            (0.95 if it >= iterations - 8 else 0.46), 0.105 / np.abs(x).max(1).clip(1.0e-8)
        )[:, None]
        c.p[f] += x[:, :3]
        c.rootR[f] = exp(x[:, 3:6]) @ c.rootR[f]
        c.q[f] += x[:, 6:]
    out = c.export(g.d.z)
    for k in ("world", "qpos"):
        out[k][~g.active] = g.d.z[k][~g.active]
    return out


@njit(cache=True)
def hier(tri):
    m = len(tri)
    ids = np.arange(m)
    centers = np.zeros((m, 3))
    for i in range(m):
        for j in range(3):
            for k in range(3):
                centers[i, k] += tri[i, j, k] / 3.0
    boxes = np.zeros((2 * m, 6))
    meta = np.zeros((2 * m, 3), np.int64)
    meta[0, 1] = m
    current = 0
    count = 1
    while current < count:
        i = current
        current += 1
        start, end = meta[i, 0], meta[i, 1]
        axis = 0
        longest = 0.0
        for k in range(3):
            lo = 1.0e10
            hi = -1.0e10
            for p in range(start, end):
                for j in range(3):
                    v = tri[ids[p], j, k]
                    lo = min(lo, v)
                    hi = max(hi, v)
            boxes[i, k] = (hi + lo) * 0.5
            boxes[i, k + 3] = (hi - lo) * 0.5
            if hi - lo > longest:
                longest = hi - lo
                axis = k
        if end - start > 5:
            x = ids[start:end].copy()
            ids[start:end] = x[np.argsort(centers[x, axis])]
            c = (start + end) // 2
            meta[i, 2] = count
            meta[count, 0] = start
            meta[count, 1] = c
            meta[count + 1, 0] = c
            meta[count + 1, 1] = end
            count += 2
    return tri[ids], boxes[:count].copy(), meta[:count].copy()


@njit(cache=True, inline="always")
def transverse(a, b):
    x = b[1, 0] - b[0, 0]
    y = b[1, 1] - b[0, 1]
    z = b[1, 2] - b[0, 2]
    edge_x = b[2, 0] - b[0, 0]
    m = b[2, 1] - b[0, 1]
    n = b[2, 2] - b[0, 2]
    for i in range(3):
        j = (i + 1) % 3
        u = a[j, 0] - a[i, 0]
        v = a[j, 1] - a[i, 1]
        w = a[j, 2] - a[i, 2]
        tx = a[i, 0] - b[0, 0]
        ty = a[i, 1] - b[0, 1]
        tz = a[i, 2] - b[0, 2]
        hx = v * n - w * m
        hy = w * edge_x - u * n
        hz = u * m - v * edge_x
        det = x * hx + y * hy + z * hz
        if abs(det) < 1.0e-18:
            continue
        U = (tx * hx + ty * hy + tz * hz) / det
        if U <= 1.0e-7 or U >= 1.0 - 1.0e-7:
            continue
        qx = ty * z - tz * y
        qy = tz * x - tx * z
        qz = tx * y - ty * x
        V = (u * qx + v * qy + w * qz) / det
        if V <= 1.0e-7 or V + U >= 1.0 - 1.0e-7:
            continue
        t = (edge_x * qx + m * qy + n * qz) / det
        if t > 1.0e-7 and t < 1.0 - 1.0e-7:
            return True
    return False


@njit(cache=True)
def intersects(A, B, R, t):
    at, ab, ai = A
    bt, bb, bi = B
    N = len(R)
    answers = np.zeros(N, np.bool_)
    todo = np.zeros((128, 2), np.int64)
    q = np.zeros((3, 3))
    for f in range(N):
        top = 1
        todo[0, 0] = 0
        todo[0, 1] = 0
        while top and not answers[f]:
            top -= 1
            i = todo[top, 0]
            j = todo[top, 1]
            skip = False
            for h in range(3):
                x = t[f, h] - ab[i, h]
                r = ab[i, 3 + h]
                for v in range(3):
                    x += R[f, h, v] * bb[j, v]
                    r += abs(R[f, h, v]) * bb[j, 3 + v]
                if abs(x) > r + 1.0e-11:
                    skip = True
                    break
            if skip:
                continue
            a = ai[i, 2]
            b = bi[j, 2]
            if not a and not b:
                for y in range(bi[j, 0], bi[j, 1]):
                    if answers[f]:
                        break
                    for k in range(3):
                        for h in range(3):
                            q[k, h] = t[f, h]
                            for axis in range(3):
                                q[k, h] += R[f, h, axis] * bt[y, k, axis]
                    for x in range(ai[i, 0], ai[i, 1]):
                        if transverse(at[x], q) or transverse(q, at[x]):
                            answers[f] = True
                            break
                continue
            if a and (not b or ai[i, 1] - ai[i, 0] >= bi[j, 1] - bi[j, 0]):
                todo[top, 0] = a
                todo[top, 1] = j
                todo[top + 1, 0] = a + 1
                todo[top + 1, 1] = j
            else:
                todo[top, 0] = i
                todo[top, 1] = b
                todo[top + 1, 0] = i
                todo[top + 1, 1] = b + 1
            top += 2
    return answers


@lru_cache(maxsize=96)
def stl(filename):
    path = Path(filename)
    kind = np.dtype([("n", "<f4", 3), ("tri", "<f4", (3, 3)), ("attribute", "u2")])
    if path.suffix.lower() == ".stl" and (path.stat().st_size - 84) % 50 == 0:
        return np.fromfile(path, dtype=kind, offset=84)["tri"].astype(float)
    import trimesh

    triangles = np.array(trimesh.load_mesh(path, process=False).triangles, float)
    if path.suffix.lower() == ".dae":
        unit = ElementTree.parse(path).find("./{*}asset/{*}unit")
        factor = float(unit.get("meter", "1")) if unit is not None else 1.0
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid COLLADA length unit")
        # Trimesh returns the original COLLADA file coordinates.
        triangles = triangles * factor
    return triangles


def visuals(rig, names):
    return _visuals(rig.urdf, names)


@lru_cache(maxsize=4)
def _visuals(path, names):
    tree = ElementTree.parse(path)
    links = {}
    for node in tree.findall("link"):
        name = node.get("name")
        if name not in names:
            continue
        i = names.index(name)
        shapes = []
        for row in node.findall("visual"):
            geom = row.find("geometry/mesh")
            if geom is None:
                sphere = row.find("geometry/sphere")
                if sphere is None:
                    raise ValueError(row.find("geometry")[0].tag)
                import trimesh

                shapes.append(
                    np.asarray(
                        trimesh.creation.icosphere(
                            subdivisions=2, radius=float(sphere.get("radius"))
                        ).triangles
                    )
                    + bal.vector(row.find("origin"), "xyz")
                )
                continue
            fn = geom.get("filename")
            if fn.startswith("package://"):
                fn = "../meshes/" + fn.split("/")[-1]
            A = stl((path.parent / fn).resolve())
            scale = np.fromstring(geom.get("scale", "1 1 1"), sep=" ")
            origin = row.find("origin")
            R = Rotation.from_euler("xyz", bal.vector(origin, "rpy")).as_matrix()
            shapes.append((A * scale) @ R.T + bal.vector(origin, "xyz"))
        if shapes:
            links[i] = hier(np.ascontiguousarray(np.concatenate(shapes)))
    return links


def intervals(v):
    return np.flatnonzero(np.diff(np.r_[0, v, 0].astype(int))).reshape(-1, 2).tolist()


def audit_collision(g, z, changed_only=False):
    d = g.d
    c = g.c
    A = visuals(d.rig, tuple(c.names)).copy()
    obj = len(c.names)
    A[obj] = hier(np.ascontiguousarray(d.src["object_vertices"][d.src["object_faces"]] * d.scale))
    names = list(map(str, c.names)) + ["object"]
    base = np.stack([c.axis[n] for n in c.names])
    poses = np.concatenate([x["world"] for x in (d.z, z)])
    props = np.concatenate([x["objects"] for x in (d.z, z)])
    P = np.concatenate([poses[:, :, :3], props[:, None, :3]], axis=1) * 0.01
    R = np.concatenate([mat(poses[:, :, 3:7]) @ base, mat(props[:, None, 3:7]) * F], axis=1)
    np.testing.assert_allclose(poses[:, :, 7:10], 1.0, atol=1.0e-6)
    assert len(P) == 2 * c.t

    def broad(i):
        x = A[i][1][0]
        return P[:, i] + mv(R[:, i], x[:3]), mv(np.abs(R[:, i]), x[3:])

    bounds = {i: broad(i) for i in A}
    counts = {}
    narrow = 0
    for i in A:
        for j in A:
            if i >= j:
                continue
            if j != obj:
                # Exclude rigid clusters, neighbors separated by one joint,
                # and within-hand articulation inherited verbatim.
                if np.count_nonzero(c.mask[i] != c.mask[j]) <= 1:
                    continue
            p, a = bounds[i]
            q, b = bounds[j]
            near = (np.abs(p - q) <= a + b + 1.0e-10).all(1)
            if changed_only:
                near &= np.tile(g.active, 2)
            if not near.any():
                continue
            narrow += int(near.sum())
            rel = tr(R[near, i]) @ R[near, j]
            offset = mv(tr(R[near, i]), P[near, j] - P[near, i])
            hit = np.zeros(len(P), bool)
            hit[near] = intersects(A[i], A[j], rel, offset)
            if not hit.any():
                continue
            before, after = hit.reshape(2, -1)
            counts[names[i] + " / " + names[j]] = dict(
                old=int(before.sum()),
                new=int(after.sum()),
                introduced=intervals(after & ~before),
                removed=intervals(before & ~after),
                after=intervals(after),
            )
    return dict(
        links=len(A) - 1,
        triangles=sum(len(v[0]) for v in A.values()),
        pair_frames=narrow,
        hits=counts,
    )


def improve(z, source, model, rig, scale):
    d = NS(z=z, src=source, m=model, rig=rig, scale=scale)
    g = setup_walk(d)
    if g is None or not eligible(g):
        return z, {"status": "unchanged"}
    if any(n not in g.c.axis for n in g.c.names):
        return z, {"status": "missing visual calibration"}
    out = constrained_walk(g)
    probe = int(np.argmax(g.alpha * (g.original - g.src).mean(1)))
    row = audit(g, out, probe)
    for phase in ("original", "corrected"):
        for field in ("walking_peak", "walking_p95"):
            if not np.isfinite(row[phase][field]):
                row[phase][field] = None
                row["rejected"].append("missing support")
    if not row["rejected"]:
        row["crossing"] = audit_collision(g, out, True)
        if any(pair["introduced"] for pair in row["crossing"]["hits"].values()):
            row["rejected"].append("new triangle crossing")
    row["status"] = "rejected" if row["rejected"] else "accepted"
    return (z if row["rejected"] else out), row
