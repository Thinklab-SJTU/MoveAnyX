"""Recover source heading and posture after the last observed contact.

All lengths in metres, all rotations in UE axes. The solver never edits the
object or an interaction sample. The lower-body constraints keep each input
foot transform, including swings and previously corrected stance positions.
"""

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from . import gait, posture
from .articulation import band_step, blocks, differences
from .box_posture import _bounded
from .gait import NS, F, exp, log, mat, mv, norm, quintic, sup, tr, unit
from .stride_relief import Shells


def frame(y, z):
    # The target's sagittal, right and upward axes form a proper UE basis.
    y = unit(y)
    x = unit(np.cross(y, z))
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def direction(a, b):
    return np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1.0, 1.0))


def source_body(z, source):
    names = list(source["joint_names"])
    object_rotation = mat(z["objects"][:, 3:7])
    R = mat(source["object_quat_xyzw"])
    # Cancel any display translation. Retain rotations into the target scene.
    basis = (object_rotation * F) @ tr(R)

    def pair(tag):
        keys = [names.index(side + tag) for side in ("Left", "Right")]
        return source["positions"][:, keys] @ tr(basis)

    h, k, a, s, e, w = map(pair, ("UpLeg", "Leg", "Foot", "Arm", "ForeArm", "Hand"))
    axis = unit(s.mean(1) - h.mean(1))
    lateral = unit(s[:, 1] - s[:, 0])
    return NS(hip=h, knee=k, ankle=a, shoulder=s, elbow=e, wrist=w, axis=axis, lateral=lateral)


def crop(z, a):
    # Slice only per-frame fields used by the chain and physical audit.
    keys = (
        "world",
        "qpos",
        "objects",
        "finger_angles",
        "source_frames",
        "blend_frames",
        "blend_alpha",
    )
    return {k: (v[a:] if k in keys else v) for k, v in z.items()}


def observed(P, hip, shoulder):
    s = P[:, shoulder]
    return unit(s.mean(1) - P[:, hip].mean(1)), unit(s[:, 1] - s[:, 0])


def errors(P, hip, shoulder, ref):
    axis, lateral = observed(P, hip, shoulder)
    return np.degrees(np.column_stack([direction(axis, ref.axis), direction(lateral, ref.lateral)]))


def attach_support(g):
    c = g.c
    d = g.d
    area = gait.bal.footprint(d.z, d.m)
    _, detail = gait.bal.measure(d.rig, d.z, d.m, True)
    g.before = detail["distance_cm"]
    planes = []
    for f in range(c.t):
        xy = np.vstack([a[f, a[f, :, 2] <= 2.0, :2] for a in area]) * 0.01
        if len(xy) < 3:
            return False
        try:
            planes.append(ConvexHull(xy).equations)
        except QhullError:
            return False
    g.support = np.zeros((c.t, max(map(len, planes)), 3))
    g.support[:, :, 2] = -10.0
    for f, line in enumerate(planes):
        g.support[f, : len(line)] = line
    ids, weights, local, _ = gait.bal.inertia(d.rig, tuple(c.names))
    g.ids = ids
    g.weights = weights / weights.sum()
    g.local = np.stack([c.axis[c.names[i]] @ v for i, v in zip(ids, local)]) * 0.01
    g.bodies = c.mask[ids, :, 0].T * g.weights[None, :]
    g.com_bias = np.zeros(3)
    g.com_bias = detail["com_cm"] * 0.01 - gait.center(g)[0]
    return np.isfinite(g.before).all()


def prepare(z, source, flags, scale, rig):
    contact = np.flatnonzero(np.any(flags, axis=1))
    if not len(contact):
        return None
    dt = float(np.median(np.diff(source["time_seconds"])))
    # Preserve the final grasp and the first instant of separation.
    start = int(contact[-1]) + 1
    n = len(flags) - start
    if n * dt < 0.55:
        return None
    packet = crop(z, start)
    ref = source_body(z, source)
    ref = NS(**{k: v[start:] for k, v in vars(ref).items()})
    idx = {str(name).lower(): i for i, name in enumerate(z["names"])}

    def pair(tag):
        return [idx[side + "_" + tag + "_link"] for side in sup.SIDES]

    hip, knee, shoulder, elbow, wrist = map(
        pair, ("hip_pitch", "knee", "shoulder_pitch", "elbow", "wrist_yaw")
    )
    prior = errors(packet["world"][:, :, :3], hip, shoulder, ref)
    severe = np.any(prior > np.array([30.0, 55.0]), axis=1)
    if max((b - a for a, b in gait.intervals(severe)), default=0) * dt < 0.25:
        return None
    path = rig.urdf
    m = sup.with_urdf_leg_limits(packet, rig.body, path)
    m = posture.complete(packet, m, rig.binding, path)
    c = gait.chain(packet, m)
    c.fk()
    feet = [sup.foot(packet, m, side)[0] for side in sup.SIDES]
    torso = c.par[shoulder[0]]
    assert c.par[shoulder[1]] == torso
    d = NS(z=packet, src=source, scale=scale, rig=rig, m=m)
    g = NS(
        c=c,
        d=d,
        ref=ref,
        start=start,
        dt=dt,
        prior=prior,
        feet=feet,
        hip=hip,
        knee=knee,
        shoulder=shoulder,
        elbow=elbow,
        wrist=wrist,
        torso=torso,
        root0=c.rootR.copy(),
        p0=c.p.copy(),
    )
    # Cache reference intersections over the whole suffix, including samples
    # that could be protected by a later conservative release time.
    g.movable = np.ones(c.t, bool)
    g.static = set()
    timing(g, 0.08)
    return g


def timing(g, lead):
    g.phase = np.maximum(0.0, np.arange(g.c.t) * g.dt - lead)
    g.phase[g.phase < 1.0e-7] = 0.0
    g.blend = quintic(g.phase / 0.95)
    g.active = g.blend > 0.0
    g.planes = []


def aims(g):
    c = g.c
    r = g.ref
    a = g.blend[:, None]
    up = np.array([0.0, 0.0, 1.0])
    target = frame(r.lateral, r.axis)
    pelvis = frame(r.hip[:, 1] - r.hip[:, 0], 0.45 * r.axis + 0.55 * up)

    def turn(b, end):
        begin = c.rot[:, b] @ c.bind(b)
        # Follow a continuous branch even during a half-turn.
        q = c.quat(end @ tr(begin))
        if q[0, 3] < 0.0:
            q = -q
        angle = 2.0 * np.arctan2(norm(q[:, :3]), q[:, 3])
        return exp(a * angle[:, None] * unit(q[:, :3])) @ begin

    g.orient = [(g.torso, turn(g.torso, target), 1.0), (c.root, turn(c.root, pelvis), 0.45)]
    length = norm(c.orig[:, g.hip] - c.orig[:, g.knee]) + norm(
        c.orig[:, g.knee] - c.orig[:, g.feet]
    )
    source = norm(r.hip - r.knee) + norm(r.knee - r.ankle)
    ratio = np.median(length / source)
    target_h = c.orig[:, g.feet].mean(1) + ratio * (r.hip - r.ankle).mean(1)
    g.hip_target = (1.0 - a) * c.orig[:, g.hip].mean(1) + a * target_h
    g.segments = []
    for j in range(2):
        for i, k, begin, end, weight in [
            (g.shoulder[j], g.elbow[j], r.shoulder, r.elbow, 0.43),
            (g.elbow[j], g.wrist[j], r.elbow, r.wrist, 0.31),
        ]:
            x = c.orig[:, k] - c.orig[:, i]
            des = unit(end[:, j] - begin[:, j])
            # Keep gestures relative to the returning chest orientation.
            des = mv(g.orient[0][1] @ tr(target), des)
            g.segments.append((i, k, (1.0 - a) * x + a * norm(x)[:, None] * des, weight))
    reg = np.full(c.n, 0.042)
    arm = c.mask[g.wrist, 6:, 0].sum(0) == 1
    reg[arm] = 0.032
    g.reg = reg
    g.preferred = c.q0 * (1.0 - a * np.where(arm, 0.65, 0.35))
    g.low = np.minimum(c.q0, c.lim[:, 0])
    g.high = np.maximum(c.q0, c.lim[:, 1])
    width = norm(c.orig[:, g.shoulder[0]] - c.orig[:, g.shoulder[1]])
    g.side = []
    for i in range(2):
        sign = 2 * i - 1
        right = (c.rot[:, g.torso] @ c.bind(g.torso))[:, :, 1] * sign
        outward = 0.5 * width
        for bone, limit, fraction, u, v, b in [
            (g.elbow[i], 0.92, 0.48, r.shoulder, r.elbow, g.shoulder[i]),
            (g.wrist[i], 1.22, 0.57, r.elbow, r.wrist, g.elbow[i]),
        ]:
            pre = ((c.orig[:, bone] - c.orig[:, g.torso]) * right).sum(1)
            blend = quintic(g.phase / fraction)
            outward += (
                sign
                * (unit(v[:, i] - u[:, i]) * r.lateral).sum(1)
                * norm(c.orig[:, bone] - c.orig[:, b])
            )
            minimum = np.minimum(width * limit, outward)
            distance = (1.0 - blend) * pre + blend * minimum
            g.side.append((bone, sign, distance))
        cols = [c.bybone[b] for b in (g.wrist[i], c.par[g.wrist[i]], c.par[c.par[g.wrist[i]]])]
        fade = quintic(g.phase / 0.48)
        g.preferred[:, cols] = c.q0[:, cols] * (1.0 - fade[:, None])
        g.reg[cols] = 0.38


def temporal(g, weights):
    # Penalize velocity and curvature of actual motions. A matrix embedding
    # of the pelvis avoids angle-wrap discontinuities at the +/- pi seam.
    c = g.c
    y = np.column_stack((c.p * 1.8, tr(c.rootR).reshape(c.t, 9) * 0.28, c.q * 0.19))
    J = np.zeros((c.t, c.d + 6, c.d))
    J[:, :3, :3] = np.eye(3) * 1.8
    J[:, 3:12, 3:6] = (
        tr(np.cross(np.eye(3)[None, :, None], tr(c.rootR)[:, None]).reshape(c.t, 3, 9)) * 0.28
    )
    J[:, 12:, 6:] = np.eye(c.n) * 0.19
    x = [y]
    A = [J]
    for b in [*g.wrist, g.torso]:
        x += [c.P[:, b] * 1.3, tr(c.R[:, b]).reshape(c.t, 9) * 0.17]
        angular = np.cross((c.X * c.mask[b])[:, :, None], tr(c.R[:, b])[:, None])
        A += [c.jac(b, c.P[:, b]) * 1.3, tr(angular.reshape(c.t, c.d, 9)) * 0.17]
    return blocks(np.column_stack(x), np.concatenate(A, axis=1), weights)


def locks(g):
    c = g.c
    J = []
    e = []
    for b in g.feet:
        J += [c.jac(b, c.P[:, b]), 0.25 * tr(c.X * c.mask[b])]
        e += [c.orig[:, b] - c.P[:, b], 0.25 * log(c.rot[:, b] @ tr(c.R[:, b]))]
    return np.concatenate(J, axis=1), np.column_stack(e)


def bounds(g):
    c = g.c
    lo = np.column_stack((np.full((c.t, 6), -1.0), g.low - c.q))
    hi = np.column_stack((np.full((c.t, 6), 1.0), g.high - c.q))
    delta = np.column_stack((c.p - g.p0, log(c.rootR @ tr(g.root0)), c.q - c.q0))
    band = quintic(g.phase / 0.46)[:, None] * np.r_[[0.27] * 3, [1.65] * 3, [4.5] * c.n]
    lo = np.maximum(lo, -band - delta)
    hi = np.minimum(hi, band - delta)
    lo[~g.active] = hi[~g.active] = 0.0
    return lo, hi


def apply(c, x):
    c.p += x[:, :3]
    c.rootR = exp(x[:, 3:6]) @ c.rootR
    c.q += x[:, 6:]
    c.fk()


def reset(g):
    c = g.c
    c.rootR = g.root0.copy()
    c.q = c.q0.copy()
    c.p = g.p0.copy()
    c.fk()


def collision_planes(g, u, hits):
    """Separating planes inferred directly from the intersecting visual links.

    Group distal fingers sharing a wrist when choosing an escape direction,
    so the same hand is not pushed to opposing sides of a narrow obstacle.
    These coarse directions guide the solve; only the exact meshes can pass.
    """
    c = g.c
    geo = g.geo
    R, P, _ = geo.transform(u)
    count = 144
    ix = np.arange(count)
    z = (ix + 0.5) * (2.0 / count) - 1.0
    a = ix * np.pi * (3.0 - np.sqrt(5.0))
    r = np.sqrt(1.0 - z * z)
    dirs = np.column_stack((np.cos(a) * r, np.sin(a) * r, z))
    groups = {}

    def cluster(i):
        if i == geo.obj:
            return i
        for h in g.wrist:
            if c.mask[i, 6 + c.bybone[h], 0]:
                return h
        return i

    for (i, j), m in hits.items():
        for f in np.flatnonzero(m):
            groups.setdefault((cluster(i), cluster(j), f), []).append((i, j))
    rows = []
    for (_, _, f), pairs in groups.items():

        def cloud(keys):
            indices = []
            points = []
            for k in sorted(set(keys)):
                x = geo.samples_on(k) @ R[f, k].T + P[f, k]
                points.append(x)
                indices.append(np.full(len(x), k))
            return np.concatenate(indices), np.vstack(points)

        first_ids, X = cloud(i for i, j in pairs)
        J, Y = cloud(j for i, j in pairs)
        scores = (X @ dirs.T).min(0) - (Y @ dirs.T).max(0)
        n = dirs[scores.argmax()]
        ai = (X @ n).argmin()
        bj = (Y @ n).argmax()
        i, j = first_ids[ai], J[bj]
        x = c.R[f, i].T @ (X[ai] - c.P[f, i])
        y = Y[bj] if j == geo.obj else c.R[f, j].T @ (Y[bj] - c.P[f, j])
        rows.append((f, i, j, n, x, y))
    g.planes.append(tuple(map(np.asarray, zip(*rows))))


def repel(g, H, b, strength):
    if not g.planes:
        return
    c = g.c
    f, i, j, n, x, y = (np.concatenate(a) for a in zip(*g.planes))

    def point(k, r):
        on = k != g.geo.obj
        k = np.where(on, k, 0)
        p = np.where(on[:, None], c.P[f, k] + mv(c.R[f, k], r), r)
        lever = np.cross(p[:, None] - c.C[f], n[:, None])
        J = ((c.X[f] * c.mask[k]) * lever).sum(2)
        J[:, :3] = n
        return p, J * on[:, None]

    X, A = point(i, x)
    Y, B = point(j, y)
    e = 0.012 - ((X - Y) * n).sum(1)
    live = e > 0.0
    J = (A - B)[live]
    np.add.at(H, f[live], strength * J[:, :, None] * J[:, None])
    np.add.at(b, f[live], strength * J * e[live, None])


def fit(g, iterations=48):
    c = g.c
    eye = np.eye(c.d)
    weights = differences(c.t, [0.0, 1.2, 25.0])
    for it in range(iterations):
        H, b = temporal(g, weights)

        def add(J, e, w):
            H[0][:] += tr(J) @ J * w
            b[:] += mv(tr(J), e) * w

        H[0] += 0.0005 * eye
        add(eye[6:][None] * g.reg[:, None], g.reg * (g.preferred - c.q), 1.0)
        for bone, aim, w in g.orient:
            R = c.R[:, bone] @ c.bind(bone)
            add(tr(c.X * c.mask[bone]), log(aim @ tr(R)), w * w)
        J = sum(c.jac(bone, c.P[:, bone]) for bone in g.hip) * 0.5
        add(J, g.hip_target - c.P[:, g.hip].mean(1), 1.5)
        for i, k, goal, w in g.segments:
            x = c.P[:, k] - c.P[:, i]
            add(c.jac(k, c.P[:, k]) - c.jac(i, c.P[:, i]), goal - x, (w / np.median(norm(x))) ** 2)
        for bone, sign, limit in g.side:
            right = (c.R[:, g.torso] @ c.bind(g.torso))[:, :, 1] * sign
            x = c.P[:, bone]
            gap = limit - ((x - c.P[:, g.torso]) * right).sum(1)
            J = right[:, None] @ (c.jac(bone, x) - c.jac(g.torso, x))
            add(J * (gap > 0.0)[:, None, None], gap[:, None].clip(0.0), 36.0)
        com, J = gait.center(g)
        A = g.support[:, :, :2]
        err = mv(A, com[:, :2]) + g.support[:, :, 2] + 0.009
        add((A @ J[:, :2]) * (err > 0.0)[:, :, None], -err.clip(0.0), min(500.0, 4.0 * 1.18**it))
        add(*locks(g), min(1.0e6, 25.0 * 1.42**it))
        repel(g, H[0], b, min(3000.0, 10.0 * 1.5**it))
        dx = band_step(H, b, *bounds(g))
        dx *= np.minimum(0.76, 0.16 / np.max(np.abs(dx), axis=1, keepdims=True).clip(1.0e-9))
        apply(c, dx)
    for _ in range(10):
        J, e = locks(g)
        if np.abs(e).max() < 1.0e-8:
            break
        dx = _bounded(tr(J) @ J + eye * 1.0e-6, mv(tr(J), e), *bounds(g))
        apply(c, dx)
    result = c.export(g.d.z)
    for k in ("world", "qpos"):
        result[k][~g.active] = g.d.z[k][~g.active]
        # Keep quaternion signs continuous through the splice.
        first = np.flatnonzero(g.active)[0]
        q = result[k][first - 1 :, ..., 3:7]
        align = np.where((q[:-1] * q[1:]).sum(-1, keepdims=True) < 0.0, -1.0, 1.0)
        q[1:] *= np.cumprod(align, axis=0)
    return result


def measures(g, u, margins):
    W = u["world"]
    P = W[:, :, :3] * 0.01
    R = mat(W[:, :, 3:7])
    q = u["qpos"][:, 7:].astype(float)
    f = g.active
    drift = errors(P, g.hip, g.shoulder, g.ref)
    tilt = gait.angles(P[:, g.shoulder].mean(1) - P[:, g.hip].mean(1))
    linear = norm(np.diff(P, axis=0))
    angular = norm(log(R[1:] @ tr(R[:-1])))
    return dict(
        axis_deg=float(drift[f, 0].mean()),
        shoulder_deg=float(drift[f, 1].mean()),
        end_tilt_deg=float(tilt[-1]),
        peak_tilt_deg=float(tilt[f].max()),
        outside_5cm=int((margins[f] > 5.0).sum()),
        outside=int((margins[f] > 0.0).sum()),
        support_peak_cm=float(margins[f].max()),
        joint_step_deg=float(np.degrees(abs(np.diff(q, axis=0))[f[1:]].max())),
        world_step_deg=float(np.degrees(angular[f[1:]].max())),
        translation_cm=float(100.0 * linear[f[1:]].max()),
    )


def validate(g, u):
    c = g.c
    _, detail = gait.bal.measure(g.d.rig, u, g.d.m, True)
    if not np.isfinite(detail["distance_cm"]).all():
        return dict(rejected=["support footprint"])
    old = measures(g, g.d.z, g.before)
    new = measures(g, u, detail["distance_cm"])
    foot = u["world"][:, g.feet]
    off = float(norm(foot[:, :, :3] - 100.0 * c.orig[:, g.feet]).max() * 10.0)
    spin = float(np.degrees(norm(log(mat(foot[:, :, 3:7]) @ tr(c.rot[:, g.feet]))).max()))
    floor = float(abs(sup.floor_cm(u, g.d.m) - sup.floor_cm(g.d.z, g.d.m)).max() * 10.0)
    q = u["qpos"][:, 7:]
    limit = float(max(0.0, (q - g.high).max(), (g.low - q).max()))
    rejected = []
    if max(off, floor) > 0.01 or spin > 0.005:
        rejected.append("foot lock")
    if limit > 1.0e-6:
        rejected.append("joint range")
    if (
        new["outside_5cm"] > old["outside_5cm"]
        or new["outside"] > old["outside"]
        or new["support_peak_cm"] > max(0.0, old["support_peak_cm"]) + 0.01
    ):
        rejected.append("support")
    for key, threshold in [
        ("joint_step_deg", 10.0),
        ("world_step_deg", 15.0),
        ("translation_cm", 10.0),
    ]:
        if new[key] > max(threshold, old[key] + 0.05):
            rejected.append(key)
    if (
        new["axis_deg"] + new["shoulder_deg"] >= old["axis_deg"] + old["shoulder_deg"]
        or new["axis_deg"] > max(10.0, old["axis_deg"] + 1.0)
        or new["shoulder_deg"] > max(10.0, old["shoulder_deg"] + 1.0)
        or new["peak_tilt_deg"] > max(30.0, old["peak_tilt_deg"] + 1.0)
    ):
        rejected.append("source direction")
    return dict(
        original=old,
        corrected=new,
        feet_mm=off,
        feet_deg=spin,
        floor_mm=floor,
        excess_rad=limit,
        rejected=rejected,
    )


def candidate(g):
    reset(g)
    aims(g)
    u = fit(g)
    record = dict(start=int(g.start + np.flatnonzero(g.active)[0]), new_pair_frames=[])
    delay = None
    for refinement in range(4):
        if any(not np.isfinite(u[k]).all() for k in ("world", "qpos")):
            record["rejected"] = ["nonfinite"]
            return None, record, delay
        hits = g.geo.crossings(u, g.active)
        count = sum(int(v.sum()) for v in hits.values())
        record["new_pair_frames"].append(count)
        if not hits:
            record.update(validate(g, u))
            if record["rejected"]:
                return None, record, delay
            return u, record, delay
        if refinement == 0:
            # A hand can already lie between the hip and a thigh at release.
            # If a separation solve cannot exit cleanly, preserve the original
            # motion until the last conflict plus a short clearance interval.
            end = np.flatnonzero(np.any(list(hits.values()), axis=0))[-1] + 1
            delay = float(end * g.dt + 0.2)
        if refinement == 3 or (refinement and count >= record["new_pair_frames"][-2]):
            break
        collision_planes(g, u, hits)
        u = fit(g, 24)
    record["rejected"] = ["mesh crossing"]
    return None, record, delay


def solve(z, source, flags, scale, rig):
    """Return a complete packet and a JSON-ready receipt. Never mutate z."""
    g = prepare(z, source, flags, scale, rig)
    if g is None:
        return z, dict(status="unchanged")
    if not attach_support(g):
        return z, dict(status="unchanged", reason="incomplete support")
    g.geo = Shells(g)
    report = dict(status="rejected", release=g.start, attempts=[])
    for attempt in range(2):
        result, record, delay = candidate(g)
        report["attempts"].append(record)
        if result is not None:
            out = dict(z)
            for k in ("world", "qpos"):
                out[k] = z[k].copy()
                out[k][g.start :] = result[k]
            report.update(status="accepted", start=record["start"])
            return out, report
        if attempt or delay is None or g.c.t * g.dt - delay < 0.65:
            break
        timing(g, delay)
    return z, report
