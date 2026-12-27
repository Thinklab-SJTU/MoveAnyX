"""Solve for a support path shift with both wrists fixed."""

import igl
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial import ConvexHull, QhullError

from . import gait
from .box_posture import _bounded
from .gait import NS, F, bal, exp, log, mat, mv, norm, smooth, sup, tr, unit


def distances(g, positions):
    local = (positions - g.o[:, None]) @ g.object_rotation
    shape = local.shape
    sq, _, near = g.tree.squared_distance(g.V, g.tri, np.ascontiguousarray(local.reshape(-1, 3)))
    return np.sqrt(sq.clip(0.0)).reshape(shape[:-1]), near.reshape(shape) @ tr(
        g.object_rotation
    ) + g.o[:, None]


def probes(g, P):
    H = P[:, g.hip].mean(1)
    S = P[:, g.shoulder].mean(1)
    return H[:, None] * (1.0 - g.level) + S[:, None] * g.level


def broad(g, P):
    length = norm(P[:, g.shoulder[1]] - P[:, g.shoulder[0]])
    radius = (length * 0.30).clip(0.075, 0.135)[:, None] * (0.76 + 0.24 * g.level[0, :, 0])
    gap, _ = distances(g, probes(g, P))
    return (radius - gap).max(1)


def setup(z, source, m, rig, scale):
    c = gait.chain(z, m)

    def pair(tag):
        return [c.ix[s + "_" + tag + "_link"] for s in sup.SIDES]

    hip, knee, shoulder, wrist = map(pair, ("hip_pitch", "knee", "shoulder_pitch", "wrist_yaw"))
    feet = [sup.foot(z, m, s)[0] for s in sup.SIDES]
    fixed = feet + wrist
    level = np.linspace(0.04, 0.98, 9)[None, :, None]
    object_rotation = mat(z["objects"][:, 3:7])
    o = z["objects"][:, :3] * 0.01
    V = np.ascontiguousarray(source["object_vertices"] * F * scale, dtype=float)
    tri = np.ascontiguousarray(source["object_faces"], dtype=np.int64).reshape(-1, 3)
    d = NS(z=z, src=source, m=m, rig=rig, scale=scale)
    g = NS(**locals())
    u = (probes(g, c.orig) - o[:, None]) @ object_rotation
    if norm(u - u.clip(V.min(0), V.max(0))).min() > 0.14:
        return None
    g.tree = igl.AABB()
    g.tree.init(V, tri)
    hit = broad(g, c.orig)
    if hit.max() < 0.015 or np.count_nonzero(hit > 0.015) < 4:
        return None
    if any(n not in c.axis for n in c.names):
        return None
    g.depth = hit
    g.pressure = smooth(maximum_filter1d(np.clip(hit / 0.015, 0.0, 1.0), 17), 3.0)
    g.active = g.pressure > 0.0
    c.fk()
    g.shift = np.zeros(3)
    g.r0 = c.rootR.copy()
    g.p0 = c.p.copy()
    g.status, g.detail = bal.measure(rig, z, m, True)
    foot = bal.footprint(z, m)
    if not np.isfinite(g.detail["distance_cm"]).all():
        return None
    planes = []
    try:
        for i in range(c.t):
            pts = np.vstack([v[i, v[i, :, 2] <= 2.0, :2] for v in foot]) * 0.01
            planes.append(ConvexHull(pts).equations)
    except QhullError:
        return None
    g.support = np.zeros((c.t, max(map(len, planes)), 3))
    g.support[:, :, 2] = -10.0
    for i, lines in enumerate(planes):
        g.support[i, : len(lines)] = lines
    ids, weights, local, _ = bal.inertia(rig, tuple(z["names"]))
    g.ids = ids
    g.local = np.stack([c.axis[c.names[i]] @ v for i, v in zip(ids, local)]) * 0.01
    g.weights = weights / weights.sum()
    g.bodies = c.mask[ids, :, 0].T * g.weights[None, :]
    g.com_bias = np.zeros(3)
    g.com_bias = g.detail["com_cm"] * 0.01 - gait.center(g)[0]
    return g


def floor_region(g, max_shift=0.36, step=0.006):
    """Approximate clearance of a rigid support path under horizontal translations."""
    from scipy.ndimage import distance_transform_edt

    c = g.c
    stride = int(np.ceil(max_shift / step))
    grid = np.mgrid[-stride : stride + 1, -stride : stride + 1].transpose(1, 2, 0)
    xy = grid * step
    views = []
    for k, foot, side in zip(g.knee, g.feet, sup.SIDES):
        _, local, _ = sup.foot(g.d.z, g.d.m, side)
        center = local.mean(0)
        _, _, vt = np.linalg.svd(local - center, full_matrices=False)
        end = (local - center) @ vt[0]
        lo, hi = end.min(), end.max()
        for t in np.linspace(lo + 3.0, hi - 3.0, 6):
            views.append(
                (c.orig[:, foot] + mv(c.rot[:, foot], center + t * vt[0]) * 0.01, 0.056, True)
            )
        for s in np.linspace(0.0, 1.0, 9):
            views.append((c.orig[:, k] * s + c.orig[:, foot] * (1.0 - s), 0.061 + 0.016 * s, False))
    _, idx = np.unique(np.round(g.V / 0.016), axis=0, return_index=True)
    obj = g.V[idx] @ tr(g.object_rotation) + g.o[:, None]
    radii = np.zeros((2, len(xy), len(xy)))
    for center, radius, sole in views:
        diff = obj - center[:, None]
        delta = diff[np.abs(diff[..., 2]) < radius]
        p = np.rint(delta[:, :2] / step).astype(int) + stride
        q = (p.min(1) >= 0) & (p.max(1) < len(xy))
        np.maximum.at(
            radii[int(sole)], (p[q, 0], p[q, 1]), np.sqrt((radius**2 - delta[q, 2] ** 2).clip(0.0))
        )
    risk = []
    for band in radii:
        loss = np.zeros_like(band)
        for r in np.arange(0.005, 0.085, 0.005):
            if np.any(band >= r):
                loss = np.maximum(loss, r - step * distance_transform_edt(band < r))
        risk.append(loss)
    return xy, risk


def planes(g):
    c = g.c
    center = mv(g.object_rotation, (g.V.max(0) + g.V.min(0)) * 0.5) + g.o
    hip = c.orig[:, g.hip].mean(1)
    spine = unit(c.orig[:, g.shoulder].mean(1) - hip)
    pt = hip - center
    direction = unit(smooth(pt - spine * np.sum(pt * spine, axis=1)[:, None], 4.0))
    lateral = unit(c.orig[:, g.hip[0]] - c.orig[:, g.hip[1]])
    direction = unit(
        direction - lateral * ((direction * lateral).sum(1).clip(-0.5, 0.5) * 0.72)[:, None]
    )
    g.direction = direction
    sites = [
        (g.hip[0], g.hip[1], 0.5, 0.125),
        (g.hip[0], g.knee[0], 0.075, 0.147),
        (g.hip[1], g.knee[1], 0.075, 0.147),
    ]
    target = []
    for i, j, a, radius in sites:
        y = c.orig[:, i] * (1.0 - a) + c.orig[:, j] * a
        moved = y + 0.158 * direction
        _, p = distances(g, moved[:, None])
        n = unit(smooth(unit(moved - p[:, 0]), 4.0) + 0.1 * direction)
        displacement = (radius - ((y - p[:, 0]) * n).sum(1)).clip(0.0, 0.185)
        target.append((i, j, a, n, y, displacement * g.pressure))
    return target


def offset(g):
    c = g.c
    return np.column_stack([c.p - g.p0 - g.shift, log(c.rootR @ tr(g.r0)), c.q - c.q0])


def apply(c, x):
    c.p += x[:, :3]
    c.rootR = exp(x[:, 3:6]) @ c.rootR
    c.q += x[:, 6:]
    c.fk()


def locks(g):
    c = g.c
    J = []
    v = []
    for i in g.fixed:
        J.extend((c.jac(i, c.P[:, i]), 0.23 * tr(c.X * c.mask[i])))
        v.extend(
            (
                c.orig[:, i] + (g.shift if i in g.feet else 0.0) - c.P[:, i],
                0.23 * log(c.rot[:, i] @ tr(c.R[:, i])),
            )
        )
    return np.concatenate(J, axis=1), np.column_stack(v)


def trial(g, *, iterations=44):
    """Return a diagnostic candidate only. No automatic acceptance or publication."""
    c = g.c
    target = planes(g)
    normals = np.stack([a[3][:, :2] for a in target], axis=1)
    lengths = np.stack([a[-1] for a in target], axis=1)
    shift = gait.unit((normals * lengths[..., None]).sum((0, 1)))
    # Keep the entire support trajectory congruent and horizontal.
    xy, (leg, foot) = floor_region(g)
    aim = shift * min(0.135, np.percentile(lengths, 75) * 1.07)
    cost = norm(xy - aim) ** 2 + leg + 3.0 * foot
    cost[norm(xy) > 0.18] = np.inf
    pick = np.unravel_index(cost.argmin(), cost.shape)
    g.fixed_shift = np.r_[xy[pick], 0.0]
    g.shift = np.zeros(3)

    eye = np.eye(c.d)
    span = np.r_[0.19, 0.19, 0.14, [0.55] * 3, [0.67] * c.n]
    g.active[:] = True
    g.pressure[:] = 1.0
    lower = -span * g.pressure[:, None]
    upper = span * g.pressure[:, None]
    lower[:, 6:] = np.maximum(lower[:, 6:], np.minimum(0.0, c.lim[:, 0] - c.q0))
    upper[:, 6:] = np.minimum(upper[:, 6:], np.maximum(0.0, c.lim[:, 1] - c.q0))
    trunk = c.par[g.shoulder[0]]
    waist = np.flatnonzero(c.mask[trunk, 6:, 0])
    lower[:, 6 + waist[1:]] = upper[:, 6 + waist[1:]] = 0.0
    weight = np.r_[0.85, 0.85, 1.0, [0.24] * 3, [0.094] * c.n]
    D = np.broadcast_to(np.diag([4.0, 4.0, 4.0, 1.0, 1.0, 1.0]) @ eye[:6], (c.t, 6, c.d))
    safeguards = []
    elbows = [c.ix[s + "_elbow_link"] for s in sup.SIDES]
    inter = [(0.0, 0.13), (0.21, 0.136), (0.48, 0.131)]
    for h, k in zip(g.hip, g.knee):
        for w, a in zip(g.wrist, elbows):
            for u, margin in inter:
                if norm(c.orig[:, h] - c.orig[:, w]).min() > 0.32:
                    continue
                y = c.orig[:, h] * 0.94 + c.orig[:, k] * 0.06
                x = c.orig[:, w] * (1.0 - u) + c.orig[:, a] * u
                v = y - x
                lateral = v - g.direction * ((v * g.direction).sum(1))[:, None]
                n = unit(g.direction + 0.60 * smooth(lateral, 4.0) / 0.14)
                strength = np.clip((0.22 - norm(v)) / 0.065, 0.0, 1.0) * g.pressure
                safeguards.append((h, k, w, a, u, n, strength, margin))
    a = np.linspace(0.09, 1.0, 9)
    segments = []
    for k, f in zip(g.knee, g.feet):
        y = c.orig[:, k, None] * a[:, None] + c.orig[:, f, None] * (1.0 - a[:, None])
        r = g.fixed_shift + y
        _, near = distances(g, r)
        normal = unit(smooth(unit(r - near), 3.0))
        segments.append((k, f, near, normal))
    for it in range(iterations):
        g.shift = g.fixed_shift * min(1.0, (it + 1.0) / 19.0)
        J, e = locks(g)
        delta = offset(g)
        rate = min(5.0e5, 60.0 * 1.6**it)
        H = tr(J) @ J * rate + (weight**2 + 0.003) * eye
        b = mv(tr(J), e) * rate - delta * weight**2

        def add(J, v, k):
            H[:] += tr(J) @ J * k
            b[:] += mv(tr(J), v) * k

        for i, j, a, n, y, d in target:
            x = c.P[:, i] * (1.0 - a) + c.P[:, j] * a
            K = c.jac(i, c.P[:, i]) * (1.0 - a) + c.jac(j, c.P[:, j]) * a
            error = d - ((x - y) * n).sum(1)
            add((n[:, None] @ K) * (error > 0.0)[:, None, None], error.clip(0.0)[:, None], 18.0)
        for h, k, w, a, u, n, strength, margin in safeguards:
            y = c.P[:, h] * 0.94 + c.P[:, k] * 0.06
            xx = c.P[:, w] * (1.0 - u) + c.P[:, a] * u
            K = c.jac(h, c.P[:, h]) * 0.94 + c.jac(k, c.P[:, k]) * 0.06
            K -= c.jac(w, c.P[:, w]) * (1.0 - u) + c.jac(a, c.P[:, a]) * u
            v = y - xx
            error = margin - ((y - xx) * n).sum(1)
            factor = (error > 0.0) * strength
            add((n[:, None] @ K) * factor[:, None, None], (error * factor)[:, None], 8.0)
        for k, f, near, normal in segments:
            a = np.linspace(0.09, 1.0, 9)
            pos = c.P[:, k, None] * a[:, None] + c.P[:, f, None] * (1.0 - a[:, None])
            desired = 0.061 + 0.017 * a
            error = desired - ((pos - near) * normal).sum(2)
            grad = (normal @ c.jac(k, c.P[:, k])) * a[None, :, None] + (
                normal @ c.jac(f, c.P[:, f])
            ) * (1.0 - a[None, :, None])
            add(grad * (error > 0.0)[:, :, None], error.clip(0.0), min(150.0, 0.03 * 1.31**it))
        for side in sup.SIDES:
            for joint in ("wrist_roll", "wrist_pitch"):
                i = c.ix[side + "_" + joint + "_link"]
                add(c.jac(i, c.P[:, i]), c.orig[:, i] - c.P[:, i], 24.0)
        for left_id, r in (g.knee, g.hip):
            v = c.P[:, left_id] - c.P[:, r]
            want = np.minimum(0.21, norm(c.orig[:, left_id] - c.orig[:, r]))
            err = want - norm(v)
            add(
                (unit(v)[:, None] @ (c.jac(left_id, c.P[:, left_id]) - c.jac(r, c.P[:, r])))
                * (err > 0.0)[:, None, None],
                err[:, None].clip(0.0),
                65.0,
            )
        com, J = gait.center(g)
        add(J[:, :2], g.detail["com_cm"][:, :2] * 0.01 + g.shift[None, :2] - com[:, :2], 8.0)
        A = g.support[:, :, :2]
        B = g.support[:, :, 2]
        over = mv(A, com[:, :2] - g.shift[None, :2]) + B + 0.012
        add((A @ J[:, :2]) * (over > 0.0)[:, :, None], -over.clip(0.0), 1450.0)
        x = sup.coupled(
            H,
            b,
            delta,
            D,
            mv(D, delta),
            np.ones(c.t - 1) * 13.0,
            lower - delta,
            upper - delta,
            11.0,
        )
        x *= np.minimum(0.73, 0.068 / np.abs(x).max(1, keepdims=True).clip(1.0e-9))
        apply(c, x)
    for _ in range(11):
        J, e = locks(g)
        if np.abs(e).max() < 1.0e-8:
            break
        delta = offset(g)
        x = _bounded(tr(J) @ J + eye * 1.0e-6, mv(tr(J), e), lower - delta, upper - delta)
        apply(c, x)
    out = c.export(g.d.z)
    for key in ("world", "qpos"):
        out[key][~g.active] = g.d.z[key][~g.active]
    return out
