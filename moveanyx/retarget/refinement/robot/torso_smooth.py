"""Check and smooth a rigid translation of both feet under locked wrists."""

import numpy as np
from scipy.spatial import cKDTree

from . import gait
from . import torso_clearance as tc
from .articulation import band_step, differences
from .gait import (
    NS,
    F,
    bal,
    exp,
    hier,
    intersects,
    intervals,
    log,
    mat,
    mv,
    norm,
    smooth,
    sup,
    tr,
    unit,
)


def restore(g, packet):
    c = g.c
    g.active[:] = True
    g.shift = (packet["world"][:, g.feet, :3] - g.d.z["world"][:, g.feet, :3]).mean((0, 1)) * 0.01
    g.shift[2] = 0.0
    c.q = packet["qpos"][:, 7:].astype(float)
    c.p = g.p0 + (packet["qpos"][:, :3] - g.d.z["qpos"][:, :3]) * F
    c.rootR = mat(packet["qpos"][:, [4, 5, 6, 3]]) * F[:, None] * F
    c.fk()
    assert np.abs(tc.locks(g)[1]).max() < 0.00001


class Geometry:
    """Calibrated triangles and a cache of input crossing masks.

    Previous masks are computed solely from the input pose and geometry.
    Pairs whose relative transforms are rigid under the endpoint locks can
    be omitted. All other non-neighbor pairs are checked for new crossings.
    """

    def __init__(self, g):
        self.g = g
        c = g.c
        self.shapes = gait.visuals(g.d.rig, tuple(c.names)).copy()
        self.object = len(c.names)
        self.shapes[self.object] = hier(np.ascontiguousarray(g.V[g.tri]))
        self.names = list(map(str, c.names)) + ["object"]
        self.axis = np.stack([c.axis[n] for n in c.names])
        self.baseline = self.transform(g.d.z)
        self.previous = {}
        c.lock = g.wrist
        self.static = set(gait.descendants(c)) | {self.object}
        c.lock = g.feet
        self.translated = set(gait.descendants(c))
        c.lock = g.fixed

    def transform(self, z):
        g = self.g
        R = np.concatenate(
            [mat(z["world"][:, :, 3:7]) @ self.axis, g.object_rotation[:, None]], axis=1
        )
        P = np.concatenate([z["world"][:, :, :3] * 0.01, g.o[:, None]], axis=1)
        bounds = {}
        for i, shape in self.shapes.items():
            box = shape[1][0]
            bounds[i] = (P[:, i] + mv(R[:, i], box[:3]), mv(np.abs(R[:, i]), box[3:]))
        return R, P, bounds

    def test(self, view, i, j, eligible=None):
        R, P, bounds = view
        p, a = bounds[i]
        q, b = bounds[j]
        near = (np.abs(p - q) <= a + b + 1.0e-10).all(1)
        if eligible is not None:
            near &= eligible
        answer = np.zeros(len(R), bool)
        if near.any():
            rel = tr(R[near, i]) @ R[near, j]
            pos = mv(tr(R[near, i]), P[near, j] - P[near, i])
            answer[near] = intersects(self.shapes[i], self.shapes[j], rel, pos)
        return answer

    def original(self, i, j):
        if (i, j) not in self.previous:
            self.previous[i, j] = self.test(self.baseline, i, j)
        return self.previous[i, j]

    def audit(self, z):
        c = self.g.c
        poses = self.transform(z)
        risk = {}
        history = {}
        for i in self.shapes:
            for j in self.shapes:
                if i >= j:
                    continue
                if i in self.static and j in self.static:
                    continue
                if i in self.translated and j in self.translated:
                    continue
                if j != self.object and np.count_nonzero(c.mask[i] != c.mask[j]) <= 1:
                    continue
                before = self.original(i, j)
                if j == self.object:
                    after = self.test(poses, i, j)
                    if after.any() or before.any():
                        history[self.names[i]] = dict(
                            old=int(before.sum()),
                            new=int(after.sum()),
                            introduced=intervals(after & ~before),
                        )
                    new = after & ~before
                else:
                    if before.all():
                        continue
                    new = self.test(poses, i, j, ~before)
                if new.any():
                    risk[(i, j)] = new
        return risk, history


def inspect(g, z):
    c = g.c
    P = z["world"][..., :3] * 0.01
    R = mat(z["world"][..., 3:7])
    q = z["qpos"][:, 7:]
    velocity = np.rad2deg(np.abs(np.diff(q, axis=0)))
    accel = np.rad2deg(np.abs(np.diff(q, axis=0, n=2)))
    spin = np.rad2deg(norm(log(R[1:] @ tr(R[:-1]))))
    change = np.diff(q - c.q0, axis=0)
    body = tc.broad(g, P)
    support, detail = bal.measure(g.d.rig, z, g.d.m, True)
    com = detail["distance_cm"]
    effects = P[:, g.fixed] - c.orig[:, g.fixed]
    effects[:, : len(g.feet)] -= g.shift
    residual = norm(effects)
    degrees = np.rad2deg(norm(log(R[:, g.fixed] @ tr(c.rot[:, g.fixed]))))
    lo = np.minimum(c.q0, c.lim[:, 0])
    hi = np.maximum(c.q0, c.lim[:, 1])
    return dict(
        proxy_frames=int((body > 0.015).sum()),
        peak_proxy_mm=round(float(1000 * body.max()), 3),
        support=int((com > 0.0).sum()),
        support_peak_cm=float(com.max()),
        support_new=intervals((com > 0.0) & (com > g.detail["distance_cm"] + 0.001)),
        hold_mm=float(1000.0 * residual.max()),
        angle_deg=float(degrees.max()),
        limit=float(np.maximum(lo - q, q - hi).max()),
        step_q=float(velocity.max()),
        step_R=float(spin.max()),
        accel_q=float(accel.max()),
        accel_frame=int(np.unravel_index(accel.argmax(), accel.shape)[0] + 1),
        delta_q=float(np.rad2deg(abs(change).max())),
        delta_acc=float(np.rad2deg(abs(np.diff(change, axis=0)).max())),
        speed_cm=float(norm(np.diff(P, axis=0)).max() * 100.0),
        delta_jerk_cm=float(norm(np.diff(P - c.orig, axis=0, n=2)).max() * 100.0),
        tilt_deg=float(gait.angles(P[:, g.shoulder].mean(1) - P[:, g.hip].mean(1)).max()),
    )


def leg_sections(g, geo):
    """Swept-ball profile fitted to visual shank and thigh geometry."""
    c = g.c
    sections = []
    for side, k in zip(sup.SIDES, g.knee):
        h = c.ix[side + "_hip_yaw_link"]
        a = c.ix[side + "_ankle_pitch_link"]
        for i, j in ((k, a), (h, k)):
            points = []
            for f, shape in geo.shapes.items():
                if f == geo.object or np.any(c.mask[f] != c.mask[i]):
                    continue
                local = shape[0].reshape(-1, 3) @ tr(c.axis[c.names[f]])
                points.append((local @ tr(c.rot[0, f]) + c.orig[0, f] - c.orig[0, i]) @ c.rot[0, i])
            if not points:
                continue
            p = np.concatenate(points)
            axis = tr(c.rot[0, i]) @ (c.orig[0, j] - c.orig[0, i])
            u = unit(axis)
            xx = p @ u
            spacing = 0.045
            grid = np.linspace(
                max(0.006, xx.min() + 0.05), min(norm(axis) - 0.01, xx.max() - 0.042), 10
            )
            center = []
            radius = []
            for w in grid:
                slab = np.abs(xx - w) < spacing
                if not slab.any():
                    continue
                planar = p[slab] - xx[slab, None] * u
                midpoint = (planar.min(0) + planar.max(0)) * 0.5
                center.append(midpoint + w * u)
                radius.append(np.percentile(norm(planar - midpoint), 98.5) + 0.004)
            sections.append(NS(index=i, skin=np.asarray(center), r=np.asarray(radius), side=side))
    return sections


def shoe_sections(g, geo):
    c = g.c
    rows = []
    for i, side in zip(g.feet, sup.SIDES):
        mesh = geo.shapes.get(i)
        if mesh is None:
            continue
        p = mesh[0].reshape(-1, 3) @ tr(c.axis[c.names[i]])
        support = p.mean(0)
        _, _, vt = np.linalg.svd(p - support, full_matrices=False)
        line = vt[0]
        xx = (p - support) @ line
        radial = p - xx[:, None] * line
        centers = []
        r = []
        for a in np.linspace(xx.min() + 0.026, xx.max() - 0.026, 8):
            slab = radial[np.abs(xx - a) < 0.017]
            if len(slab) == 0:
                continue
            mid = (slab.min(0) + slab.max(0)) * 0.5
            centers.append(mid + a * line)
            r.append(np.percentile(norm(slab - mid), 97) + 0.003)
        rows.append(NS(index=i, skin=np.asarray(centers), r=np.asarray(r), side=side))
    return rows


def translations(g, geo, segments, limit=0.13, pitch=0.006):
    # Configuration space of horizontal rigid offsets. For each old-clean
    # link/frame, deposit horizontal sections of its Minkowski sum with
    # the transformed object's point cloud, then accumulate clearance.
    from scipy.ndimage import distance_transform_edt

    _, subset = np.unique(np.round(g.V / 0.012), axis=0, return_index=True)
    obj = g.V[subset] @ tr(g.object_rotation) + g.o[:, None]
    stride = int(np.ceil(limit / pitch))
    border = stride + int(np.ceil(0.15 / pitch))
    crop = slice(border - stride, border + stride + 1)
    grid = np.mgrid[-stride : stride + 1, -stride : stride + 1].transpose(1, 2, 0) * pitch
    score = np.zeros(grid.shape[:2])
    maps = {}
    for S in segments:
        if S.index not in g.feet + g.knee:
            continue
        y = centers(g.c, S)
        initial = geo.original(S.index, geo.object)
        loss = np.zeros((g.c.t, *score.shape))
        for f in range(g.c.t):
            keep = (np.abs(obj[f] - y[f].mean(0)) <= np.ptp(y[f], axis=0) + 0.31).all(1)
            X = obj[f, keep]
            if not len(X):
                continue
            diff = X[:, None] - y[f, None]
            ii, jj = np.where(np.abs(diff[:, :, 2]) < S.r)
            if not len(ii):
                continue
            p = np.rint(diff[ii, jj, :2] / pitch).astype(int) + border
            inside = (p.min(1) >= 0) & (p.max(1) <= 2 * border)
            field = np.zeros((2 * border + 1, 2 * border + 1))
            np.maximum.at(
                field,
                (p[inside, 0], p[inside, 1]),
                np.sqrt((S.r[jj] ** 2 - diff[ii, jj, 2] ** 2)[inside].clip(0.0)),
            )
            for r in np.arange(0.006, 0.121, 0.008):
                if field.max() < r:
                    break
                d = distance_transform_edt(field < r)[crop, crop]
                loss[f] = np.maximum(loss[f], r + 0.014 - pitch * d)
        maps[S.index] = loss
        k = 18.0 if S.index in g.feet else 1.0
        cost = loss + loss**2 / 0.05
        score += k * cost[~initial].sum(0) + 0.09 * k * cost[initial].sum(0)
    return grid, score, maps


def centers(c, S):
    return S.skin @ tr(c.R[:, S.index]) + c.P[:, S.index, None]


def derivative(c, b, y, n):
    # Scalar contact Jacobians, one normal and surface sample per sphere.
    v = y - c.P[:, b, None]
    return n @ c.jac(b, c.P[:, b]) + np.cross(v, n) @ tr(c.X * c.mask[b])


def fit_band(delta, weights):
    # Small-band normal equations for velocities and accelerations of
    # the correction, blended with physical joint trajectory curvature.
    H = []
    rhs = np.zeros_like(delta)
    for lag, values in enumerate(weights):
        m = len(values)
        band = np.zeros((m, delta.shape[1], delta.shape[1]))
        ix = np.arange(delta.shape[1])
        band[:, ix, ix] = values
        rhs[lag:] -= delta[:m] * values
        if lag:
            rhs[:m] -= delta[lag:] * values
        H.append(band)
    return H, rhs


def contact_windows(g, geo, rows):
    # Only activate the iterative clearance targets at actual mesh
    # crossings, with a soft temporal reach into the immediate neighbors.
    from scipy.ndimage import maximum_filter1d

    c = g.c
    view = geo.transform(c.export(g.d.z))
    result = {}
    for S in rows:
        if S.index not in g.knee:
            continue
        hit = np.zeros(c.t, bool)
        for i in geo.shapes:
            if i == geo.object or np.any(c.mask[i] != c.mask[S.index]):
                continue
            old = geo.original(i, geo.object)
            hit |= geo.test(view, i, geo.object, ~old)
        result[S.index] = smooth(maximum_filter1d(hit.astype(float), 7), 1.8)
    return result


def obstacles(g, geo, rows, delta, window=None):
    c = g.c
    planes = []
    for S in rows:
        if S.index not in g.knee:
            continue
        old = geo.original(S.index, geo.object)
        # Use a uniform offset estimate to initialize a contact plane,
        # preserving the free side of each nearest edge on an open scan.
        Y = centers(c, S) + delta
        dist, q = tc.distances(g, Y)
        n = unit(Y - q)
        strength = np.minimum(1.0, dist / 0.045)
        n = unit(0.6 * n * strength[..., None] + smooth(n * strength[..., None], 2.5))
        if window is not None:
            # An edge sweep can temporarily put the knee axis inside the
            # scan. Continue the side preferred by the nearby free frames.
            weight = np.exp(-np.maximum(dist - S.r, 0.0) / 0.035) * strength
            path = smooth((n * weight[..., None]).sum(1), 4.0)
            path = unit(path)[:, None]
            direction = unit(path + 0.67 * n)
            test = Y + 0.105 * direction
            _, projection = tc.distances(g, test)
            outward = unit(test - projection)
            pick = (window[S.index][:, None] > 0.16) & ((outward * direction).sum(-1) > 0.2)
            n = np.where(pick[:, :, None], outward, n)
            q = np.where(pick[:, :, None], projection, q)
            old = old & (window[S.index] < 0.16)
        near = dist < S.r + 0.047
        planes.append((S, old, q, n, near))
    return planes


def point_constraints(c, rows, planes, add, weight):
    xyz = {S.index: centers(c, S) for S in rows}
    for S, old, q, n, near in planes:
        p = xyz[S.index]
        gap = np.sum((p - q) * n, axis=2)
        error = S.r + 0.009 - gap
        active = (error > 0.0) * near * np.where(old[:, None], 0.47, 1.0)
        J = derivative(c, S.index, p, n)
        add(J * active[..., None], np.maximum(error, 0.0) * active, weight)
    for j, L in enumerate(rows):
        for R in rows[j + 1 :]:
            if L.side == R.side:
                continue
            p = xyz[L.index]
            q = xyz[R.index]
            gap = norm(p[:, :, None] - q[:, None]) - (L.r[:, None] + R.r[None])
            idx = gap.reshape(c.t, -1).argmin(1)
            x, y = np.unravel_index(idx, gap.shape[1:])
            t = np.arange(c.t)
            pa, pb = p[t, x], q[t, y]
            err = 0.008 - gap[t, x, y]
            n = unit(pa - pb)
            J = n[:, None] @ (c.jac(L.index, pa) - c.jac(R.index, pb))
            add(J * (err > 0.0)[:, None, None], err.clip(0.0)[:, None], weight * 2.0)


def ankle_targets(g, geo, segments):
    # The rigidly fixed foot permits reverse FK through its ankle chain.
    # Find a smooth angular route past object edges in the feasible set.
    c = g.c
    tree = cKDTree(g.V)
    view = geo.transform(c.export(g.d.z))
    targets = []
    for S in segments:
        b = S.index
        if b not in g.knee:
            continue
        i = g.feet[g.knee.index(b)]
        chain = []
        while i != b and i != c.root:
            chain.append(i)
            i = c.par[i]
        cols = [c.bybone[a] for a in chain if a in c.bybone]
        if i != b or not len(cols):
            continue
        old = geo.original(b, geo.object)
        gate = np.zeros(c.t, bool)
        for h in geo.shapes:
            if h != geo.object and not np.any(c.mask[h] != c.mask[b]):
                gate |= geo.test(view, h, geo.object)
        d0, _ = tc.distances(g, centers(c, S))
        gate |= (d0 - S.r).min(1) < 0.018
        if not gate.any():
            continue
        axes = [np.deg2rad(np.arange(-18.0, 18.5, 6.0)) for _ in cols]
        choices = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, len(cols))
        lo, hi = c.lim[cols].T
        base = c.q[:, cols]
        potential = np.minimum(hi, np.maximum(lo, base[:, None] + choices))
        qdist = potential - base[:, None]
        cost = 0.022 * (qdist * qdist).sum(-1)
        for f in np.flatnonzero(gate):
            R = c.R[f, chain[0]]
            p = c.P[f, chain[0]]
            trial = potential[f]
            for h in chain:
                if h in c.bybone:
                    col = c.bybone[h]
                    R = R @ exp((c.q0[f, col] - trial[:, cols.index(col), None]) * c.local[col])
                R = R @ tr(c.rel[f, h])
                p = p - mv(R, c.off[f, h])
            y = S.skin @ tr(R) + p[:, None]
            r = tree.query((y - g.o[f]) @ g.object_rotation[f], distance_upper_bound=0.14)[0]
            gap = (r - S.r).min(1)
            cost[f] += (np.maximum(0.002 - gap, 0.0) + 0.18 * np.maximum(0.012 - gap, 0.0)) * (
                0.35 if old[f] else 1.0
            )
        prev = cost[0]
        track = []
        for k in range(1, c.t):
            diff = qdist[k, :, None] - qdist[k - 1, None]
            turn = potential[k, :, None] - potential[k - 1, None]
            terms = prev[None] + 0.085 * (diff * diff).sum(-1) + 0.16 * (turn * turn).sum(-1)
            track.append(terms.argmin(1))
            prev = cost[k] + terms.min(1)
        order = [int(prev.argmin())]
        for row in reversed(track):
            order.append(int(row[order[-1]]))
        angles = potential[np.arange(c.t), order[::-1]]
        weight = smooth(gate.astype(float), 1.25)
        targets.append((cols, angles, weight))
    return targets


def protect_housings(g, geo, waist, lower, upper):
    # Relative pitch and roll of closely adjacent waist shells can
    # produce a new intersection even when the torso itself is clear.
    from scipy.ndimage import distance_transform_edt

    if len(waist) < 3:
        return
    c = g.c
    b = c.bones[waist[0]]
    e = c.bones[waist[-1]]
    if b not in geo.shapes or e not in geo.shapes:
        return
    pose = geo.transform(c.export(g.d.z))
    fresh = geo.test(pose, b, e, ~geo.original(b, e))
    if not fresh.any():
        return
    edge = 0.18 * gait.quintic(distance_transform_edt(~fresh) / 6.0)
    for j in waist[1:]:
        lower[:, 6 + j] = np.maximum(lower[:, 6 + j], -edge)
        upper[:, 6 + j] = np.minimum(upper[:, 6 + j], edge)


def intrusion(g, geo, z, i, hit):
    """Object samples inside the link, in metres. This is not a volume estimate."""
    import igl

    c = g.c
    view = geo.transform(z)
    R, P, _ = view
    V = np.ascontiguousarray(geo.shapes[i][0].reshape(-1, 3), float)
    F = np.arange(len(V), dtype=np.int64).reshape(-1, 3)
    lo = V.min(0)
    hi = V.max(0)
    times = []
    pts = []
    for f in np.flatnonzero(hit):
        A = g.object_rotation[f].T @ R[f, i]
        x = (g.o[f] - P[f, i]) @ R[f, i]
        local = g.V @ A + x
        near = np.all((local > lo - 0.006) & (local < hi + 0.006), axis=1)
        X = local[near]
        if not len(X):
            continue
        faces = g.tri[near[g.tri].any(axis=1)]
        tri = local[faces]
        X = np.concatenate(
            [
                X,
                tri.mean(1),
                0.5 * (tri[:, 0] + tri[:, 1]),
                0.5 * (tri[:, 1] + tri[:, 2]),
                0.5 * (tri[:, 2] + tri[:, 0]),
            ]
        )
        X = X[np.all((X > lo) & (X < hi), axis=1)]
        if len(X):
            pts.append(X)
            times.append(np.full(len(X), f))
    result = np.zeros(c.t)
    normals = np.zeros((c.t, 3))
    local = np.zeros((c.t, 3))
    if not pts:
        return result, local, normals
    Y = np.concatenate(pts)
    T = np.concatenate(times)
    tree = igl.AABB()
    tree.init(V, F)
    inside = igl.fast_winding_number(V, F, Y) > 0.50
    if not inside.any():
        return result, local, normals
    Y = Y[inside]
    T = T[inside]
    dd, _, Z = tree.squared_distance(V, F, np.ascontiguousarray(Y))
    for f in np.unique(T):
        ids = np.flatnonzero(T == f)
        idx = ids[dd[ids].argmax()]
        result[f] = np.sqrt(dd[idx])
        normals[f] = R[f, i] @ unit(Y[idx] - Z[idx])
        local[f] = geo.axis[i] @ Z[idx]
    return result, local, normals


def correction_planes(g, geo):
    c = g.c
    out = c.export(g.d.z)
    view = geo.transform(out)
    constraints = []
    for i in geo.shapes:
        if i == geo.object or not any(np.array_equal(c.mask[i], c.mask[k]) for k in g.knee):
            continue
        hit = geo.test(view, i, geo.object, ~geo.original(i, geo.object))
        if not hit.any():
            continue
        depth, local, n = intrusion(g, geo, out, i, hit)
        if depth.max() < 1.0e-6:
            continue
        p = c.P[:, i] + mv(c.R[:, i], local)
        constraints.append((i, depth, local, n, p))
    return constraints


def pressure(c, constraints, add, weight):
    for i, d, x, n, p in constraints:
        pt = c.P[:, i] + mv(c.R[:, i], x)
        residual = d + 0.003 - ((pt - p) * n).sum(-1)
        active = (d > 1.0e-6) & (residual > 0.0)
        J = n[:, None] @ c.jac(i, pt)
        add(J * active[:, None, None], (residual * active)[:, None], weight)


def smooth_candidate(g, geo, iterations=68):
    c = g.c
    eye = np.eye(c.d)
    seed = tc.offset(g)
    aim = smooth(seed, 1.85)
    # Tether the waist roll and pitch degrees to their calibrated inputs.
    trunk = c.par[g.shoulder[0]]
    waist = np.flatnonzero(c.mask[trunk, 6:, 0])
    span = np.r_[0.21, 0.21, 0.15, [0.7] * 3, [1.08] * c.n]
    lower = np.broadcast_to(-span, seed.shape).copy()
    upper = np.broadcast_to(span, seed.shape).copy()
    lower[:, 6:] = np.maximum(lower[:, 6:], np.minimum(0.0, c.lim[:, 0] - c.q0))
    upper[:, 6:] = np.minimum(upper[:, 6:], np.maximum(0.0, c.lim[:, 1] - c.q0))
    for j in waist[1:]:
        lower[:, 6 + j] = np.maximum(lower[:, 6 + j], -0.18)
        upper[:, 6 + j] = np.minimum(upper[:, 6 + j], 0.18)
    rows = leg_sections(g, geo)
    grid, score, _ = translations(g, geo, rows + shoe_sections(g, geo), limit=0.16)
    cost = score + 12.0 * norm(grid) ** 2
    cost[norm(grid) > 0.155] = np.inf
    step = np.r_[grid[np.unravel_index(cost.argmin(), grid.shape[:2])], 0.0]
    planes = obstacles(g, geo, rows, step)
    reference = g.shift.copy()

    for side in sup.SIDES:
        i = c.bybone[c.ix[side + "_hip_roll_link"]]
        j = c.bybone[c.ix[side + "_hip_pitch_link"]]
        low, high = c.lim[i]
        lower[:, i + 6] = np.maximum(
            lower[:, i + 6], np.minimum(0.0, max(low + 0.045, -0.455) - c.q0[:, i])
        )
        upper[:, i + 6] = np.minimum(
            upper[:, i + 6], np.maximum(0.0, min(high - 0.045, 0.455) - c.q0[:, i])
        )
    factors = np.r_[[5.0] * 3, [1.7] * 3, [1.0] * c.n]
    W = [v[:, None] * (factors**2) for v in differences(c.t, [0.0, 5.5, 960.0])]
    W0 = np.r_[[4.2] * 3, [1.2] * 3, [0.49] * c.n]
    skeleton = np.column_stack([np.zeros((c.t, 6)), 0.76 * c.q0])
    window = None
    ankle = []
    current = []
    for it in range(iterations):
        g.shift = reference + step * min(1.0, (it + 1.0) / 10.0)
        delta = tc.offset(g)
        H, rhs = fit_band(delta + skeleton, W)
        H[0] += (W0**2 + 0.008) * eye
        rhs -= W0**2 * (delta - aim)

        def add(J, e, k):
            H[0][:] += tr(J) @ J * k
            rhs[:] += mv(tr(J), e) * k

        J, e = tc.locks(g)
        add(J, e, min(1.0e6, 220.0 * 1.35**it))
        if it in (13, 19, 26, 32):
            if it == 19:
                window = contact_windows(g, geo, rows)
            planes = obstacles(g, geo, rows, np.zeros(3), window)
        if it == 23:
            grid2, cost2, _ = translations(
                g, geo, rows + shoe_sections(g, geo), limit=0.035, pitch=0.003
            )
            suffix = cost2 + 18.0 * norm(grid2) ** 2
            refine = grid2[np.unravel_index(suffix.argmin(), suffix.shape)]

            step += np.r_[refine, 0.0]
        if it in (13, 22, 32, 40, 51):
            protect_housings(g, geo, waist, lower, upper)
        if it in (20, 32):
            ankle = ankle_targets(g, geo, rows)
        for ids, goal, w in ankle:
            J = eye[6 + np.array(ids)][None] * w[:, None, None]
            add(J, (goal - c.q[:, ids]) * w[:, None], 155.0)
        point_constraints(c, rows, planes, add, min(600.0, 1.65 * 1.30**it))
        if it in (35, 44, 52, 60):
            current.extend(correction_planes(g, geo))
        pressure(c, current, add, 7800.0)
        # Keep the trunk near its original tilt unless reaching requires extra lean.
        line = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
        initial = c.orig[:, g.shoulder].mean(1) - c.orig[:, g.hip].mean(1)
        excess = np.arccos(unit(line)[:, 2].clip(-1.0, 1.0)) - np.maximum(
            np.deg2rad(25.0), np.arccos(unit(initial)[:, 2].clip(-1.0, 1.0)) + np.deg2rad(8.0)
        )
        Jline = 0.5 * sum(
            c.jac(s, c.P[:, s]) - c.jac(h, c.P[:, h]) for s, h in zip(g.shoulder, g.hip)
        )
        up = unit(np.array([0.0, 0.0, 1.0]) - unit(line) * unit(line)[:, 2:3])
        add(
            (up[:, None] @ Jline) * (excess > 0.0)[:, None, None],
            (norm(line) * excess.clip(0.0))[:, None],
            360.0,
        )
        com, J = gait.center(g)
        A = g.support[:, :, :2]
        B = g.support[:, :, 2]
        over = mv(A, com[:, :2] - g.shift[None, :2]) + B + 0.008
        add((A @ J[:, :2]) * (over > 0.0)[:, :, None], -over.clip(0.0), 2400.0)
        x = band_step(H, rhs, lower - delta, upper - delta)
        x *= np.minimum(0.72, 0.09 / np.abs(x).max(1, keepdims=True).clip(1.0e-9))
        tc.apply(c, x)
    for _ in range(9):
        J, e = tc.locks(g)
        if np.abs(e).max() < 1.0e-8:
            break
        delta = tc.offset(g)
        x = tc._bounded(tr(J) @ J + eye * 1.0e-6, mv(tr(J), e), lower - delta, upper - delta)
        tc.apply(c, x)
    return c.export(g.d.z)


def validate(g, z, risk, history):
    """Require invariant distal transforms, FK, continuity, and no new mesh hits."""
    before = g.d.z
    c = gait.chain(before, g.d.m)
    problems = []
    if any(not np.array_equal(before[k], z[k]) for k in before if k not in ("qpos", "world")):
        problems.append("input changed")
    if not np.array_equal(z["world"][:, :, 7:], before["world"][:, :, 7:]):
        problems.append("scale changed")
    c.q = z["qpos"][:, 7:].astype(float)
    c.p += (z["qpos"][:, :3] - before["qpos"][:, :3]) * F
    c.rootR = mat(z["qpos"][:, [4, 5, 6, 3]]) * F[:, None] * F
    c.fk()
    fk = float(1000.0 * norm(c.P - z["world"][:, :, :3] * 0.01).max())
    matrix = float(abs(c.R - mat(z["world"][:, :, 3:7])).max())
    if fk > 0.002 or matrix > 1.0e-5:
        problems.append("FK")
    lock = spin = 0.0
    for group, move in ((g.wrist, np.zeros(3)), (g.feet, g.shift)):
        c.lock = group
        idx = gait.descendants(c)
        lock = max(lock, float(1000.0 * norm(c.P[:, idx] - c.orig[:, idx] - move).max()))
        spin = max(spin, float(np.rad2deg(norm(log(c.R[:, idx] @ tr(c.rot[:, idx])))).max()))
    if lock > 0.001 or spin > 0.001:
        problems.append("endpoint")
    stats = inspect(g, z)
    if not all(np.isfinite(v) for v in stats.values() if np.isscalar(v)):
        problems.append("nonfinite")
    if stats["support_new"]:
        problems.append("support")
    if stats["limit"] > 1.0e-6:
        problems.append("joint limit")
    q0 = np.rad2deg(c.q0)
    oldstep = float(np.abs(np.diff(q0, axis=0)).max())
    oldaccel = float(np.abs(np.diff(q0, n=2, axis=0)).max())
    oldturn = float(np.rad2deg(norm(log(c.rot[1:] @ tr(c.rot[:-1])))).max())
    oldspeed = float(norm(np.diff(c.orig, axis=0)).max() * 100.0)
    oldtilt = gait.angles(c.orig[:, g.shoulder].mean(1) - c.orig[:, g.hip].mean(1))
    if stats["step_q"] > max(9.0, oldstep * 1.1) or stats["step_R"] > max(15.0, oldturn * 1.05):
        problems.append("rotation speed")
    if stats["speed_cm"] > max(10.0, oldspeed * 1.05):
        problems.append("speed")
    if stats["accel_q"] > max(4.0, oldaccel * 1.15):
        problems.append("acceleration")
    if stats["tilt_deg"] > max(33.0, oldtilt.max()):
        problems.append("lean")
    if stats["proxy_frames"] or any(
        history.get(str(c.names[i]), {}).get("new", 0) for i in [c.root, *g.hip]
    ):
        problems.append("uncleared trunk")
    if risk:
        problems.append("new triangle crossing")
    return dict(
        fk_mm=fk,
        matrix_error=matrix,
        distal_mm=lock,
        distal_degrees=spin,
        baseline_step=oldstep,
        baseline_accel=oldaccel,
        baseline_spin=oldturn,
        original_lean_median=float(np.median(oldtilt)),
        lean_median=float(
            np.median(gait.angles(c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)))
        ),
        rejected=problems,
    )
