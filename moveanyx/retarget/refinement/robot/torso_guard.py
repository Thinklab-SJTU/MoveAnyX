"""Isolated whole-body clearance projection with locked hands and foot paths.

Computed solely from the provided chain and the object's physical surface.
"""

import numpy as np

from . import gait
from . import torso_clearance as tc
from . import torso_smooth as ts
from .articulation import band_step, differences
from .gait import exp, intersects, mv, norm, tr, unit


def lower_bodies(g, geo):
    c = g.c
    locked = set(geo.translated)
    for i in geo.shapes:
        if i == geo.object:
            continue
        if any(np.array_equal(c.mask[i], c.mask[k]) for k in g.knee):
            locked.add(i)
    return sorted(locked & set(geo.shapes))


def find_shift(g, geo, bodies, radius=0.15, pitch=0.005):
    # Cut a grid of horizontal offsets by exact collision constraints.
    # Each failed pose eliminates all offsets having the same crossing.
    w = int(round(radius / pitch))
    xy = np.mgrid[-w : w + 1, -w : w + 1].transpose(1, 2, 0).reshape(-1, 2) * pitch
    d = np.pad(xy, ((0, 0), (0, 1)))
    valid = norm(d) <= radius
    cost = norm(d) ** 2 + 0.04 * norm(g.shift + d) ** 2
    R, P, bounds = geo.transform(g.c.export(g.d.z))
    j = geo.object
    for _ in range(60):
        if not valid.any():
            return None
        index = np.argmin(np.where(valid, cost, np.inf))
        offset = d[index]
        found = False
        for i in bodies:
            X, V = bounds[i]
            Y, W = bounds[j]
            near = np.flatnonzero(
                (np.abs(X + offset - Y) <= V + W + 1.0e-10).all(1) & ~geo.original(i, j)
            )
            if not len(near):
                continue
            Q = tr(R[near, i])
            hits = intersects(
                geo.shapes[i],
                geo.shapes[j],
                Q @ R[near, j],
                mv(Q, P[near, j] - P[near, i] - offset),
            )
            if not hits.any():
                continue
            f = near[np.flatnonzero(hits)[len(np.flatnonzero(hits)) // 2]]
            which = np.flatnonzero(valid)
            U = tr(R[f, i])
            rot = np.broadcast_to(U @ R[f, j], (len(which), 3, 3))
            fail = intersects(
                geo.shapes[i], geo.shapes[j], rot, (P[f, j] - P[f, i] - d[which]) @ R[f, i]
            )
            valid[which[fail]] = False
            valid[index] = False
            found = True
            break
        if not found:
            return offset
    return None


def shank(c, g, k):
    f = g.feet[g.knee.index(k)]
    limb = []
    i = f
    while i != k and i != c.root:
        limb.append(i)
        i = c.par[i]
    cols = [c.bybone[a] for a in limb if a in c.bybone]

    def fk(times, q):
        R = c.rot[times, f]
        p = c.orig[times, f] + g.shift
        for h in limb:
            if h in c.bybone:
                col = c.bybone[h]
                R = R @ exp((c.q0[times, col] - q[..., cols.index(col)])[..., None] * c.local[col])
            R = R @ tr(c.rel[times, h])
            p = p - mv(R, c.off[times, h])
        return R, p

    if i != k or not cols:
        raise ValueError("incomplete lower leg chain")
    return np.array(cols), fk


def bundle(g, geo, k):
    # Rigidly attached covers share the same joints as the lower leg.
    # Their transforms below are constant in all poses.
    c = g.c
    out = []
    for i in geo.shapes:
        if i == geo.object or np.any(c.mask[i] != c.mask[k]):
            continue
        axis = tr(c.rot[0, k]) @ c.rot[0, i] @ geo.axis[i]
        pos = tr(c.rot[0, k]) @ (c.orig[0, i] - c.orig[0, k])
        out.append((i, axis, pos))
    return out


def test_bundle(g, geo, bones, times, R, p, offset):
    hit = np.zeros(len(times), bool)
    for i, axis, pos in bones:
        valid = np.flatnonzero(~geo.original(i, geo.object)[times] & ~hit)
        if not len(valid):
            continue
        U = R[valid] @ axis
        X = mv(R[valid], pos) + p[valid] + offset
        t = times[valid]
        hit[valid] |= intersects(
            geo.shapes[i],
            geo.shapes[geo.object],
            tr(U) @ g.object_rotation[t],
            mv(tr(U), g.o[t] - X),
        )
    return hit


def guard_angles(g, geo, step, lower, upper, delta):
    c = g.c
    for k in g.knee:
        cols, inv = shank(c, g, k)
        bones = bundle(g, geo, k)
        times = np.arange(c.t)
        lo, hi = c.lim[cols].T
        initial = c.q[:, cols]
        # Test axes and corners of nested angular boxes. Once a box hits
        # the object, never reopen that frame on the far side. A 10% margin
        # and the final mesh check also guard against unsampled interiors.
        radius = np.zeros(c.t)
        alive = np.ones(c.t, bool)
        directions = (
            np.array(np.meshgrid(*([[-1.0, 0.0, 1.0]] * len(cols)))).reshape(len(cols), -1).T
        )
        for magnitude in (1.0, 2.0, 3.0, 5.0, 8.0, 12.0):
            r = np.deg2rad(magnitude)
            for direction in directions:
                if not direction.any() or not alive.any():
                    continue
                t = times[alive]
                q = np.clip(initial[t] + r * direction, lo, hi)
                R, p = inv(t, q)
                alive[t] &= ~test_bundle(g, geo, bones, t, R, p, step)
            radius[alive] = r
        lower[:, 6 + cols] = np.maximum(
            lower[:, 6 + cols], delta[:, 6 + cols] - 0.9 * radius[:, None]
        )
        upper[:, 6 + cols] = np.minimum(
            upper[:, 6 + cols], delta[:, 6 + cols] + 0.9 * radius[:, None]
        )


def prepare(g):
    c = g.c
    seed = tc.offset(g)
    trunk = c.par[g.shoulder[0]]
    waist = np.flatnonzero(c.mask[trunk, 6:, 0])
    span = np.r_[0.26, 0.26, 0.17, [0.78] * 3, [1.3] * c.n]
    lower = np.minimum(seed, -span)
    upper = np.maximum(seed, span)
    lower[:, 6:] = np.maximum(lower[:, 6:], np.minimum(0.0, c.lim[:, 0] - c.q0))
    upper[:, 6:] = np.minimum(upper[:, 6:], np.maximum(0.0, c.lim[:, 1] - c.q0))
    for j in waist[1:]:
        lower[:, 6 + j] = np.maximum(lower[:, 6 + j], -0.20)
        upper[:, 6 + j] = np.minimum(upper[:, 6 + j], 0.20)
    for side in gait.sup.SIDES:
        i = c.bybone[c.ix[side + "_hip_roll_link"]]
        low, high = c.lim[i]
        lower[:, i + 6] = np.maximum(
            lower[:, i + 6], np.minimum(0.0, max(low + 0.045, -0.455) - c.q0[:, i])
        )
        upper[:, i + 6] = np.minimum(
            upper[:, i + 6], np.maximum(0.0, min(high - 0.045, 0.455) - c.q0[:, i])
        )
    return seed, waist, lower, upper


def balance(g, add):
    c = g.c
    line = c.P[:, g.shoulder].mean(1) - c.P[:, g.hip].mean(1)
    initial = c.orig[:, g.shoulder].mean(1) - c.orig[:, g.hip].mean(1)
    excess = np.arccos(unit(line)[:, 2].clip(-1.0, 1.0)) - np.maximum(
        np.deg2rad(26.0), np.arccos(unit(initial)[:, 2].clip(-1.0, 1.0)) + np.deg2rad(6.0)
    )
    Jline = 0.5 * sum(c.jac(s, c.P[:, s]) - c.jac(h, c.P[:, h]) for s, h in zip(g.shoulder, g.hip))
    up = unit(np.array([0.0, 0.0, 1.0]) - unit(line) * unit(line)[:, 2:3])
    add(
        (up[:, None] @ Jline) * (excess > 0.0)[:, None, None],
        (norm(line) * excess.clip(0.0))[:, None],
        2400.0,
    )
    com, J = gait.center(g)
    A = g.support[:, :, :2]
    B = g.support[:, :, 2]
    over = mv(A, com[:, :2] - g.shift[None, :2]) + B + 0.008
    add((A @ J[:, :2]) * (over > 0.0)[:, :, None], -over.clip(0.0), 36000.0)


def project(g, geo, iterations=40):
    c = g.c
    bodies = lower_bodies(g, geo)
    # Preserve a previously clean lower-body solution exactly.
    view = geo.transform(c.export(g.d.z))
    if not any(geo.test(view, i, geo.object, ~geo.original(i, geo.object)).any() for i in bodies):
        return c.export(g.d.z)
    step = find_shift(g, geo, bodies)
    if step is None:
        return None
    seed, waist, lower, upper = prepare(g)
    guard_angles(g, geo, step, lower, upper, seed)
    if np.any(lower > upper + 1.0e-9):
        return None
    eye = np.eye(c.d)
    factors = np.r_[[5.0] * 3, [1.4] * 3, [1.0] * c.n]
    W = [v[:, None] * (factors**2) for v in differences(c.t, [0.0, 12.0, 1800.0])]
    W0 = np.r_[[5.0] * 3, [1.5] * 3, [0.7] * c.n]
    skeleton = np.column_stack([np.zeros((c.t, 6)), c.q0])
    reference = g.shift.copy()
    for it in range(iterations):
        g.shift = reference + step * min(1.0, (it + 1.0) / 15.0)
        delta = tc.offset(g)
        H, rhs = ts.fit_band(delta - seed * 0.45 + skeleton * 0.55, W)
        H[0] += (W0**2 + 0.008) * eye
        rhs -= W0**2 * (delta - seed)

        def add(J, e, k):
            H[0][:] += tr(J) @ J * k
            rhs[:] += mv(tr(J), e) * k

        J, e = tc.locks(g)
        add(J, e, min(1.0e6, 900.0 * 1.35**it))
        if it in (10, 19, 27, 33):
            ts.protect_housings(g, geo, waist, lower, upper)
        # Preserve the two distal bend angles, in addition to locking
        # the rigid hand itself, to keep the wrist housing off the object.
        for hand in g.wrist:
            cols = [c.bybone[x] + 6 for x in (hand, c.par[hand]) if x in c.bybone]
            if cols:
                add(eye[cols][None], seed[:, cols] - delta[:, cols], 12.0)
        balance(g, add)
        x = band_step(H, rhs, lower - delta, upper - delta)
        x *= np.minimum(0.75, 0.09 / np.abs(x).max(1, keepdims=True).clip(1.0e-9))
        tc.apply(c, x)
    for _ in range(9):
        J, e = tc.locks(g)
        if np.abs(e).max() < 1.0e-8:
            break
        delta = tc.offset(g)
        x = tc._bounded(tr(J) @ J + eye * 1.0e-6, mv(tr(J), e), lower - delta, upper - delta)
        tc.apply(c, x)
    return c.export(g.d.z)
