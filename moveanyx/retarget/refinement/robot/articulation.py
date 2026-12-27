"""Fair both arms in physical joint space while constraining the skin.

A Cartesian wrist alone does not constrain the elbow swivel. Minimize
curvature on the complete arm and hand trajectory with a banded solve,
then tighten the tolerance on the held material and free clearance.
"""

import numpy as np
from scipy.linalg import solveh_banded

from ...support_posture import mat, mv, norm, tr
from .box_posture import _Chain, exp
from .ease import markers
from .material import F, Surface, contact_plane


def differences(n, weights):
    # K = sum w[k] D[k].T @ D[k] for nonperiodic finite differences.
    # Store just the central diagonal and its first three lower neighbors.
    out = [np.zeros(n - k) for k in range(min(n, len(weights)))]
    stencil = np.ones(1)
    for order, row in enumerate(out):
        for i in range(order + 1):
            for j in range(i + 1):
                out[i - j][j : j + n - order] += weights[order] * stencil[i] * stencil[j]
        stencil = np.r_[0.0, stencil] - np.r_[stencil, 0.0]
    return out


def blocks(y, B, weights):
    normal = []
    rhs = weights[0][:, None] * y
    for lag, x in enumerate(weights):
        span = len(x)
        normal.append((tr(B[lag:]) @ B[:span]) * x[:, None, None])
        if lag:
            rhs[lag:] += x[:, None] * y[:span]
            rhs[:span] += x[:, None] * y[lag:]
    return normal, -mv(tr(B), rhs)


def constrained_step(H, g, lo, hi):
    rows = np.flatnonzero(np.any((lo != 0.0) | (hi != 0.0), axis=1))
    if not rows.size:
        return np.zeros_like(g)
    a, b = rows[0], rows[-1] + 1
    result = np.zeros_like(g)
    bands = [m[a : b - i] for i, m in enumerate(H) if b - a > i]
    result[a:b] = band_step(bands, g[a:b], lo[a:b], hi[a:b])
    return result


def band_step(H, g, lo, hi):
    n, d = g.shape
    band = np.zeros((d * len(H), n * d))
    i, j = np.tril_indices(d)
    band[i - j, (np.arange(n) * d)[:, None] + j] = H[0][:, i, j]
    for lag, M in enumerate(H[1:], 1):
        i, j = np.indices((d, d))
        band[d * lag + i - j, (np.arange(n - lag) * d)[:, None, None] + j] = M
    active = lo == hi
    fixed = np.where(active, lo, 0.0)
    for _ in range(6):
        rhs = g - mv(H[0], fixed)
        for lag, off in enumerate(H[1:], 1):
            rhs[lag:] -= mv(off, fixed[:-lag])
            rhs[:-lag] -= mv(tr(off), fixed[lag:])
        free = np.pad(~active.ravel(), (0, len(band) - 1))
        window = np.lib.stride_tricks.sliding_window_view(free, len(band)).T
        A = band * window * free[: n * d]
        A[0] += active.ravel()
        step = solveh_banded(
            A,
            np.where(active, fixed, rhs).ravel(),
            lower=True,
            overwrite_ab=True,
            check_finite=False,
        ).reshape(g.shape)
        add = (step < lo - 1.0e-8) | (step > hi + 1.0e-8)
        if not add.any():
            break
        fixed = np.where(add, np.clip(step, lo, hi), fixed)
        active |= add
    return np.clip(step, lo, hi)


class Arm:
    """Arm-only differential FK. The saved pose uses full body FK."""

    def __init__(self, c, side):
        self.c = c
        self.base = c.ix[side + "_shoulder_pitch_link"]
        self.center = c.ix[side + "_wrist_pitch_link"]
        self.tip = c.ix[side + "_wrist_yaw_link"]
        chain = []
        j = self.tip
        while j != c.par[self.base]:
            chain.append(j)
            j = c.par[j]
        self.chain = chain[::-1]
        self.index = [c.bybone[k] for k in self.chain if k in c.bybone]
        self.order = {c.bones[v]: i for i, v in enumerate(self.index)}
        self.q0 = c.q0[:, self.index]
        self.q = self.q0.copy()
        self.lo = np.maximum(self.q0 - 0.72, np.minimum(c.lim[self.index, 0], self.q0))
        self.hi = np.minimum(self.q0 + 0.72, np.maximum(c.lim[self.index, 1], self.q0))
        self.mask = c.mask[self.center, np.array(self.index) + 6, 0]

    def update(self):
        c = self.c
        rot = exp((self.q - self.q0)[..., None] * c.local[self.index])
        for k in self.chain:
            parent = c.par[k]
            c.P[:, k] = c.P[:, parent] + mv(c.R[:, parent], c.off[:, k])
            c.R[:, k] = c.R[:, parent] @ c.rel[:, k]
            if k in self.order:
                c.R[:, k] = c.R[:, k] @ rot[:, self.order[k]]
        self.axis = mv(c.R[:, c.bones[self.index]], c.local[self.index])
        self.origins = c.P[:, c.bones[self.index]]
        self.P = c.P[:, self.tip]
        self.R = c.R[:, self.tip]
        self.W = c.P[:, self.center]

    def jac(self, x):
        return tr(np.cross(self.axis, x[:, None] - self.origins))

    def cartesian(self, p_gain, r_gain, q_gain):
        n, d = self.q.shape
        y = np.concatenate(
            [self.W * p_gain, tr(self.R).reshape(n, 9) * r_gain, self.q * q_gain], axis=1
        )
        dR = np.cross(self.axis[:, :, None], tr(self.R)[:, None]).reshape(n, d, 9)
        # The angular axes operate on columns of R, stacked by column here.
        J = np.concatenate(
            [
                self.jac(self.W) * self.mask * p_gain,
                tr(dR) * r_gain,
                np.broadcast_to(np.eye(d) * q_gain, (n, d, d)),
            ],
            axis=1,
        )
        return y, J


def contact(mesh, x):
    if mesh.solid:
        return contact_plane(mesh, x, np.ones(len(x), bool))
    ids, d = markers(mesh, x)
    y = x[np.arange(len(x)), ids]
    _, _, p = mesh.aabb.squared_distance(mesh.v, mesh.f, np.ascontiguousarray(y))
    return d, y, (y - p) / d[:, None].clip(1.0e-10)


def solve(arm, skin, mesh, object_rotation, o, active):
    c = arm.c
    t = c.t
    local = (skin - c.orig[:, arm.tip, None]) @ c.rot[:, arm.tip]
    d0, patch, _ = contact(mesh, (skin - o[:, None]) @ object_rotation)
    held = o + mv(object_rotation, patch)
    offset = mv(tr(c.rot[:, arm.tip]), held - c.orig[:, arm.tip])
    # Allow a finger to roll but discourage drift off the loaded point.
    lower = np.where(active, -0.0005, np.clip(d0, 0.0, 0.018))
    upper = np.where(active, 0.0018, np.inf)
    arm.update()
    start, _ = arm.cartesian(1.0, 0.085, 0.042)
    identity = np.broadcast_to(np.eye(len(arm.index)), (t, len(arm.index), len(arm.index)))
    # Acceleration penalties are defined on actual angles, not on their
    # deviation from a reference pose which might itself contain a jump.
    weights = differences(t, [0.0, 0.65, 18.0, 12.0])
    for j in range(22):
        arm.update()
        q = arm.q
        y, J = arm.cartesian(1.0, 0.085, 0.042)
        V = J.copy()
        V[:, 3:12] *= 1.45
        V[:, 12:] *= 2.1
        v = y.copy()
        v[:, 3:12] *= 1.45
        v[:, 12:] *= 2.1
        H, rhs = blocks(v, V, weights)
        H[0] += tr(J) @ J + 0.0002 * identity
        rhs -= mv(tr(J), y - start)
        p = arm.P + mv(arm.R, offset)
        B = arm.jac(p)
        delta = held - p
        slip = norm(delta)
        k = active * (
            2.0 + np.minimum(180.0, 1.55**j) * np.clip((slip - 0.00125) / 0.002, 0.0, 1.0)
        )
        H[0] += (tr(B) @ B) * k[:, None, None]
        rhs += mv(tr(B), delta) * k[:, None]
        x = (local @ tr(arm.R) + arm.P[:, None] - o[:, None]) @ object_rotation
        d, u, n = contact(mesh, x)
        row = mv(tr(arm.jac(o + mv(object_rotation, u))), mv(object_rotation, n))
        residual = np.clip(d, lower, upper) - d
        load = (residual != 0.0) * min(3500.0, 4.0 * 1.65**j)
        H[0] += row[:, :, None] * row[:, None, :] * load[:, None, None]
        rhs += row * (load * residual)[:, None]
        step = band_step(H, rhs, arm.lo - q, arm.hi - q)
        arm.q += step * np.minimum(0.8, 0.105 / abs(step).max(axis=1, keepdims=True).clip(1.0e-8))
    c.q[:, arm.index] = arm.q


def refine(packet, source, flags, scale, probes, model):
    if len(flags) < 4:
        return packet
    c = _Chain(
        packet,
        list(zip(model["index"], model["axis"], model["limit"], model["driver"])),
        dict(zip(model["frame_keys"], model["frames"])),
        {},
    )
    c.fk()
    mesh = Surface(source["object_vertices"] * F * scale, source["object_faces"])
    object_rotation = mat(packet["objects"][:, 3:7])
    o = packet["objects"][:, :3] * 0.01
    changed = np.zeros(len(c.names), bool)
    for j, side in enumerate(("left", "right")):
        arm = Arm(c, side)
        skin = probes[j].cloud(packet["world"], c.rot)
        solve(arm, skin, mesh, object_rotation, o, flags[:, j])
        changed |= c.mask[:, 6 + c.bybone[arm.base], 0] > 0.0
    out = c.export(packet)
    out["world"][:, ~changed] = packet["world"][:, ~changed]
    out["qpos"][:, :7] = packet["qpos"][:, :7]
    return out
