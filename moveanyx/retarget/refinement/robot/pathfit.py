"""Fit the exposed material of a stable finger to an observed contact patch."""

import numpy as np

from ...support_posture import coupled
from .ease import fair, markers
from .landmark import at_handoff
from .material import (
    F,
    Surface,
    _Chain,
    contact_plane,
    log,
    mat,
    mv,
    norm,
    smooth,
    tr,
    unit,
)


def streamline(x, active):
    """Redistribute short velocity fluctuations along the observed arm arc.

    The first and last loading samples stay attached to the same points.
    A soft curvature prior damps sawtooth paths through nearly static poses.
    """
    from scipy.ndimage import gaussian_filter1d

    y = x.copy()
    for a, b in np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2):
        if b - a < 3:
            continue
        p = x[a:b]
        s = np.r_[0.0, np.cumsum(norm(np.diff(p, axis=0)))]
        d = np.r_[0.0, np.cumsum(gaussian_filter1d(np.diff(s), 7.0, mode="reflect"))]
        target = np.stack([np.interp(d, s, u) for u in p.T], axis=1)
        q = np.pad(target, ((12, 12), (0, 0)), mode="reflect", reflect_type="odd")
        y[a:b] = gaussian_filter1d(q, 2.1, axis=0)[12:-12]
    return y


def solve(c, side, skin, active, object_rotation, o, surface, point):
    shoulder, wrist, center = [
        c.ix[side + "_" + name + "_link"] for name in ("shoulder_pitch", "wrist_yaw", "wrist_pitch")
    ]
    cols = np.flatnonzero((c.mask[wrist, :, 0] - c.mask[c.par[shoulder], :, 0]) > 0.0)
    joints = cols - 6
    initial = c.q0[:, joints].copy()
    lo = np.maximum(np.minimum(c.lim[joints, 0], initial), initial - 0.38)
    hi = np.minimum(np.maximum(c.lim[joints, 1], initial), initial + 0.38)
    target = o + mv(object_rotation, np.broadcast_to(point, o.shape))
    n = len(active)
    rows = np.arange(n)
    base = c.orig[:, wrist]
    rot = c.rot[:, wrist]
    local = (skin - base[:, None]) @ rot
    X = (skin - o[:, None]) @ object_rotation
    _, d0 = markers(surface, X)
    sep = norm(X - point)
    # Suppress rapid switches between neighbouring phalanges.
    col = np.argmin(0.38 * sep + 0.62 * smooth(sep, 4.0), axis=1)
    offset = local[rows, col]
    # Track a low-pass correction, interpolating into the unconstrained
    # parts of a reach as the active constraints change.
    eye = np.eye(len(joints))
    prefer = streamline(c.orig[:, center], active)
    prefrot = fair(rot)
    for step in range(36):
        # First approach the physical support. Follow with a temporal
        # adjustment around the feasible wrist path, keeping that support.
        finish = np.clip((step - 9) / 8.0, 0.0, 1.0)
        if step == 10:
            c.fk()
            prefer = streamline(c.P[:, center], active)
        c.fk()
        w = c.P[:, wrist]
        v = c.P[:, center]
        r = c.R[:, wrist]
        x = w + mv(r, offset)
        q = c.q[:, joints]
        J = c.jac(wrist, x)[:, :, cols]
        A = tr(c.X[:, cols])
        K = c.jac(center, v)[:, :, cols]
        angle = log(r @ tr(rot)) * (1.0 - finish) + finish * log(r @ tr(prefrot))
        shift = v - prefer
        turn = 0.035 + finish * 0.052
        weight = (active * (0.84 + 0.96 * np.clip((norm(x - target) - 0.002) / 0.004, 0.0, 1.0)))[
            :, None, None
        ]
        follow = 0.020 + finish * 0.055
        H = tr(J) @ J * weight + follow * tr(K) @ K + turn**2 * tr(A) @ A + 0.00026 * eye
        rhs = (
            mv(tr(J), target - x) * weight[:, 0]
            - follow * mv(tr(K), shift)
            - turn**2 * mv(tr(A), angle)
            - 0.00009 * (q - initial)
        )
        Y = (local @ tr(r) + w[:, None] - o[:, None]) @ object_rotation
        sel, g = markers(surface, Y)
        if surface.solid:
            g, m, u = contact_plane(surface, Y, active)
        else:
            m = Y[rows, sel].copy()
            d, _, p = surface.aabb.squared_distance(surface.v, surface.f, m)
            u = unit(m - p)
        y = o + mv(object_rotation, m)
        B = c.jac(wrist, y)[:, :, cols]
        h = mv(tr(B), mv(object_rotation, u))
        amin = np.where(active, -0.00045, np.minimum(0.016, d0))
        amax = np.where(active, np.maximum(0.0018, np.minimum(d0, 0.002)), np.inf)
        b = g.clip(amin, amax) - g
        strength = (b != 0.0) * min(230.0, 1.55**step)
        H += h[:, :, None] * h[:, None, :] * strength[:, None, None]
        rhs += h * (b * strength)[:, None]
        V = np.concatenate([K, (0.085 + 0.112 * finish) * A], axis=1)
        E = np.concatenate([shift, (0.085 + 0.112 * finish) * angle], axis=1)
        delta = coupled(
            H, rhs, q - initial, V, E, np.full(n - 1, 0.9 + finish * 6.8), lo - q, hi - q, 0.00165
        )
        delta *= np.minimum(0.8, 0.060 / np.abs(delta).max(1, keepdims=True).clip(1.0e-8))
        c.q[:, joints] = np.clip(q + delta, lo, hi)
    return shoulder


def refine(packet, source, flags, scale, probes, model):
    surface = Surface(source["object_vertices"] * F * scale, source["object_faces"])
    c = _Chain(
        packet,
        list(zip(model["index"], model["axis"], model["limit"], model["driver"])),
        dict(zip(model["frame_keys"], model["frames"])),
        {},
    )
    object_rotation = mat(packet["objects"][:, 3:7])
    o = packet["objects"][:, :3] * 0.01
    changed = np.zeros(len(c.names), dtype=bool)
    anchor = at_handoff(source, flags)[:, 0] * scale * F
    for j, side in enumerate(("left", "right")):
        active = flags[:, j]
        if active.any():
            skin = probes[j].cloud(packet["world"], c.rot)
            a = solve(c, side, skin, active, object_rotation, o, surface, anchor[j])
            changed |= c.mask[:, 6 + c.bybone[a], 0] > 0.0
    out = c.export(packet)
    out["world"][:, ~changed] = packet["world"][:, ~changed]
    out["qpos"][:, :7] = packet["qpos"][:, :7]
    return out
