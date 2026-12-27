"""Bounded Cartesian fairing of unconstrained reach and withdrawal.

The locked hand frames are Dirichlet constraints. Use the measured hand
surface on the free part to avoid a short cut through the object.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from ...support_posture import coupled, mat, mv, tr
from .box_posture import _Chain, log
from .material import F, Surface, contact_plane, filtered_rotation


def fair(x, active):
    """Smooth a free arc, with one-sided data at the end of contact.

    Account for motion of the carried object without extrapolating an abrupt
    last-frame wrist rotation for the entire approach or withdrawal.
    """
    n = len(x)
    anchor = np.ones(n)
    anchor[[0, -1]] = 200.0
    anchor[active] = 1.0e5
    H = diags(anchor, format="csc")
    for k, (co, w) in enumerate(
        [([-1.0, 1.0], 1.0), ([1.0, -2.0, 1.0], 530.0), ([-1.0, 3.0, -3.0, 1.0], 1800.0)], 1
    ):
        if k >= n:
            continue
        D = diags(co, np.arange(k + 1), shape=(n - k, n), format="csc")
        held = np.convolve(active.astype(float), np.ones(k + 1), "valid")
        weights = np.where(held <= 1, w, 0.004 * w)
        if k == 1:
            # Near a short crop the last observed wrist is still moving.
            # Only use a strong resting condition given time to brake.
            wait = np.array([np.argmax(active), np.argmax(active[::-1])])
            weights[[0, -1]] += 3100.0 * (1 - np.exp(-((wait / 7.0) ** 5)))
        H += D.T @ diags(weights) @ D
    return spsolve(H, anchor[:, None] * x)


def solve(c, side, active, skin, object_rotation, o, surface):
    shoulder, wrist, center = [
        c.ix[side + "_" + tag + "_link"] for tag in ("shoulder_pitch", "wrist_yaw", "wrist_pitch")
    ]
    cols = np.flatnonzero((c.mask[wrist, :, 0] - c.mask[c.par[shoulder], :, 0]) > 0)
    joints = cols - 6
    q0 = c.q0[:, joints]
    free = np.flatnonzero(~active)
    lo = np.maximum(np.minimum(c.lim[joints, 0], q0), q0 - 0.42)
    hi = np.minimum(np.maximum(c.lim[joints, 1], q0), q0 + 0.42)
    lo[active] = hi[active] = q0[active]
    rot = c.rot[:, wrist]
    local = (skin - c.orig[:, wrist, None]) @ rot
    cloud = (skin[free] - o[free, None]) @ object_rotation[free]
    gap = surface.closest(cloud)[0]
    target = np.minimum(gap, 0.020)
    prefer = fair(c.orig[:, center], active)
    direction = filtered_rotation(rot, 2.0)
    direction[active] = rot[active]
    eye = np.eye(len(joints))
    extent = distance_transform_edt(~active)[:, None]
    move = np.minimum(extent * 0.028, 0.42)
    lo = np.maximum(lo, q0 - move)
    hi = np.minimum(hi, q0 + move)
    for step in range(13):
        c.fk()
        w = c.P[:, wrist]
        p = c.P[:, center]
        R = c.R[:, wrist]
        J = c.jac(center, p)[:, :, cols]
        A = tr(c.X[:, cols])
        err = log(direction @ tr(R))
        bias = c.q[:, joints] - q0
        H = tr(J) @ J + 0.016 * tr(A) @ A + 0.00045 * eye
        b = mv(tr(J), prefer - p) + 0.016 * mv(tr(A), err) - 0.00029 * bias
        cloud = (local[free] @ tr(R[free]) + w[free, None] - o[free, None]) @ object_rotation[free]
        # Use a closest point on a real triangle, keeping the original
        # side of the hand free of contact on entry and exit.
        d, x, n = contact_plane(surface, cloud, np.ones(len(free), bool))
        y = w.copy()
        y[free] = o[free] + mv(object_rotation[free], x)
        G = c.jac(wrist, y)[:, :, cols]
        h = mv(tr(G[free]), mv(object_rotation[free], n))
        loss = (target - d).clip(0.0, 0.025)
        mult = np.where(loss > 0.0, min(100.0, 1.8 ** (step + 1)), 0.0)
        H[free] += h[:, :, None] * h[:, None, :] * mult[:, None, None]
        b[free] += h * (mult * loss)[:, None]
        q = c.q[:, joints]
        K = np.concatenate([J, 0.19 * A], axis=1)
        E = np.concatenate([p - prefer, -0.19 * err], axis=1)
        dx = coupled(H, b, q - 0.68 * q0, K, E, np.full(c.t - 1, 7.0), lo - q, hi - q, 0.006)
        dx *= np.minimum(0.82, 0.091 / np.maximum(np.max(np.abs(dx), 1, keepdims=True), 1.0e-9))
        c.q[:, joints] = np.clip(q + dx, lo, hi)
    return shoulder


def refine(packet, source, flags, scale, probes, model):
    if flags.all() or len(flags) < 4:
        return packet
    surface = Surface(source["object_vertices"] * F * scale, source["object_faces"])
    c = _Chain(
        packet,
        list(zip(model["index"], model["axis"], model["limit"], model["driver"])),
        dict(zip(model["frame_keys"], model["frames"])),
        {},
    )
    object_rotation = mat(packet["objects"][:, 3:7])
    o = packet["objects"][:, :3] * 0.01
    changed = np.zeros((c.t, len(c.names)), bool)
    for j, side in enumerate(("left", "right")):
        active = flags[:, j]
        if active.all() or not active.any():
            continue
        skin = probes[j].cloud(packet["world"], c.rot)
        a = solve(c, side, active, skin, object_rotation, o, surface)
        changed |= (~active[:, None]) & (c.mask[:, 6 + c.bybone[a], 0] > 0.0)
    out = c.export(packet)
    out["world"][~changed] = packet["world"][~changed]
    out["qpos"][:, :7] = packet["qpos"][:, :7]
    return out
