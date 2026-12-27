"""Bound residual skin errors with a short, coordinated upper-body correction."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ...support_posture import coupled
from .ease import markers
from .material import (
    F,
    Surface,
    _Chain,
    contact_plane,
    filtered_rotation,
    log,
    mat,
    mv,
    norm,
    tr,
)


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
    wrists = [c.ix[s + "_wrist_yaw_link"] for s in ("left", "right")]
    parents = c.mask[wrists, 6:, 0].sum(0)
    joints = np.flatnonzero(parents > 0.0)
    cols = joints + 6
    waist = parents[joints] > 1
    data = []
    severity = np.zeros(c.t)
    for j, w in enumerate(wrists):
        skin = probes[j].cloud(packet["world"], c.rot)
        local = (skin - c.orig[:, w, None]) @ c.rot[:, w]
        x = (skin - o[:, None]) @ object_rotation
        _, d = markers(surface, x)
        active = flags[:, j]
        rot = c.rot[:, w]
        v = norm(log(rot[1:] @ tr(rot[:-1])))
        onset = np.maximum(np.r_[v, 0], np.r_[0, v])
        amount = np.maximum(-d - 0.00135, np.where(active, d - 0.0029, 0.0))
        severity = np.maximum(severity, np.maximum(amount / 0.0015, (onset - 0.082) / 0.055))
        data.append((w, local, d, active, onset))
    if not np.any(severity > 0.0):
        return packet
    # Limit the waist contribution to the smallest neighborhood required
    # to spread a reach residual. The root, feet and legs remain fixed.
    env = maximum_filter1d(np.clip(severity, 0.0, 1.0), 7)
    env = gaussian_filter1d(env, 2.0, truncate=2.0)
    f = np.flatnonzero(env > 0.0)
    q0 = c.q0[:, joints]
    band = env[:, None] * np.where(waist, 0.085, 0.32)
    lo = np.maximum(q0 - band, np.minimum(q0, c.lim[joints, 0]))
    hi = np.minimum(q0 + band, np.maximum(q0, c.lim[joints, 1]))
    regular = np.where(waist, 0.078, 0.026) ** 2
    eye = np.eye(len(cols))
    for step in range(22):
        c.fk()
        need = min(640.0, 3.0 * 1.4**step)
        q = c.q[:, joints]
        H = np.broadcast_to(eye * (regular + 0.00015), (c.t, len(cols), len(cols))).copy()
        b = -regular * (q - q0)
        gradients = []
        errors = []
        for w, local, d, active, onset in data:
            r = c.R[:, w]
            p = c.P[:, w]
            X = (local[f] @ tr(r[f]) + p[f, None] - o[f, None]) @ object_rotation[f]
            g, x, n = contact_plane(surface, X, np.ones(len(f), bool))
            # Bound both the support error and the clearance of free
            # fingers. An initially detached hand must stay on its side.
            lower = np.where(active, -0.00045, np.clip(d, 0.0, 0.012))[f]
            upper = np.where(active, 0.0019, np.inf)[f]
            residual = np.clip(g, lower, upper) - g
            y = p.copy()
            y[f] = o[f] + mv(object_rotation[f], x)
            J = c.jac(w, y)[:, :, cols]
            h = mv(tr(J[f]), mv(object_rotation[f], n))
            weight = need * (residual != 0.0)
            H[f] += h[:, :, None] * h[:, None, :] * weight[:, None, None]
            b[f] += h * (weight * residual)[:, None]
            alpha = np.clip(maximum_filter1d(onset, 5) - 0.045, 0.0, 0.065)[:, None] / 0.065
            pos = c.orig[:, w]
            aim = pos + alpha * (gaussian_filter1d(pos, 1.15, axis=0) - pos)
            angle = log(r @ tr(c.rot[:, w]))
            angle -= alpha * log(filtered_rotation(c.rot[:, w], 1.4) @ tr(c.rot[:, w]))
            K = c.jac(w, p)[:, :, cols]
            A = tr(c.X[:, cols] * c.mask[w, cols])
            G = np.concatenate([K, 0.135 * A], axis=1)
            E = np.column_stack([p - aim, 0.135 * angle])
            H += tr(G) @ G
            b -= mv(tr(G), E)
            gradients.append(G)
            errors.append(E)
        dx = coupled(
            H,
            b,
            q - q0,
            np.concatenate(gradients, axis=1),
            np.column_stack(errors),
            np.full(c.t - 1, 3.2),
            lo - q,
            hi - q,
            0.012,
        )
        dx *= np.minimum(0.77, 0.04 / np.abs(dx).max(1, keepdims=True).clip(1.0e-8))
        c.q[:, joints] = np.clip(q + dx, lo, hi)
    out = c.export(packet)
    changed = (c.mask[:, cols, 0].sum(1) > 0.0)[None] & (env[:, None] > 0.0)
    out["world"][~changed] = packet["world"][~changed]
    out["qpos"][:, :7] = packet["qpos"][:, :7]
    return out
