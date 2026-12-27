"""Foot-constrained reach correction for residual arm extension limits."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .ease import markers
from .gait import chain, exp, sup
from .material import F, Surface, _bounded, contact_plane, log, mat, mv, norm, tr


def refine(packet, source, flags, scale, probes, model):
    surface = Surface(source["object_vertices"] * F * scale, source["object_faces"])
    c = chain(packet, model)
    object_rotation = mat(packet["objects"][:, 3:7])
    o = packet["objects"][:, :3] * 0.01
    severity = np.zeros(c.t)
    palms = []
    for j, side in enumerate(("left", "right")):
        w = c.ix[side + "_wrist_yaw_link"]
        skin = probes[j].cloud(packet["world"], c.rot)
        x = (skin - o[:, None]) @ object_rotation
        _, gap = markers(surface, x)
        active = flags[:, j]
        amount = np.where(active, gap - 0.003, 0.0)
        severity = np.maximum(severity, np.maximum(-gap - 0.002, amount))
        palms.append((w, (skin - c.orig[:, w, None]) @ c.rot[:, w], gap, active))
    if not np.any(severity > 0.0):
        return packet
    # Distribute the effort over both leg chains. Keep foot transforms
    # prescribed, including for a foot already in swing in the input.
    feet = [sup.foot(packet, model, s)[0] for s in sup.SIDES]
    blend = gaussian_filter1d(
        maximum_filter1d(np.clip(severity / 0.005, 0.0, 1.0), 11), 2.7, truncate=2.5
    )
    f = np.flatnonzero(blend > 0.0)
    trace = blend[f, None]
    initial = c.rootR.copy()
    offset = c.p.copy()
    band = np.r_[[0.024, 0.024, 0.046], [0.056] * 3, [0.18] * c.n]
    low = -trace * band
    high = trace * band
    low[:, 6:] = np.maximum(np.minimum(0.0, c.lim[:, 0] - c.q0[f]), low[:, 6:])
    high[:, 6:] = np.minimum(np.maximum(0.0, c.lim[:, 1] - c.q0[f]), high[:, 6:])
    wgt = np.r_[[1.6, 1.6, 0.72], [0.37] * 3, [0.097] * c.n]
    eye = np.eye(c.d)
    wgt[6:][c.mask[c.par[c.ix["left_shoulder_pitch_link"]], 6:, 0] > 0.0] = 0.21
    for step in range(28):
        c.fk()
        dq = np.column_stack([c.p - offset, log(c.rootR @ tr(initial)), c.q - c.q0])[f]
        H = np.broadcast_to(eye * (wgt**2 + 0.0005), (len(f), c.d, c.d)).copy()
        b = -(wgt**2) * dq

        def impose(J, e, k):
            H[:] += tr(J) @ J * k
            b[:] += mv(tr(J), e) * k

        for bone in feet:
            pose = c.P[:, bone]
            hold = min(20000.0, 14.0 * 1.5**step)
            impose(c.jac(bone, pose)[f], c.orig[f, bone] - pose[f], hold)
            impose(tr(c.X[f] * c.mask[bone]), log(c.rot[f, bone] @ tr(c.R[f, bone])), hold * 0.08)
        for w, local, d, active in palms:
            p = c.P[:, w]
            r = c.R[:, w]
            X = (local[f] @ tr(r[f]) + p[f, None] - o[f, None]) @ object_rotation[f]
            g, x, n = contact_plane(surface, X, np.ones(len(f), bool))
            y = p.copy()
            y[f] = o[f] + mv(object_rotation[f], x)
            J = mv(object_rotation[f], n)[:, None] @ c.jac(w, y)[f]
            # The physical skin only needs a normal displacement, leaving
            # the redundant joints free to follow their original motion.
            target = g.clip(
                np.where(active, -0.0005, d.clip(0.0, 0.012))[f],
                np.where(active, 0.0017, np.inf)[f],
            )
            impose(J, (target - g)[:, None], min(900.0, 3.0 * 1.47**step))
            impose(c.jac(w, p)[f], c.orig[f, w] - p[f], 0.65)
            impose(tr(c.X[f] * c.mask[w]), log(c.rot[f, w] @ tr(r[f])), 0.011)
        D = eye[:6] * 3.5
        D[3:] *= 0.24
        D = np.broadcast_to(D, (len(f), 6, c.d))
        couple = np.where(np.diff(f) == 1, 2.1, 0.0)
        x = sup.coupled(H, b, dq, D, mv(D, dq), couple, low - dq, high - dq, 0.32)
        x *= np.minimum(0.77, 0.045 / np.abs(x).max(1, keepdims=True).clip(1.0e-8))
        c.p[f] += x[:, :3]
        c.rootR[f] = exp(x[:, 3:6]) @ c.rootR[f]
        c.q[f] += x[:, 6:]
    # Remove any remaining support error from damping or clipping at an
    # ankle stop. The zero correction is feasible by construction.
    for step in range(20):
        c.fk()
        residual = []
        jac = []
        for bone in feet:
            p = c.P[:, bone]
            jac.extend((c.jac(bone, p)[f], 0.22 * tr(c.X[f] * c.mask[bone])))
            residual.extend((c.orig[f, bone] - p[f], 0.22 * log(c.rot[f, bone] @ tr(c.R[f, bone]))))
        e = np.column_stack(residual)
        error = norm(e)
        if error.max() < 0.000025:
            break
        J = np.concatenate(jac, axis=1)
        dq = np.column_stack([c.p - offset, log(c.rootR @ tr(initial)), c.q - c.q0])[f]
        h = tr(J) @ J + 0.000002 * eye
        dx = _bounded(h, mv(tr(J), e), low - dq, high - dq)
        if step >= 8:
            dx = np.where((error > 0.000020)[:, None], -0.65 * dq, dx)
        c.p[f] += dx[:, :3]
        c.rootR[f] = exp(dx[:, 3:6]) @ c.rootR[f]
        c.q[f] += dx[:, 6:]
    out = c.export(packet)
    # Orthogonality and leg lengths come from FK. Reject any numerical
    # failure to recover the foot constraints before a packet can publish.
    assert norm(c.P[f][:, feet] - c.orig[f][:, feet]).max() < 0.00035
    assert norm(log(c.R[f][:, feet] @ tr(c.rot[f][:, feet]))).max() < 0.0013
    for field in ("world", "qpos"):
        out[field][blend == 0.0] = packet[field][blend == 0.0]
    return out
