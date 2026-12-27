"""Kinematic warm start under persistent grasp and torso-clearance constraints.

Only synchronized motion, geometry and calibrated hinge limits are inputs.
The fixed prop never follows a translated pelvis. The following support pass
is responsible for the feet, so the planar base and yaw may move here.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ...support_posture import coupled, mat, norm
from .box_posture import _Chain, exp, log, mv, tr, unit

F = np.array([1.0, -1.0, 1.0])
FLAT = np.array([1.0, 1.0, 0.0])


def smooth(x, width=2.0):
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def fill(x, valid):
    t = np.arange(len(x))
    return np.stack([np.interp(t, t[valid], col[valid]) for col in x.T], axis=1)


def place(z, s, locations, flags, scale, m):
    if not flags.any():
        return z, dict(active=0)
    c = _Chain(
        z,
        list(zip(m["index"], m["axis"], m["limit"], m["driver"])),
        dict(zip(m["frame_keys"], m["frames"])),
        {},
    )
    c.fk()
    names = s["joint_names"].tolist()

    def pair(tag):
        return [c.ix[side + "_" + tag + "_link"] for side in ("left", "right")]

    def source(tag):
        return s["positions"][:, [names.index(side + tag) for side in ("Left", "Right")]]

    shoulder, elbow, wrist = map(pair, ("shoulder_pitch", "elbow", "wrist_yaw"))
    anchor = locations * scale * F
    R = mat(z["objects"][:, 3:7])
    o = z["objects"][:, :3] * 0.01
    Y = mat(s["object_quat_xyzw"])
    pelvis = ((s["positions"][:, names.index("Hips")] - s["object_pos"])[:, None] @ Y)[:, 0] * F
    chest = ((source("Arm").mean(1) - s["object_pos"])[:, None] @ Y)[:, 0] * F
    origin = c.p.copy()
    initialR = c.rootR.copy()
    interact = flags.any(1)
    hand = (c.P[:, wrist] - o[:, None]) @ R
    src_arm = (source("Hand") - source("ForeArm")) @ Y * F
    arm_len = norm(c.P[:, wrist] - c.P[:, elbow]) + norm(c.P[:, elbow] - c.P[:, shoulder])
    reach = norm(hand - anchor)
    # Interpolate a measured wrist-to-surface offset across a missing grasp.
    # If there is no reliable contact at all, use a terminal hand length
    # along the source forearm rather than inventing a material point.
    targets = np.zeros_like(hand)
    failed = np.zeros_like(flags)
    for j in range(2):
        if not flags[:, j].any():
            continue
        length = np.median(arm_len[:, j])
        local = hand[:, j] - anchor[:, j]
        reliable = flags[:, j] & (reach[:, j] < 0.32 * length)
        failed[:, j] = flags[:, j] & (reach[:, j] > 0.38 * length)
        offset = fill(local, reliable) if reliable.any() else -0.17 * length * unit(src_arm[:, j])
        targets[:, j] = o + mv(R, smooth(fill(anchor[:, j], flags[:, j]) + offset))
    # Use the side of the prop occupied by the source pelvis. Ignore the
    # horizontal exclusion plane when the source is centered over a prop.
    verts = s["object_vertices"] * F
    lo, hi = verts.min(0), verts.max(0)
    center = (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    offset = smooth(pelvis - center, 4.0)
    # Keep a coherent normal when the actor is close to a corner. The
    # correction fades if the person walks around the prop to another side.
    ref = np.median(offset[interact], axis=0)
    side = np.argmax(np.abs(ref[:2]) - half[:2])
    outward = np.broadcast_to(np.eye(3)[side] * np.sign(ref[side]), offset.shape)
    margin = (offset * outward - half * np.abs(outward)).sum(1)
    direction = unit(mv(R, outward) * FLAT)
    edge = o + mv(R, (center + half * outward) * scale)
    allowed = (margin > 0.035) & (np.abs(mv(R, outward)[:, 2]) < 0.55)
    depth = ((origin - edge) * direction).sum(1)
    top = np.array([(verts @ axis).max() for axis in R[:, 2, :]]) * scale + o[:, 2]
    collision = allowed & interact & (origin[:, 2] < top + 0.09) & (depth < 0.08)
    issue = failed.any(1) | collision
    report = dict(
        active=int(issue.sum()), separated=failed.sum(0).tolist(), inside=int(collision.sum())
    )
    if not issue.any():
        return z, report
    width = max(1.0, 0.22 / np.median(np.diff(s["time_seconds"])))
    weight = smooth(maximum_filter1d(issue.astype(float), size=2 * int(2.4 * width) + 1), width)
    weight = np.minimum(1.0, weight * 1.12)
    hand_weight = np.stack(
        [smooth(maximum_filter1d(a.astype(float), size=7), 2.0) for a in flags.T], axis=1
    )
    # Retain observed heading and stand-off relative to the source where
    # possible. Use horizontal displacement only; ground height stays fixed.
    prior = (o + mv(R, pelvis + (scale - 1.0) * center) - origin) * FLAT
    src_sh = o + mv(R, chest + (scale - 1.0) * center)
    safety = smooth(collision.astype(float), width * 0.7)
    required = np.maximum(0.14 - ((origin + prior - edge) * direction).sum(1), 0.0)
    prior += (safety * required)[:, None] * direction
    reference = smooth(origin + prior, width)
    prior = fill((reference - origin) * FLAT, interact)
    # Limit the derivative of the actual body trajectory, even if a seed
    # jumped during the loss of contact.
    used = np.flatnonzero(np.any(c.mask[wrist, 6:, 0], axis=0))
    cols = np.r_[0, 1, 5, 6 + used]
    q0 = c.q0[:, used]
    lo = np.minimum(q0, c.lim[used, 0])
    hi = np.maximum(q0, c.lim[used, 1])
    r = np.zeros(c.t)
    free = np.column_stack([np.ones((c.t, 2)), np.full(c.t, 0.9)])
    rot = np.zeros_like(origin)
    # A single objective for single- and double-handed interaction.
    for _ in range(20):
        c.fk()
        jac, err = [], []

        def add(a, b, w):
            wt = np.broadcast_to(w, (c.t,))
            jac.append(a[:, :, cols] * wt[:, None, None])
            err.append(b * wt[:, None])

        for j, b in enumerate(wrist):
            add(c.jac(b, c.P[:, b]), targets[:, j] - c.P[:, b], hand_weight[:, j] * weight * 9.0)
            add(tr(c.X * c.mask[b]), log(c.rot[:, b] @ tr(c.R[:, b])), 0.10)
        add(c.jac(c.root, c.p), origin + prior * weight[:, None] - c.p, 1.25)
        axis = c.P[:, shoulder].mean(1)
        J = sum(c.jac(b, c.P[:, b]) for b in shoulder) * 0.5
        add(J, (src_sh - axis) * FLAT, weight * 0.80)
        for fraction in (0.0, 0.60, 1.0):
            point = (1.0 - fraction) * c.p + fraction * axis
            d = 0.14 - ((point - edge) * direction).sum(1)
            add(
                direction[:, None] @ ((1.0 - fraction) * c.jac(c.root, c.p) + fraction * J),
                np.maximum(0.0, d[:, None]),
                4.0 * weight * safety * (d > 0.0),
            )
        matrix = np.concatenate(jac, axis=1)
        rhs = np.concatenate(err, axis=1)
        x = np.column_stack([c.p[:, :2] - origin[:, :2], r, c.q[:, used] - q0])
        reg = np.r_[0.12, 0.12, 0.07, np.full(len(used), 0.015)]
        H = tr(matrix) @ matrix + np.eye(len(cols)) * (reg + 0.004)
        g = mv(tr(matrix), rhs) - x * reg
        lower = np.column_stack([-free, lo - q0]) - x
        upper = np.column_stack([free, hi - q0]) - x
        base = np.column_stack([origin[:, :2], np.zeros(c.t), q0])
        traj = x + base
        stopped = weight < 1.0e-5
        lower[stopped] = upper[stopped] = -x[stopped]
        step = coupled(
            H,
            g,
            traj,
            np.zeros((c.t, 1, len(cols))),
            np.zeros((c.t, 1)),
            np.zeros(c.t - 1),
            lower,
            upper,
            2.2,
        )
        step *= np.minimum(0.70, 0.16 / np.maximum(1.0e-9, np.abs(step).max(1)))[:, None]
        c.p[:, :2] += step[:, :2]
        r += step[:, 2]
        rot[:, 2] = r
        c.rootR = exp(rot) @ initialR
        c.q[:, used] += step[:, 3:]
    out = c.export(z)
    for name in ("world", "qpos"):
        out[name][stopped] = z[name][stopped]
    report.update(
        maximum_translation_m=float(norm(c.p - origin).max()),
        yaw_deg=float(np.degrees(np.abs(r)).max()),
        initial_p95_m=float(np.percentile(reach[flags], 95)),
        final_p95_m=float(
            np.percentile(norm((c.P[:, wrist] - o[:, None]) @ R - anchor)[flags], 95)
        ),
    )
    return out, report
