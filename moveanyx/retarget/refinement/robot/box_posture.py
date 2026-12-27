"""World-fixed box posture refinement. All geometry is expressed in UE axes, metres.
The packet adapter supplies joint axes, limits, neutral frames and rigid visual hulls.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

IDENTITY = np.eye(3)
F = np.diag([1.0, -1.0, 1.0])
up = IDENTITY[2]


def mv(a, b):
    return (a @ b[..., None])[..., 0]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-9)


def smooth(x, s=2.0):
    return gaussian_filter1d(x, s, axis=0, mode="nearest")


def exp(v):
    return R.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


def log(r):
    return R.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*r.shape[:-2], 3)


def tr(x):
    return x.swapaxes(-1, -2)


def mat(x):
    return R.from_quat(x.reshape(-1, 4)).as_matrix().reshape(*x.shape[:-1], 3, 3)


def _bounded(H, g, lo, hi):
    # Freeze the first bounds hit, then redistribute residuals over remaining DOFs.
    step = np.linalg.solve(H, g[..., None])[..., 0]
    active = np.zeros_like(step, dtype=bool)
    for _ in range(5):
        bad = (step < lo - 1.0e-8) | (step > hi + 1.0e-8)
        if not bad.any():
            break
        active |= bad
        projected = np.where(active, np.clip(step, lo, hi), 0.0)
        M = (
            H * (~active[:, :, None]) * (~active[:, None, :])
            + np.eye(H.shape[1]) * active[:, :, None]
        )
        step = np.linalg.solve(M, np.where(active, projected, g - mv(H, projected))[..., None])[
            ..., 0
        ]
    return np.clip(step, lo, hi)


class _Chain:
    def __init__(self, z, joints, axes, parts):
        self.names = list(z["names"])
        self.ix = {str(name).lower(): i for i, name in enumerate(self.names)}
        self.axis = axes
        self.parts = parts
        self.par = z["parents"].astype(int)
        self.root = next(i for i, b in enumerate(self.names) if b.lower().split("_")[0] == "pelvis")
        self.q0 = z["qpos"][:, 7:].astype(float)
        self.t, self.n = self.q0.shape
        self.d = self.n + 6
        self.bones, self.local, self.lim, self.drivers = map(np.array, zip(*joints))
        if len(self.drivers) != self.n or len(set(self.bones)) != self.n:
            raise ValueError("Expected one physical hinge per driver")
        self.orig = z["world"][..., :3] * 0.01
        self.rot = mat(z["world"][..., 3:7])
        self.R = self.rot.copy()
        self.P = self.orig.copy()
        self.rel = tr(self.rot[:, self.par]) @ self.rot
        self.off = mv(tr(self.rot[:, self.par]), self.orig - self.orig[:, self.par])
        self.X = np.zeros((self.t, self.d, 3))
        self.X[:, 3:6] = IDENTITY
        self.C = np.zeros_like(self.X)
        self.mask = np.zeros((len(self.names), self.d, 1))
        self.mask[self.root, 3:6] = 1.0
        self.bybone = {b: i for i, b in enumerate(self.bones)}
        self.children = range(self.root + 1, len(self.names))
        for b in self.children:
            if not self.root <= self.par[b] < b:
                raise ValueError("Pelvis descendants must be topologically ordered")
            self.mask[b] = self.mask[self.par[b]]
            if b in self.bybone:
                self.mask[b, self.bybone[b] + 6] = 1.0
        self.rootR = self.rot[:, self.root] @ self.bind(self.root)
        self.p = self.orig[:, self.root].copy()
        self.q = self.q0.copy()

    def bind(self, b):
        return self.axis[self.names[b]] @ F

    def fk(self):
        self.P[:, self.root] = self.p
        self.R[:, self.root] = self.rootR @ self.bind(self.root).T
        dr = exp((self.q - self.q0)[..., None] * self.local)
        for b in self.children:
            par = self.par[b]
            self.P[:, b] = self.P[:, par] + mv(self.R[:, par], self.off[:, b])
            self.R[:, b] = self.R[:, par] @ self.rel[:, b]
            if b in self.bybone:
                self.R[:, b] = self.R[:, b] @ dr[:, self.bybone[b]]
        self.X[:, 6:] = mv(self.R[:, self.bones], self.local)
        self.C[:, 3:6] = self.p[:, None]
        self.C[:, 6:] = self.P[:, self.bones]

    def jac(self, b, x):
        j = np.cross(self.X * self.mask[b], x[:, None] - self.C)
        j[:, :3] = IDENTITY
        return tr(j)

    def quat(self, a):
        q = R.from_matrix(a.reshape(-1, 3, 3)).as_quat().reshape(*a.shape[:-2], 4)
        q[1:] *= np.cumprod(
            np.where((q[1:] * q[:-1]).sum(-1, keepdims=True) < 0, -1.0, 1.0), axis=0
        )
        return q

    def export(self, z):
        self.fk()
        out = {k: v.copy() for k, v in z.items()}
        out["world"][:, :, :3] = 100 * self.P
        out["world"][:, :, 3:7] = self.quat(self.R)
        out["qpos"][:, :3] += (self.p - self.orig[:, self.root]) @ F
        out["qpos"][:, 3:7] = self.quat(F @ self.rootR @ F)[:, [3, 0, 1, 2]]
        out["qpos"][:, 7:] = self.q
        return out


def refine_box_posture(z, source, binding, box_lo, box_hi, *, contact_flags=None, iterations=40):
    """Refine a prepared, single-interval, rigid-box push/pull clip.

    z is a mapping of native UE world transforms (cm, xyzw, scale),
    physical qpos (m, wxyz, radians), names, parents and object transforms.
    source contains synchronized original positions, joint_names and object_pos
    in right-handed metres. box_lo and box_hi are the *scaled*, pivot-relative
    UE bounds in metres, including any asymmetry about the pivot.

    binding consists of (ordered physical hinges, link-to-UE frames, convex
    visual vertices in local UE cm). A hinge is a tuple of bone index, unit
    axis in bone coordinates, lower/upper limits and semantic joint name.
    This requires a topological rigid hierarchy with one hinge per driver.
    No transforms are stretched. The original packet is never mutated.

    Source flags [T,2] mark L/R contact. Keep the original wrist track through
    short gaps to avoid regrasping; a side with no active frame follows the
    source arm. If flags are unavailable use a proximity estimate. Split clips
    at contact role changes before calling. Returns (refined packet, audit).
    """
    box_lo = np.asarray(box_lo, dtype=float)
    box_hi = np.asarray(box_hi, dtype=float)
    if box_lo.shape != (3,) or box_hi.shape != (3,) or not np.all(box_hi > box_lo):
        raise ValueError("Expected nonempty local oriented box bounds")
    if iterations < 2:
        raise ValueError("At least two iterations required for wrist continuation")
    if len(source["positions"]) != len(z["world"]) or len(source["object_pos"]) != len(z["world"]):
        raise ValueError("Source and retarget sampling must match")
    if contact_flags is not None:
        contact_flags = np.asarray(contact_flags, dtype=bool)
        if contact_flags.shape != (len(z["world"]), 2):
            raise ValueError("Expected synchronized left/right contact flags")
    c = _Chain(z, *binding)
    T = c.t
    S = dict(zip(source["joint_names"], (source["positions"] @ F).transpose(1, 0, 2)))
    obj = z["objects"][:, :3] * 0.01
    obR = mat(z["objects"][:, 3:7])
    center = obj + mv(obR, (box_lo + box_hi) * 0.5)
    radii = (box_hi - box_lo) * 0.5
    box_top = center[:, 2] + abs(obR[:, 2]) @ radii
    delta = obj - source["object_pos"] @ F
    delta[:, 2] = 0
    lateral = unit(smooth((S["RightArm"] - S["LeftArm"]) * [1, 1, 0], 3))
    fw = np.cross(lateral, up)
    yaw = np.stack((fw, lateral, np.broadcast_to(up, fw.shape)), axis=-1)
    sides = ("left", "right")

    def idx(side, key):
        return c.ix[side + "_" + key + "_link"]

    def span(a, b):
        return np.median(np.linalg.norm(a - b, axis=1))

    def leglen(side):
        hip, knee, ankle = [idx(side, k) for k in ("hip_pitch", "knee", "ankle_roll")]
        return (
            span(c.orig[:, hip], c.orig[:, knee])
            + span(c.orig[:, knee], c.orig[:, ankle])
            + span(c.orig[:, hip], c.orig[:, c.root]) * 0.5
        )

    length = np.mean([leglen(s) for s in sides])
    origin = S["Hips"] + delta
    legs = []
    arms = []
    # A single offset across the clip leaves stride length and stance timing intact.
    # Bound the forward projection of the entire sole against the moving box.
    face = (fw * center).sum(1) - abs(mv(tr(obR), fw)) @ radii
    advance = np.full(T, np.inf)
    for side in sides:
        tag = side.title()
        foot = idx(side, "ankle_roll")
        v = c.parts[side + "_foot"][c.names[foot]] * 0.01
        ankle = S[tag + "Foot"].copy() + delta
        toe = S[tag + "ToeBase"] - S[tag + "Foot"]
        # Near vertical toe vectors have no well-defined horizontal heading.
        # Carry the stance yaw through heel-off instead of flipping the ankle.
        flat = smooth(unit(toe) * [1, 1, 0])
        confidence = np.clip(((flat * fw).sum(1) - 0.15) / 0.47, 0, 1)
        az = smooth(
            confidence
            * np.arctan2((flat * lateral).sum(1), np.maximum(0.15, (flat * fw).sum(1))).clip(
                -0.55, 0.55
            )
        )
        lift = np.maximum(0.0, smooth(ankle[:, 2], 1.0) - np.percentile(ankle[:, 2], 8) - 0.006)
        # Preserve heel lift in swing, damp measured mocap toe jitter at support.
        pitch = np.clip(
            np.arctan2(-toe[:, 2], np.linalg.norm(toe[:, :2], axis=1)) - 0.48,
            -0.25,
            0.85,
        )
        pitch = smooth(pitch, 1.5) * np.minimum(lift / 0.045, 1.0)
        footR = yaw @ exp(az[:, None] * up) @ exp(pitch[:, None] * IDENTITY[1]) @ c.bind(foot).T
        low = (footR[:, 2] @ v.T).min(1)
        ankle[:, 2] = (
            0.003
            - low
            + np.maximum(0.0, lift - np.maximum(0.0, -low + (v @ c.bind(foot))[:, 2].min()))
        )
        max_toe = (mv(tr(footR), fw) @ v.T).max(1)
        advance = np.minimum(advance, face - (ankle * fw).sum(1) - max_toe - 0.035)
        legs.append((foot, ankle, footR, v, idx(side, "knee"), S[tag + "Leg"] + delta))
        wrist = idx(side, "wrist_yaw")
        x = c.orig[:, wrist]
        gap = (abs(mv(tr(obR), x - center)) - radii).max(1)
        active = (
            bool(contact_flags[:, len(arms)].any())
            if contact_flags is not None
            else np.percentile(gap, 25) < 0.125
        )
        free = S[tag + "Hand"] + delta
        finger = unit(S[tag + "HandMiddle1"] - S[tag + "Hand"])
        free[:, 2] = np.maximum(free[:, 2] + 0.035, box_top + 0.105)
        arms.append(
            (
                wrist,
                active,
                idx(side, "elbow"),
                S[tag + "ForeArm"] + delta,
                free,
                finger,
                idx(side, "shoulder_pitch"),
            )
        )
    reach = []
    lateral_goal = []
    for tag, (b, active, el, _, free, _, sh) in zip(("Left", "Right"), arms):
        upper = unit(S[tag + "ForeArm"] - S[tag + "Arm"]) * span(c.orig[:, sh], c.orig[:, el])
        lower = unit(S[tag + "Hand"] - S[tag + "ForeArm"]) * span(c.orig[:, el], c.orig[:, b])
        lateral_goal.append(((S[tag + "Hand"] - S["Head"]) * lateral).sum(1))
        reach.append((upper, lower))
    avg = unit(fw.mean(0))
    goal = origin.copy()
    # Estimate target hip height from measured reach, not the name of the skeleton.
    goal[:, 2] = np.clip((origin[:, 2] - 0.09) * length / 0.83 + 0.07, 0.56 * length, 0.95 * length)
    goal += fw * max(0.0, (0.83 - length) * 0.6)
    desired = []
    for (b, active, *_), (upper, lower) in zip(arms, reach):
        if active:
            desired.append(c.orig[:, b] - upper - lower)
    if desired:
        # Leave enough room for the forearm even when the box expands toward the feet.
        sh_des = np.mean(desired, axis=0)
        sh_ref = (S["LeftArm"] + S["RightArm"]) * 0.5 + delta
        room = np.median(((sh_des - sh_ref) * fw).sum(1))
        room = min(0.0, room)
    else:
        room = 0.0
    advance_m = min(
        max(0.0, (0.83 - length) * 0.65) + room,
        np.min(advance / np.maximum(0.5, fw @ avg)),
    )
    for _, ankle, _, _, _, k in legs:
        ankle += advance_m * avg
        k += advance_m * avg
    goal += avg * min(room, advance_m * 0.5)
    c.p = goal.copy()
    bend = np.arctan2(((S["Head"] - S["Hips"]) * fw).sum(1), S["Head"][:, 2] - S["Hips"][:, 2])
    baseR = yaw @ exp((smooth(bend).clip(0.4, 1.25) - 0.25)[:, None] * IDENTITY[1])
    c.rootR = baseR.copy()
    qref = np.zeros_like(c.q)
    for j, name in enumerate(c.drivers):
        if "hip_pitch" in name:
            qref[:, j] = -1.2
        if "knee" in name:
            qref[:, j] = 0.9
        if "ankle_pitch" in name:
            qref[:, j] = -0.45
        if "waist_pitch" in name:
            qref[:, j] = 0.24
        if "shoulder_pitch" in name:
            qref[:, j] = -1.0
        if "shoulder_roll" in name:
            qref[:, j] = 0.25 * (1 if name.startswith("left") else -1)
        if "elbow" in name:
            qref[:, j] = 0.8
    c.q = qref.copy()

    def region(name):
        for b, v in c.parts[name].items():
            # Extreme vertices in a fixed set of directions for the inner iterations.
            dirs = np.indices((5, 5, 5)).reshape(3, -1) - 2
            yield c.ix[b.lower()], v[np.unique((v @ dirs).argmax(0))] * 0.01

    meshes = {k: list(region(k)) for k in c.parts}
    head_b, head_v = max(meshes["head"], key=lambda item: np.linalg.norm(np.ptp(item[1], axis=0)))
    hc = (head_v.min(0) + head_v.max(0)) * 0.5
    D = np.broadcast_to(np.eye(c.d), (T, c.d, c.d))

    def add(j, e, w):
        J.append(j * w)
        E.append(e * (w[..., 0] if np.ndim(w) == 3 else w))

    def pos(b, x, w):
        add(c.jac(b, c.P[:, b]), x - c.P[:, b], w)

    def orient(b, y, w):
        add(tr(c.X * c.mask[b]), log(y @ tr(c.R[:, b])), w)

    def bound(b, x, normal, required, w):
        add(
            normal[:, None] @ c.jac(b, x),
            required[:, None],
            w * (required > 0)[:, None, None],
        )

    for it in range(iterations):
        c.fk()
        J = []
        E = []
        a = it / (iterations - 1)
        grip = min(1.0, 0.12 + a * 2)
        pin = 1.0 + max(0.0, (a - 0.72) / 0.28) ** 3 * 150.0
        for (b, active, elbow, elref, free, finger, shoulder), (upper, lower) in zip(arms, reach):
            if active:
                pos(b, c.orig[:, b], grip * 12 * pin)
                orient(b, c.rot[:, b], grip * 1.3 * pin)
            else:
                pos(b, free, 2.0)
                direction = (c.R[:, b] @ c.bind(b))[:, :, 0]
                add(
                    tr(np.cross(c.X * c.mask[b], direction[:, None])),
                    finger - direction,
                    0.18,
                )
            pos(elbow, elref, 0.5)
            for i, jj, target in [(shoulder, elbow, upper), (elbow, b, lower)]:
                add(
                    c.jac(jj, c.P[:, jj]) - c.jac(i, c.P[:, i]),
                    target - (c.P[:, jj] - c.P[:, i]),
                    1.4,
                )
            # Shape the elbow without forcing hyperextension when the wrist is pinned.
            chord = c.P[:, b] - c.P[:, shoulder]
            req = np.linalg.norm(upper + lower, axis=1) - np.linalg.norm(chord, axis=1)
            axial = unit(chord)[:, None] @ (c.jac(b, c.P[:, b]) - c.jac(shoulder, c.P[:, shoulder]))
            add(axial, req[:, None], 2.2 * (req > 0)[:, None, None])
            if active:
                along = (c.rot[:, b] @ c.bind(b))[:, :, 0]
                arm = c.P[:, b] - c.P[:, elbow]
                req = 0.36 * np.linalg.norm(arm, axis=1) - (along * arm).sum(1)
                j = (along - 0.36 * unit(arm))[:, None] @ (
                    c.jac(b, c.P[:, b]) - c.jac(elbow, c.P[:, elbow])
                )
                add(j, req[:, None], 1.2 * (req > 0)[:, None, None])
        for b, ankle, y, v, k, kref in legs:
            pos(b, ankle, 4.0 + 5 * a)
            orient(b, y, 0.75 + 0.6 * a)
            pos(k, kref, 0.43)
            # Floor is enforced at the current lowest visual vertex, not at the ankle.
            lowest = c.P[:, b] + mv(c.R[:, b], v[(c.R[:, b, 2] @ v.T).argmin(1)])
            bound(b, lowest, np.broadcast_to(up, lowest.shape), 0.002 - lowest[:, 2], 15.0)
        pos(c.root, goal, 1.2)
        orient(c.root, baseR @ c.bind(c.root).T, 0.21)
        left_shoulder = c.P[:, arms[0][-1]]
        right_shoulder = c.P[:, arms[1][-1]]
        width = span(left_shoulder, right_shoulder)
        add(
            c.jac(arms[1][-1], right_shoulder) - c.jac(arms[0][-1], left_shoulder),
            width * lateral - (right_shoulder - left_shoulder),
            1.75,
        )
        head = c.P[:, head_b] + mv(c.R[:, head_b], hc)
        across = unit(right_shoulder - left_shoulder)
        Jwidth = c.jac(arms[1][-1], right_shoulder) - c.jac(arms[0][-1], left_shoulder)
        jac_axis = (
            (IDENTITY - across[:, :, None] * across[:, None])
            @ Jwidth
            / np.linalg.norm(right_shoulder - left_shoulder, axis=1)[:, None, None]
        )
        for (b, active, *_), side_target in zip(arms, lateral_goal):
            diff = c.P[:, b] - head
            offset = (diff * across).sum(1)
            jac = (
                across[:, None] @ (c.jac(b, c.P[:, b]) - c.jac(head_b, head))
                + diff[:, None] @ jac_axis
            )
            add(jac, (side_target - offset)[:, None], 1.25 if active else 2.5)
        target = S["Head"] + delta + (goal - origin)
        target[:, 2] = np.maximum(target[:, 2], box_top + 0.20)
        add(c.jac(head_b, head), target - head, 1.0)
        for key, parts in meshes.items():
            if key.endswith("_foot"):
                continue
            for b, v in parts:
                normal = np.broadcast_to(up, head.shape) if key == "head" else -fw
                lowest = c.P[:, b] + mv(c.R[:, b], v[(mv(tr(c.R[:, b]), normal) @ v.T).argmin(1)])
                required = (
                    box_top + 0.04 - lowest[:, 2]
                    if key == "head"
                    else (lowest * fw).sum(1) - face + 0.018
                )
                bound(b, lowest, normal, required, 6.0)
        add(D[:, 6:], qref - c.q, 0.042)
        add(D[:, 6:], smooth(c.q, 2) - c.q, 0.38)
        add(
            D[:, 3:6],
            log(exp(smooth(log(c.rootR @ tr(yaw)), 2)) @ yaw @ tr(c.rootR)),
            0.35,
        )
        add(D[:, :3], smooth(c.p, 2) - c.p, 1.5)
        j = np.concatenate(J, axis=1)
        e = np.concatenate(E, axis=1)
        h = tr(j) @ j + D * (0.025 + 0.07 * max(0, 1 - a * 3)) ** 2
        lower = np.maximum(-0.32, c.lim[:, 0] - c.q)
        upper = np.minimum(0.32, c.lim[:, 1] - c.q)
        step = _bounded(
            h,
            mv(tr(j), e),
            np.c_[np.full((T, 6), -0.25), lower],
            np.c_[np.full((T, 6), 0.25), upper],
        )
        t = 0.74 if a < 0.85 else 0.95
        c.p += t * step[:, :3]
        c.rootR = exp(t * step[:, 3:6]) @ c.rootR
        c.q += t * step[:, 6:]
    out = c.export(z)
    if not np.isfinite(out["world"]).all() or not np.isfinite(out["qpos"]).all():
        raise ArithmeticError("Nonfinite solution")
    if (c.q < c.lim[:, 0] - 1e-6).any() or (c.q > c.lim[:, 1] + 1e-6).any():
        raise ArithmeticError("Physical joint limits exceeded")
    report = {"stance_shift_m": float(advance_m), "leg_length_m": float(length)}
    for b, active, elbow, elref, free, finger, shoulder in arms:
        err = np.linalg.norm(c.P[:, b] - c.orig[:, b], axis=1) * 1000
        angle = np.linalg.norm(log(c.R[:, b] @ tr(c.rot[:, b])), axis=1) * 57.296
        report[str(c.names[b])] = (
            {
                "max_mm": float(err.max()),
                "median_mm": float(np.median(err)),
                "max_deg": float(angle.max()),
            }
            if active
            else "free"
        )
    report["joint_step"] = round(abs(np.diff(c.q, axis=0)).max(initial=0.0), 3)
    report["root_step"] = round(np.linalg.norm(np.diff(c.p, axis=0), axis=1).max(initial=0.0), 3)
    return out, report
