"""Support retargeting with fixed thorax, arms and object trajectory."""

from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.linalg import solve_banded, solveh_banded

SIDES = ("left", "right")
E = np.eye(3)
UP = E[2]


def smooth(x, width=1.5):
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(1e-9, norm(x)[..., None])


def mv(a, x):
    return (a @ x[..., None])[..., 0]


def tr(a):
    return a.swapaxes(-1, -2)


def mat(q):
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def exp(v):
    return (
        Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)
    )


def log(m):
    return (
        Rotation.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(*m.shape[:-2], 3)
    )


def quat(m):
    q = Rotation.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(*m.shape[:-2], 4)
    q[1:] *= np.cumprod(
        np.where((q[1:] * q[:-1]).sum(-1, keepdims=True) < 0, -1, 1), axis=0
    )
    return q


def foot(z, model, side):
    names = list(z["names"])
    if "qpos" in z:
        (key,) = [k for k in model if k.startswith(side + "_foot@")]
        bone = key.split("@")[1]
        return (
            names.index(bone),
            model[key],
            model["frames"][list(model["frame_keys"]).index(bone)]
            @ np.diag([1.0, -1.0, 1.0]),
        )
    ix = names.index(side + "_ankle")
    size = z["world"][:, ix, 7:10]
    if not np.allclose(size, size[:1]):
        raise ValueError("time varying bone scale")
    return ix, model[side + "_points"] * size[0], model[side + "_axes"]


def floor_cm(z, model):
    out = []
    for side in SIDES:
        b, v, _ = foot(z, model, side)
        w = z["world"][:, b]
        out.append(w[:, 2] + (mat(w[:, 3:7])[:, 2] @ v.T).min(axis=1))
    return np.column_stack(out)


def _mechanical_chain(z, ankle):
    # The two ankle axes, knee, and three hip axes share one chain.
    chain = [ankle]
    while len(chain) < 7:
        parent = int(z["parents"][chain[-1]])
        if parent < 0 or parent in chain:
            raise ValueError("incomplete leg chain")
        chain.append(parent)
    return chain


def indices(z, model, side):
    a, _, _ = foot(z, model, side)
    if "qpos" not in z:
        return [
            list(z["names"]).index(k)
            for k in ("pelvis", side + "_hip", side + "_knee", side + "_ankle")
        ]
    chain = _mechanical_chain(z, a)
    return [chain[6], chain[5], chain[2], a]


def source_leg(source, side):
    s = side.title()
    return source["positions"][
        :,
        [
            list(source["joint_names"]).index(k)
            for k in ("Hips", s + "UpLeg", s + "Leg", s + "Foot", s + "ToeBase")
        ],
    ] * [100.0, -100.0, 100.0]


def with_urdf_leg_limits(pose, model, urdf):
    """Rebind a legacy mechanical calibration to the replay rig's leg limits.

    Explicit import only. Native rigs already use their own joint bounds.
    Require the moving link, driver, and signed bind axis to agree before
    using a range. Preserve all non-leg bounds and never edit an archive.
    """
    from xml.etree import ElementTree

    if "qpos" not in pose or not np.array_equal(pose["names"], model["names"]):
        raise ValueError("Expected a matching mechanical pose")
    joints = {}
    for joint in ElementTree.parse(urdf).getroot().findall("joint"):
        child = joint.find("child")
        link = child.get("link") if child is not None else None
        if not link or link in joints:
            raise ValueError("Missing or duplicate URDF child link")
        joints[link] = joint
    basis = dict(zip(model["frame_keys"], model["frames"], strict=True))
    limits = np.array(model["limit"], dtype=float, copy=True)
    for side in SIDES:
        ankle, _, _ = foot(pose, model, side)
        for node in _mechanical_chain(pose, ankle)[:-1]:
            index = list(model["index"]).index(node)
            link = pose["names"][node]
            driver = model["driver"][index]
            joint = joints.get(link)
            parent = int(pose["parents"][node])
            if (
                joint is None
                or joint.get("name") != driver
                or joint.get("type") != "revolute"
                or joint.find("mimic") is not None
                or joint.find("parent") is None
                or joint.find("parent").get("link") != pose["names"][parent]
                or joint.find("limit") is None
                or joint.find("axis") is None
                or link not in basis
            ):
                raise ValueError(f"URDF joint mismatch for {link}")
            axis = np.fromstring(joint.find("axis").get("xyz", ""), sep=" ")
            if axis.shape != (3,) or not np.allclose(
                -basis[link] @ unit(axis), model["axis"][index], atol=1e-5, rtol=0
            ):
                raise ValueError(f"URDF axis mismatch for {link}")
            bounds = joint.find("limit")
            lo, hi = [float(bounds.get(k, "nan")) for k in ("lower", "upper")]
            if not np.isfinite([lo, hi]).all() or not lo < hi:
                raise ValueError(f"Missing or invalid URDF bounds for {link}")
            limits[index] = lo, hi
    # A narrower motion prior can still be useful as a conservative fit
    # near an IK branch switch. Never fall back outside physical bounds.
    prior = np.clip(model["limit"], limits[:, :1], limits[:, 1:])
    disjoint = prior[:, 0] >= prior[:, 1]
    prior[disjoint] = limits[disjoint]
    return dict(model, limit=limits, motion_limit=prior)


def heading_terms(front, target, axes):
    """Signed planar turn and its joint Jacobian, with a vertical-toe guard."""
    xy = front[:, :2]
    turn = np.arctan2(np.cross(front, target)[:, 2], (xy * target[:, :2]).sum(1))
    # d atan2(y, x) / d omega for a unit vector rotated by a world axis.
    lateral = UP - front[:, 2:3] * front
    jac = mv(axes, lateral) / np.maximum(0.25, (xy * xy).sum(1))[:, None]
    return turn, jac


def length(x):
    return np.median(norm(x[:, 1] - x[:, 2]) + norm(x[:, 2] - x[:, 3]))


def support_cm(z, source, model):
    delta = []
    for s in SIDES:
        p = z["world"][:, indices(z, model, s), :3]
        ref = source_leg(source, s)
        delta.append(
            p[:, 0] - p[:, 3] - (ref[:, 0] - ref[:, 3]) * length(p) / length(ref)
        )
    return np.mean(delta, axis=0)[:, :2]


def banded_anchor(x, contact):
    """Fit a planted contact position across each stance. Swing samples decouple."""
    lock = 4000.0 * np.minimum(contact[:-1], contact[1:]) ** 3
    ab = np.zeros((3, len(x)))
    ab[0, 1:] = ab[2, :-1] = -lock
    ab[1] = 1.0 - ab[0] - ab[2]
    return solve_banded((1, 1), ab, x)


def bounded(H, g, lo, hi):
    active = np.zeros_like(g, dtype=bool)
    step = np.linalg.solve(H, g[..., None])[..., 0]
    for _ in range(g.shape[1]):
        bad = (step < lo - 1e-8) | (step > hi + 1e-8)
        if not np.any(bad):
            break
        active |= bad
        fixed = np.where(active, np.clip(step, lo, hi), 0.0)
        A = (
            H * ~active[:, :, None] * ~active[:, None, :]
            + np.eye(g.shape[1]) * active[:, :, None]
        )
        step = np.linalg.solve(A, np.where(active, fixed, g - mv(H, fixed))[..., None])[
            ..., 0
        ]
    return np.clip(step, lo, hi)


def coupled(H, g, q, J, p, plant, lo, hi, damp):
    """Block tridiagonal least squares for joint motion and foot planting."""
    T, n = q.shape
    a = J[:-1]
    b = J[1:]
    w = plant[:, None, None]
    H[:-1] += w * (tr(a) @ a) + damp * EYE(n)
    H[1:] += w * (tr(b) @ b) + damp * EYE(n)
    off = -w * (tr(b) @ a) - damp * EYE(n)
    dv = np.diff(p, axis=0)
    dq = np.diff(q, axis=0)
    g[:-1] += w[:, :, 0] * mv(tr(a), dv) + damp * dq
    g[1:] -= w[:, :, 0] * mv(tr(b), dv) + damp * dq
    # Freeze the bounds actually hit, then re-solve without changing
    # the adjacent-frame terms. Lower band width = two joint blocks.
    active = np.zeros_like(g, dtype=bool)
    fix = np.zeros_like(g)
    ii, jj = np.tril_indices(n)
    di = (np.arange(T) * n)[:, None] + jj
    row = n + np.arange(n)[:, None] - np.arange(n)
    col = np.arange((T - 1) * n).reshape(T - 1, 1, n)
    for _ in range(4):
        M = H * ~active[:, None, :] * ~active[:, :, None] + EYE(n) * active[:, :, None]
        U = off * ~active[1:, :, None] * ~active[:-1, None, :]
        rhs = g - mv(H, fix)
        rhs[1:] -= mv(off, fix[:-1])
        rhs[:-1] -= mv(tr(off), fix[1:])
        ab = np.zeros((2 * n, T * n))
        ab[ii - jj, di] = M[:, ii, jj]
        ab[row, col] = U
        step = solveh_banded(
            ab,
            np.where(active, fix, rhs).ravel(),
            lower=True,
            overwrite_ab=True,
            check_finite=False,
        ).reshape(T, n)
        bad = (step < lo - 1.0e-7) | (step > hi + 1.0e-7)
        if not bad.any():
            break
        active |= bad
        fix = np.where(active, np.clip(step, lo, hi), 0.0)
    return np.clip(step, lo, hi)


class Leg:
    def __init__(self, z, m, s, src):
        a, self.v, self.bind = foot(z, m, s)
        root, h, k, _ = indices(z, m, s)
        w = z["world"]
        self.orig = w[:, :, :3]
        self.rot = mat(w[:, :, 3:7])
        self.damping = 125.0
        self.heading_weight = 0.0
        self.mech = "qpos" in z
        self.T = len(w)
        self.scale = length(self.orig[:, [root, h, k, a]]) / length(src)
        self.src = src
        self.side = s
        self.h, self.k, self.a = h, k, a
        self.root = root
        if self.mech:
            self.j = _mechanical_chain(z, a)[-2::-1]
            self.ids = [list(m["index"]).index(b) for b in self.j]
            self.axes = m["axis"][self.ids]
            self.angles = z["qpos"][:, np.array(self.ids) + 7]
            lo, hi = m["limit"][self.ids].T.copy()
            # Avoid the hyperextension branch when adding knee flexion.
            lo[self.j.index(k)] = max(0.045, lo[self.j.index(k)])
            self.lo = lo - self.angles
            self.hi = hi - self.angles
            self.parent = z["parents"]
        else:
            # Three hip axes, the sagittal knee hinge and a ball ankle.
            self.j = [h, h, h, k, a, a, a]
            self.axes = np.vstack([E, self.bind[:, 1], E])
            thigh = unit(self.orig[:, k] - self.orig[:, h])
            shank = unit(self.orig[:, a] - self.orig[:, k])
            bend = np.arctan2(
                (np.cross(thigh, shank) * mv(self.rot[:, k], self.axes[3])).sum(1),
                (thigh * shank).sum(1),
            )
            self.lo = np.full((self.T, 7), -1.35)
            self.hi = -self.lo
            self.lo[:, 3] = 0.045 - bend
            self.hi[:, 3] = 2.6 - bend
            self.parent = {list(z["names"]).index(s + "_foot"): a}
        self.joints = np.array(self.j)
        self.ki = self.j.index(k)
        self.delta = np.zeros_like(self.lo)
        self.fk()

    def fk(self):
        # Incremental rotations around the *imported* hinges. Fixed shells
        # inherit their parent's rigid correction when exporting.
        d = exp(self.delta[..., None] * self.axes)
        A = np.broadcast_to(E, (self.T, 3, 3))
        t = np.zeros((self.T, 3))
        axis = []
        centers = []
        self.update = {}
        for j, b in enumerate(self.j):
            x = self.orig[:, b]
            p = mv(A, x) + t
            r = A @ self.rot[:, b]
            centers.append(p)
            axis.append(mv(r, self.axes[j]))
            A = r @ d[:, j] @ tr(self.rot[:, b])
            t = p - mv(A, x)
            self.update[b] = (A, t)
        self.X = np.stack(axis, axis=1)
        self.C = np.stack(centers, axis=1)
        self.p = self.C[:, -1]
        self.R = A @ self.rot[:, self.a]

    def write(self, out):
        if self.mech:
            out["qpos"][:, np.array(self.ids) + 7] = self.angles + self.delta
        for b in range(len(out["names"])):
            parent = self.parent[b] if self.mech else self.parent.get(b, -1)
            if b not in self.update and parent in self.update:
                self.update[b] = self.update[parent]
            if b not in self.update:
                continue
            A, t = self.update[b]
            out["world"][:, b, :3] = mv(A, self.orig[:, b]) + t
            out["world"][:, b, 3:7] = quat(A @ self.rot[:, b])

    def jac(self, x):
        return tr(np.cross(self.X, x[:, None] - self.C))

    def lowest(self):
        sel = (self.R[:, 2] @ self.v.T).argmin(1)
        return self.p + mv(self.R, self.v[sel])

    def goals(self, z, source, scale):
        pelvis = self.orig[:, self.root]
        hip, knee, ankle, toe = [self.src[:, i] for i in range(1, 5)]
        feet_z = np.stack((ankle[:, 2], toe[:, 2]), axis=1)
        # Toe-off and heel-strike are both support. A raised toe alone
        # is not evidence of swing.
        gap = (feet_z - np.quantile(feet_z, 0.08, axis=0)).min(axis=1)
        gap = np.maximum(0.0, smooth(gap, 0.9) - 1.2) * self.scale
        stance = np.exp(-0.35 * gap)
        self.gap = gap + (0.28 if self.mech else 0.55)
        self.stance = stance
        horizontal = smooth((toe - ankle) * [1, 1, 0])
        fwd = unit(horizontal)
        self.forward = fwd
        self.direction_confidence = np.clip(
            (norm(horizontal) / np.maximum(norm(toe - ankle), 1e-6) - 0.35) / 0.4, 0, 1
        )
        side = np.cross(UP, fwd)
        flat = np.stack((fwd, side, np.broadcast_to(UP, fwd.shape)), axis=2)
        # Retain sagittal toe-off, but suppress roll on a planted sole.
        neutral = self.R @ self.bind
        pitch = np.arcsin(np.clip(-neutral[:, 2, 0], -0.98, 0.98))
        toe_off = np.clip((ankle[:, 2] - np.quantile(ankle[:, 2], 0.08)) / 10, 0, 1)
        pitch = smooth(pitch * np.maximum(1.0 - stance, 0.85 * toe_off), 1.0)
        # A fixed thorax can place the hip beyond flat-foot reach. Choose
        # toe support continuously there. The heel has a much shorter lever
        # and a solver seeded on it may leave both feet off the floor.
        reach = length(self.orig[:, [self.root, self.h, self.k, self.a]])
        points = self.v @ self.bind
        height = self.orig[:, self.h, 2] - self.gap
        spare = reach - height - points[:, 2].min()
        extend = smooth(
            np.clip((0.02 * reach - spare) / (0.055 * reach), 0.0, 1.0), 1.5
        )
        toe_z = np.clip((-spare + 0.025 * reach) / points[:, 0].max(), 0.0, 0.84)
        pitch = pitch + extend * np.maximum(0.0, np.arcsin(toe_z) - pitch)
        self.goalR = flat @ exp(pitch[:, None] * E[1]) @ self.bind.T
        # Let the feet follow the retargeted pelvis, not object displacement.
        # Preserve a small native offset for variations in hip width.
        aim = pelvis + (ankle - self.src[:, 0]) * self.scale
        err = aim[:, :2] - self.p[:, :2]
        corr = smooth(err, 2.0)
        # A rolling toe should not pin the ankle behind a turning pelvis.
        speed = norm(np.gradient(ankle[:, :2], axis=0))
        self.plant = smooth(stance / (1 + (speed / 1.15) ** 4), 0.75)
        raw = self.p[:, :2] + corr * 0.95
        self.xy = banded_anchor(raw, self.plant)
        # A long plant may span a shift in retargeted hip position. Bias
        # the anchor toward its worst supported portions, rather than let
        # a long static hold force a short approach far off balance.
        for _ in range(6):
            delta = raw - self.xy
            weight = np.clip((norm(delta) / reach - 0.18) / 0.12, 0.0, 1.0) * self.plant
            if not weight.any():
                break
            self.xy += banded_anchor(delta * weight[:, None], self.plant) * 0.95
        self.xy = smooth(self.xy, 1.65)
        self.knee = pelvis + (knee - self.src[:, 0]) * self.scale
        # Excessive reach of the planted leg cannot be corrected by chasing
        # the object with the trunk. Keep a working support base under the
        # hips even when the source leans into a load.
        self.authored = self.xy.copy()
        faithful = np.clip((0.235 * reach - norm(corr)) / (0.095 * reach), 0.0, 1.0)
        extension = norm((ankle - self.src[:, 0])[:, :2]) * self.scale
        self.lean = smooth(
            faithful * np.clip((extension / reach - 0.30) / 0.135, 0, 1), 3.0
        )
        offset = self.xy - pelvis[:, :2]
        limit = reach * (0.47 - 0.16 * self.stance)
        excess = smooth(
            np.maximum(0, norm(offset) - limit)[:, None] * unit(offset), 2.5
        )
        self.xy -= banded_anchor(0.85 * excess, self.plant)
        self.outward = unit(smooth((hip - self.src[:, 0]) * [1, 1, 0], 2.0))
        # During single support bring the stance sole slightly inboard
        # before touchdown. The same floor anchor applies across the plant.
        other = source_leg(source, SIDES[1 - SIDES.index(self.side)])
        swing = other[:, 3, 2] - np.percentile(other[:, 3, 2], 8)
        inward = np.clip((swing - 2.0) / 6.0, 0, 1) * self.plant
        # An off-centre ankle can sit on the *edge* of a shoe. Map the
        # anatomical target to its sole centre in the local transverse axis.
        v = self.v @ self.bind
        y = 0.5 * (v[:, 1].max() + v[:, 1].min())
        width = np.ptp(v[:, 1])
        offset = self.outward[:, :2]
        transverse = side[:, :2] * y
        candidate = self.xy - transverse
        extent = ((candidate - pelvis[:, :2]) * offset).sum(1)
        extra = np.clip(extent - width * 0.40, 0.0, 0.70 * width + 0.75 * abs(y))
        change = offset * (inward * extra * 1.75)[:, None] + transverse
        self.xy -= banded_anchor(smooth(change, 1.2), self.plant)
        self.xy = smooth(self.xy, 1.05)
        # Push a short, stance-wide adjustment back from the projected
        # weight line when the contact patch rolls onto the toe.
        dest = pelvis[:, :2] - 0.55 * points[:, 0].max() * fwd[:, :2]
        correction = dest - self.xy
        correction *= np.minimum(1.0, 0.22 * reach / np.maximum(norm(correction), 1.0))[
            :, None
        ]
        self.xy += banded_anchor(
            smooth(correction * (extend * stance * 0.83)[:, None], 1.3), self.plant
        )
        self.reach = reach
        self.radius = width * 0.5
        self.centre = mv(self.goalR @ self.bind, 0.5 * (v.max(0) + v.min(0)))[:, :2]
        self.ankle_z = self.gap - (self.goalR[:, 2] @ self.v.T).min(1)

    def clear_object(self, z, source, scale):
        # Project the sole envelope away from the nearest separating side
        # of a low box. Do not use a filled bounding box for scanned chairs.
        v = source["object_vertices"] * [100.0, -100.0, 100.0] * float(scale)
        lo = v.min(0)
        hi = v.max(0)
        box = len(v) == 8 and np.minimum(abs(v - lo), abs(v - hi)).max() <= 0.05
        radial = norm(v - (hi + lo) * 0.5)
        sphere = (
            len(v) > 32
            and np.ptp(radial) < 0.005 * radial.mean()
            and np.ptp(hi - lo) < 0.01 * radial.mean()
        )
        if not (box or sphere):
            return
        r = mat(z["objects"][:, 3:7])
        centre = z["objects"][:, :3] + mv(r, (hi + lo) * 0.5)
        half = (hi - lo) * 0.5
        if sphere:
            # Use a stable axis-aligned enclosure even while the object
            # rotates. Test contact against the actual radius below.
            r = np.broadcast_to(E, r.shape)
            half[:] = radial.max()
            self.sphere = radial.max()
        bottom = centre[:, 2] - abs(r[:, 2]) @ half
        level = r[:, :2, :]
        axes = unit(
            np.concatenate(
                (level.transpose(0, 2, 1), np.broadcast_to(np.eye(2), (self.T, 2, 2))),
                axis=1,
            )
        )
        axes = np.concatenate((axes, -axes), axis=1)
        ext = abs(axes @ level) @ half
        # Enclose the foot in an oriented cuboid.
        points = self.v @ self.bind
        axes3 = np.pad(axes, ((0, 0), (0, 0), (0, 1))) @ self.goalR @ self.bind
        ext += abs(axes3) @ (0.5 * np.ptp(points, axis=0)) - axes3 @ (
            0.5 * (points.max(0) + points.min(0))
        )
        dist = mv(axes, self.xy - centre[:, :2]) - ext
        dist[norm(axes) < 0.9] = -1e5
        idx = np.argmax(dist, axis=1)
        margin = dist[np.arange(self.T), idx]
        shift = np.maximum(0.5 - margin, 0) * np.clip(
            (self.gap + 15 - bottom) / 5.0, 0, 1
        )
        self.xy += smooth(axes[np.arange(self.T), idx] * shift[:, None], 2.0)
        self.obstacle = (r, centre, half, bottom)

    def conflict(self):
        """Find a horizontal separating displacement from the final FK.
        A tilted or off-centre shoe may extend past the planned footprint."""
        if not hasattr(self, "obstacle"):
            return None
        r, centre, half, bottom = self.obstacle
        close = (bottom < self.p[:, 2] + 15) & (norm(self.p - centre) < norm(half) + 30)
        frames = np.flatnonzero(close)
        if not len(frames):
            return None
        xyz = (
            self.v @ (tr(self.R[frames]) @ r[frames])
            + mv(tr(r[frames]), self.p[frames] - centre[frames])[:, None]
        )
        depth = (half - abs(xyz)).min(2).max(1)
        if hasattr(self, "sphere"):
            depth = self.sphere - norm(xyz).min(1)
        mask = depth > 0.025
        if not mask.any():
            return None
        frames = frames[mask]
        xyz = xyz[mask]
        # Evaluate both signs of each box plane. Horizontal projection
        # becomes ill-conditioned on a nearly horizontal face.
        dirs = tr(r[frames, :2, :])
        dirs = np.concatenate((dirs, -dirs), 1)
        distance = np.column_stack([half - xyz.min(1), half + xyz.max(1)])
        cost = (distance + 0.65) / np.maximum(norm(dirs), 0.01)
        cost[norm(dirs) < 0.5] = 1.0e5
        axis = cost.argmin(1)
        reach = cost[np.arange(len(axis)), axis]
        delta = unit(dirs[np.arange(len(axis)), axis]) * reach[:, None]
        return frames, delta, depth[mask]

    def avoid(self):
        # Re-plan an entire plant from the deepest intrusion in its window,
        # progressively relaxing the shift during the adjacent swing.
        if not hasattr(self, "obstacle"):
            return
        best = None
        for attempt in range(5):
            conflict = self.conflict()
            if conflict is None:
                return
            frames, delta, depth = conflict
            score = depth.max() + 0.1 * depth.mean()
            if best is None or score < best[0]:
                best = (score, self.delta.copy())
            if attempt == 4:
                break
            drift = np.zeros_like(self.xy)
            avail = np.ones(self.T, dtype=bool)
            for k in np.argsort(-depth):
                f = frames[k]
                if not avail[f]:
                    continue
                a = c = f
                while a > 0 and self.plant[a - 1] > 0.45:
                    a -= 1
                while c + 1 < self.T and self.plant[c + 1] > 0.45:
                    c += 1
                a = max(0, a - 2)
                c = min(self.T, c + 3)
                drift[a:c] = np.where(avail[a:c, None], delta[k], drift[a:c])
                avail[a:c] = False
            self.xy += smooth(drift, 1.65) * 1.15
            self.delta[:] = 0.0
            self.fk()
            self.solve()
        self.delta = best[1]
        self.fk()
        self.clear_rim()

    def clear_rim(self):
        """A saturated squat may not reach the horizontal ankle target.
        Use the support point of the actual foot, including its orientation,
        to clear the box with a small joint-space change over nearby frames."""
        start = self.delta.copy()
        n = self.delta.shape[1]
        affected = np.zeros(self.T, dtype=bool)
        best = None
        for _ in range(18):
            self.fk()
            low = self.lowest()
            conflict = self.conflict()
            score = conflict[2].max() if conflict else 0.0
            if low[:, 2].min() > 0.10 and (best is None or score < best[0]):
                best = (score, self.delta.copy())
                if not conflict:
                    break
            kick = np.zeros_like(self.p)
            if conflict:
                frames, delta, _ = conflict
                kick[frames, :2] = delta
                affected[frames] = True
            direction = unit(kick)
            local = mv(tr(self.R), direction)
            sel = (local @ self.v.T).argmin(1)
            shoe = self.p + mv(self.R, self.v[sel])
            j = mv(tr(self.jac(shoe)), direction)
            z = self.jac(low)[:, 2]
            penalty = 15.0 * (norm(kick) > 0)
            h = (
                80.0 * EYE(n)
                + penalty[:, None, None] * j[:, :, None] * j[:, None, :]
                + 25.0 * z[:, :, None] * z[:, None, :]
            )
            g = (penalty * norm(kick))[:, None] * j + 25.0 * z * (self.gap - low[:, 2])[
                :, None
            ]
            g[~maximum_filter1d(affected, size=11)] = 0.0
            step = bounded(h, g, self.lo - self.delta, self.hi - self.delta)
            self.delta = np.clip(
                self.delta + smooth(step.clip(-0.035, 0.035), 0.95) * 0.75,
                self.lo,
                self.hi,
            )
        self.delta = best[1] if best else start
        self.fk()

    def heading_prior(self, H, g):
        # A flat sole alone permits a large, spurious outward rotation at
        # a saturated hip. Measure heel-to-toe yaw in the calibrated sole
        # frame, not at an assumed joint. Fade out for vertical toes.
        if not self.heading_weight:
            return
        front = self.R @ self.bind[:, 0]
        turn, jac = heading_terms(front, self.forward, self.X)
        visible = np.clip((norm(front[:, :2]) - 0.35) / 0.4, 0, 1)
        gain = (self.heading_weight * self.reach * self.direction_confidence * visible) ** 2
        gain *= self.stance
        H += gain[:, None, None] * jac[:, :, None] * jac[:, None, :]
        g += (gain * turn)[:, None] * jac

    def solve(self):
        n = self.delta.shape[1]
        base = self.angles if self.mech else np.zeros_like(self.delta)
        if self.mech:
            # Work from the flexed branch even for a stored solution with a
            # saturated, twisted hip. The incoming root is never reoriented.
            self.delta = -base.copy()
            self.delta[:, self.ki] += 0.8
            self.delta[:, 0] -= 0.55
        if self.mech:
            # In a deep squat a flat sole requires the knees to open. Start
            # on that branch instead of letting a singular knee pick a side.
            ratio = self.orig[:, self.h, 2] / length(
                self.orig[:, [self.root, self.h, self.k, self.a]]
            )
            self.low = np.clip((0.55 - ratio) / 0.20, 0, 1)
            opening = np.sign((self.lo + self.hi + 2 * base)[:, 1])
            self.delta[:, 1] += 0.55 * self.low * opening
            self.delta[:, 2] += 0.45 * self.low * opening
            self.delta[:, self.ki] += 1.55 * self.low
            self.delta[:, 0] -= 1.75 * self.low
            self.wide = self.delta[:, 1:3] + base[:, 1:3]
        self.delta = np.clip(self.delta, self.lo, self.hi)
        for it in range(19):
            self.fk()
            low = self.lowest()
            pjac = self.jac(self.p)
            knee = self.C[:, self.ki]
            kjac = self.jac(knee)
            kjac[:, :, self.ki :] = 0.0
            # Couple sole angle and height early, then enforce the real
            # lowest vertex instead of a fixed ankle-to-floor offset.
            wz = 1.65 if it < 8 else 3.0
            if it < 6:
                h = self.ankle_z - self.p[:, 2]
                hj = pjac[:, 2:3]
            else:
                h = self.gap - low[:, 2]
                hj = self.jac(low)[:, 2:3]
            J = np.concatenate(
                (pjac[:, :2], hj * wz, tr(self.X) * 10.0, kjac * 0.25), axis=1
            )
            res = np.column_stack(
                (
                    self.xy - self.p[:, :2],
                    h * wz,
                    10.0 * log(self.goalR @ tr(self.R)),
                    0.25 * (self.knee - knee),
                )
            )
            H = tr(J) @ J + EYE(n) * 20.0
            g = mv(tr(J), res) - self.delta * 2.0
            if self.mech:
                self.heading_prior(H, g)
                # Regularize hip roll and yaw near the folded singularity.
                w = self.low * 480
                H[:, 1:3, 1:3] += w[:, None, None] * EYE(2)
                g[:, 1:3] += w[:, None] * (
                    self.wide - base[:, 1:3] - self.delta[:, 1:3]
                )
            if it < 6:
                step = bounded(H, g, self.lo - self.delta, self.hi - self.delta)
            else:
                lock = 135.0 * np.minimum(self.plant[:-1], self.plant[1:]) ** 3
                step = coupled(
                    H,
                    g,
                    base + self.delta,
                    pjac[:, :2],
                    self.p[:, :2],
                    lock,
                    self.lo - self.delta,
                    self.hi - self.delta,
                    self.damping,
                )
            step /= np.maximum(1.0, np.max(abs(step), axis=1, keepdims=True) / 0.34)
            self.delta += step * 0.78
        self.delta = np.clip(smooth(base + self.delta, 0.55) - base, self.lo, self.hi)
        self.repair()

    def settle(self):
        # Enforce all four regions of the contact patch together. A single
        # vertex Jacobian can reverse sign between the inner and outer edges
        # when the knees are at their limits.
        base = self.angles if self.mech else np.zeros_like(self.delta)
        p0 = self.p.copy()
        x0 = base + self.delta
        level = self.lowest()[:, 2]
        affected = maximum_filter1d(
            np.clip(np.maximum((0.18 - level) * 3, level - self.gap - 0.5), 0, 1),
            size=11,
        )
        n = self.delta.shape[1]
        for it in range(30):
            self.fk()
            zz = self.R[:, 2] @ self.v.T + self.p[:, None, 2]
            support = zz.min(axis=1)
            if it > 5 and support.min() > 0.12 and (support - self.gap).max() < 1.0:
                break
            # Linearize a soft hinge residual for every penetrating vertex.
            # Use local first/second moments rather than [T,V,dof] storage.
            depth = np.maximum(0.0, 0.38 - zz)
            weight = np.minimum(1.0, depth * 20)
            coords = np.column_stack((self.v, np.ones(len(self.v))))
            moments = (
                weight @ (coords[:, :, None] * coords[:, None, :]).reshape(-1, 16)
            ).reshape(-1, 4, 4)
            j = np.concatenate(
                (tr(np.cross(UP, self.X) @ self.R), self.jac(self.p)[:, 2:3]), axis=1
            )
            vres = (weight * depth) @ coords
            pj = self.jac(self.p)[:, :2]
            # Penalize additional under-floor depth much more than drift.
            importance = np.minimum(20 + it * it * 12, 5000) / np.maximum(
                1.0, weight.sum(1)
            )
            H = (
                tr(pj) @ pj
                + importance[:, None, None] * (tr(j) @ moments @ j)
                + EYE(n) * 50
            )
            g = (
                mv(tr(pj), p0[:, :2] - self.p[:, :2])
                + mv(tr(j), vres) * importance[:, None]
                + (x0 - (base + self.delta)) * 24
            )
            # A support leg that is too short needs the opposite constraint.
            # Roll the toe onto the floor without lowering the locked torso.
            air = np.maximum(0, support - self.gap - 0.1)
            jh = self.jac(self.lowest())[:, 2]
            gain = np.clip(air * 3, 0, 1) * np.minimum(3 + it, 22)
            H += gain[:, None, None] * jh[:, :, None] * jh[:, None, :]
            g -= jh * (gain * air)[:, None]
            if self.mech:
                self.heading_prior(H, g)
            lock = 0.8 + 130.0 * np.minimum(self.plant[:-1], self.plant[1:]) ** 2
            step = coupled(
                H,
                g,
                base + self.delta,
                pj,
                self.p[:, :2],
                lock,
                self.lo - self.delta,
                self.hi - self.delta,
                self.damping,
            )
            step /= np.maximum(1.0, np.max(abs(step), axis=1, keepdims=True) / 0.12)
            self.delta += step * 0.70
        alpha = smooth(affected, 1.2)[:, None]
        self.delta = alpha * self.delta + (1 - alpha) * (x0 - base)
        self.fk()

    def repair(self):
        self.fk()
        low = self.lowest()[:, 2]
        if low.min() < -0.1 or (low - self.gap).max() > 1.5:
            self.settle()
        for _ in range(45):
            self.fk()
            low = self.lowest()
            residual = np.maximum(0.12 - low[:, 2], 0)
            if residual.max() < 0.002:
                break
            j = self.jac(low)[:, 2]
            j[:, self.ki + 1 :] *= 0.5
            free = np.where(j > 0, self.hi - self.delta, self.delta - self.lo) > 1e-6
            j *= free
            step = j * (residual / np.maximum((j * j).sum(axis=1), 0.1))[:, None]
            self.delta = np.clip(self.delta + step.clip(-0.12, 0.12), self.lo, self.hi)

    def soften_switch(self):
        """Resolve angular jumps near a folded hip, holding the foot path.

        Couple neighboring ankle corrections, then blend only around fast
        transitions. Keep a correction only if the peak drops, clearance is
        retained and extra ankle travel is bounded relative to leg length.
        """
        if not self.mech:
            return
        start = self.delta.copy()
        q = self.angles + start
        arc = abs(np.diff(q, axis=0)).max(axis=1)
        if arc.max() <= 0.50:
            return
        region = maximum_filter1d(np.r_[arc, 0] > 0.45, size=15)
        p = self.p.copy()
        low = self.lowest()[:, 2]
        best = start
        speed = arc.max()
        for weight in (550.0, 2700.0):
            self.delta = start.copy()
            for it in range(24):
                self.fk()
                sole = self.lowest()
                z = self.jac(sole)[:, 2]
                pj = self.jac(self.p)[:, :2]
                gain = 85.0 + it
                H = (
                    tr(pj) @ pj
                    + EYE(z.shape[1]) * 90
                    + gain * z[:, :, None] * z[:, None, :]
                )
                g = (
                    mv(tr(pj), p[:, :2] - self.p[:, :2])
                    + gain * (low - sole[:, 2])[:, None] * z
                    + 25.0 * (start - self.delta)
                )
                # Couple corrections of successive ankle samples to avoid
                # introducing slip during the transition.
                lock = 12 + 30.0 * np.minimum(self.plant[:-1], self.plant[1:]) ** 3
                step = coupled(
                    H,
                    g,
                    self.angles + self.delta,
                    pj,
                    self.p[:, :2] - p[:, :2],
                    lock,
                    self.lo - self.delta,
                    self.hi - self.delta,
                    weight,
                )
                step /= np.maximum(1.0, np.max(abs(step), axis=1, keepdims=True) / 0.18)
                self.delta += step * 0.76
            alpha = smooth(region.astype(float), 1.6)[:, None]
            self.delta = start + (self.delta - start) * alpha
            self.fk()
            for _ in range(24):
                bot = self.lowest()
                r = np.maximum(0.16 - bot[:, 2], 0)
                if r.max() < 0.01:
                    break
                j = self.jac(bot)[:, 2]
                j *= np.where(j > 0, self.hi - self.delta, self.delta - self.lo) > 1e-6
                adj = j * (r / np.maximum((j * j).sum(axis=1), 0.1))[:, None]
                self.delta = np.clip(
                    self.delta + adj.clip(-0.08, 0.08), self.lo, self.hi
                )
                self.fk()
            gap = self.lowest()[:, 2]
            jump = abs(np.diff(self.angles + self.delta, axis=0)).max()
            if (
                jump < speed
                and gap.min() >= 0.10
                and (gap - low).max() < 1.0
                and norm(self.p - p).max() < 0.16 * self.reach
                and norm(np.diff(self.p[:, :2] - p[:, :2], axis=0)).max()
                < 0.045 * self.reach
                and self.conflict() is None
            ):
                best = self.delta.copy()
                speed = jump
                if jump < 0.40:
                    break
        self.delta = best
        self.fk()

    def ground_support(self, active):
        """Close residual support gaps near joint limits without shifting
        the locked torso or bending a knee through its extension stop."""
        active = maximum_filter1d(active, size=5)
        for _ in range(24):
            self.fk()
            low = self.lowest()
            error = np.where(
                active, np.maximum(low[:, 2] - np.maximum(0.55, self.gap), 0.0), 0.0
            )
            error -= np.maximum(0.18 - low[:, 2], 0.0)
            if np.max(abs(error)) < 0.03:
                break
            j = self.jac(low)[:, 2]
            # Minimum-effort normal correction with tangential damping.
            pj = self.jac(self.p)[:, :2]
            H = (
                tr(pj) @ pj
                + EYE(j.shape[1]) * 65.0
                + 20.0 * j[:, :, None] * j[:, None, :]
            )
            step = bounded(
                H,
                -20.0 * error[:, None] * j,
                self.lo - self.delta,
                self.hi - self.delta,
            )
            step = step.clip(-0.05, 0.05)
            self.delta = np.clip(
                self.delta + smooth(step, 0.8) * 0.6 + step * 0.2, self.lo, self.hi
            )
        self.fk()


@lru_cache(None)
def EYE(n):
    return np.eye(n)


def stats(z, source, m):
    floor = floor_cm(z, m)
    support = norm(support_cm(z, source, m))
    return dict(
        min_foot_cm=float(floor.min()),
        buried_frames=int((floor.min(1) < 0).sum()),
        both_above_3cm=int((floor.min(1) > 3).sum()),
        support_p95_cm=float(np.percentile(support, 95)),
        support_max_cm=float(support.max()),
        support_over_15cm=int((support > 15.0).sum()),
    )


def align_base(z, source, m):
    """Redistribute torso tilt into available lumbar motion, by inverse FK.
    Hold the thorax and its entire subtree bit-exact in world coordinates."""
    if "qpos" not in z:
        return z
    w = z["world"]
    names = list(z["names"])
    root = indices(z, m, SIDES[0])[0]

    # The LCA of the upper arms is the fixed end of the trunk.
    def ancestors(s):
        j = next(
            i for i, k in enumerate(names) if k.lower().startswith(s + "_shoulder_")
        )
        a = []
        while j != root:
            if j < 0:
                raise ValueError("shoulder not connected")
            a.append(j)
            j = int(z["parents"][j])
        return a

    left = ancestors("left")
    right = ancestors("right")
    chain = [j for j in left if j in right]
    if not chain:
        return z
    locked = chain[0]
    ids = [list(m["index"]).index(b) for b in chain]
    q = z["qpos"][:, np.array(ids) + 7]
    lo, hi = m["limit"][ids].T
    R = mat(w[..., 3:7])
    P = w[..., :3]
    mirror = np.diag([1.0, -1.0, 1.0])
    bind = m["frames"][list(m["frame_keys"]).index(names[root])] @ mirror
    r0 = R[:, root] @ bind
    src = [source_leg(source, side) for side in SIDES]
    lateral = unit(smooth((src[1][:, 1] - src[0][:, 1]) * [1, 1, 0], 2.0))
    frame = np.stack(
        (np.cross(lateral, UP), lateral, np.broadcast_to(UP, lateral.shape)), axis=2
    )
    # Keep natural hip sway. Dampen severe roll or pitch without changing
    # the upper body lean toward the object.
    offset = log(tr(frame) @ r0)
    span = np.array([0.11, 0.28, 0.23])
    target = frame @ exp(smooth(span * np.tanh(offset / span), 1.5))
    axis = mv(R[:, chain], m["axis"][ids])

    def backward(d):
        turns = exp(-axis * d[..., None])
        A = np.broadcast_to(E, r0.shape)
        t = np.zeros_like(P[:, root])
        axes = []
        frames = {}
        for i, b in enumerate(chain):
            axes.append(mv(A, -axis[:, i]))
            T = A @ turns[:, i]
            t = t + mv(A - T, P[:, b])
            A = T
            frames[int(z["parents"][b])] = (A, t)
        return A, np.stack(axes, axis=2), frames

    d = np.zeros_like(q)
    # In a strongly flexed posture, minimizing the rotational distance
    # alone trades flexion for roll and leaves the hips at very different
    # heights. Align the physical axle of the hips with the source first.
    rolled = smooth(np.clip((0.52 - r0[:, 2, 2]) / 0.50, 0.0, 1.0), 1.5)
    for i in range(7):
        A, J, _ = backward(d)
        g = mv(tr(J), log(target @ tr(A @ r0))) - d * 0.05
        H = tr(J) @ J + 0.07 * EYE(len(ids))
        axle = (A @ r0)[:, :, 1]
        jac = tr(np.cross(tr(J), axle[:, None, :]))
        H += rolled[:, None, None] * 6.0 * (tr(jac) @ jac)
        g += rolled[:, None] * 6.0 * mv(tr(jac), lateral - axle)
        step = bounded(H, g, lo - q - d, hi - q - d)
        d += step * 0.85
    d = np.clip(smooth(q + d, 1.0) - q, lo - q, hi - q)
    A, _, frames = backward(d)
    out = dict(z, world=w.copy(), qpos=z["qpos"].copy())
    for j, par in enumerate(z["parents"]):
        if j == locked:
            continue
        if j not in frames and par in frames:
            frames[j] = frames[par]
        if j not in frames:
            continue
        B, t = frames[j]
        out["world"][:, j, :3] = mv(B, P[:, j]) + t
        out["world"][:, j, 3:7] = quat(B @ R[:, j])
    out["qpos"][:, :3] += (out["world"][:, root, :3] - P[:, root]) @ mirror * 0.01
    out["qpos"][:, 3:7] = quat(mirror @ A @ r0 @ mirror)[:, [3, 0, 1, 2]]
    out["qpos"][:, np.array(ids) + 7] = q + d
    return out


def coordinate(legs, z, source, scale):
    """Plan a common base of support, then separate the swinging shoe.
    Lateral widening is assigned to the unloaded leg before foot lock."""
    a, b = legs
    direction = unit((b.src[:, 1] - a.src[:, 1])[:, :2])
    forward = np.column_stack([direction[:, 1], -direction[:, 0]])
    # When both legs are planted, bring the stance under the upper body.
    # Keep considerable margin for the deliberate forward lean of a push.
    pelvis = a.orig[:, a.root, :2]
    shoulder_ids = [
        i
        for i, n in enumerate(z["names"])
        if str(n).lower().endswith(("_shoulder", "_shoulder_pitch_link"))
    ]
    if len(shoulder_ids) == 2:
        chest = a.orig[:, shoulder_ids].mean(1)
        shoulders = chest[:, :2]
        torso = pelvis + 0.28 * (shoulders - pelvis)
        heel = 0.5 * (a.xy + a.centre + b.xy + b.centre)
        error = ((torso - heel) * forward).sum(1)
        correction = np.clip(error - 0.075 * a.reach, 0, 0.08 * a.reach)
        advance = smooth(forward * (correction * a.stance * b.stance)[:, None], 2.0)
        for leg in legs:
            leg.xy += banded_anchor(advance, leg.plant)
        # When the rib cage folds below the hips, plan support beneath
        # the trunk as it descends. Anticipate the loading direction across
        # the double-support interval instead of chasing it at impact.
        dip = np.clip((a.orig[:, a.root, 2] - chest[:, 2]) / (a.reach * 0.20), 0.0, 1.0)
        error = torso - 0.5 * (a.xy + b.xy)
        correction = (
            unit(error)
            * np.clip(norm(error) - a.reach * 0.06, 0.0, a.reach * 0.2)[:, None]
        )
        for leg in legs:
            leg.xy += banded_anchor(
                smooth(correction * (dip * a.stance * b.stance)[:, None], 1.8) * 1.5,
                leg.plant,
            )
    # Preserve a deliberate lunge if the incoming feet already follow
    # the body in the same way as the source.
    stride = norm(a.authored + b.authored - 2 * pelvis) / 2.0
    lean = np.maximum(a.lean, b.lean) * smooth(
        np.clip((stride / a.reach - 0.22) / 0.085, 0.0, 1.0), 2.0
    )
    if lean.max() < 0.40:
        lean[:] = 0.0
    for leg in legs:
        leg.xy += lean[:, None] * (leg.authored - leg.xy)
    relative = b.xy + b.centre - a.xy - a.centre
    lateral = (relative * direction).sum(1)
    longitudinal = abs((relative * forward).sum(1))
    extra = np.maximum(0, a.radius + b.radius + 1.0 - lateral)
    extra *= np.clip((0.35 * a.reach - longitudinal) / (0.15 * a.reach), 0, 1)
    # Do not undo intentional cross-steps by swapping the foot order.
    extra *= np.clip(1.0 + lateral / 12.0, 0.0, 1.0)
    share = (b.plant + 0.05) / (a.plant + b.plant + 0.1)
    for leg, weight in ((a, -share), (b, 1.0 - share)):
        leg.xy += banded_anchor(
            smooth(direction * (extra * weight)[:, None], 1.4), leg.plant
        )
        leg.clear_object(z, source, scale)


def demand(legs, z, *, grounded=False):
    # Horizontal proxy for the load line. The directional support function
    # uses the near-floor envelope, so a shoe up on its toe gets no heel
    # support. The correction is weighted by the double-support signal.
    a, b = legs
    shoulders = [
        i
        for i, n in enumerate(z["names"])
        if str(n).lower().endswith(("_shoulder", "_shoulder_pitch_link"))
    ]
    pelvis = a.orig[:, a.root, :2]
    chest = a.orig[:, shoulders, :2].mean(1) if len(shoulders) == 2 else pelvis
    line = pelvis + 0.27 * (chest - pelvis)
    theta = np.arange(16) * (np.pi / 8)
    directions = np.column_stack([np.cos(theta), np.sin(theta)])
    gap = np.full((a.T, len(theta)), 1e3)
    for leg in legs:
        for start in range(0, a.T, 40):
            ix = slice(start, start + 40)
            v = leg.v @ tr(leg.R[ix]) + leg.p[ix, None, :]
            floor = v[:, :, 2]
            rim = floor <= (
                2.0 if grounded else np.maximum(floor.min(1, keepdims=True) + 1.35, 1.7)
            )
            err = (line[ix, None, :] - v[:, :, :2]) @ directions.T
            err[~rim] = 1.0e3
            gap[ix] = np.minimum(gap[ix], err.min(1))
    critical = gap.argmax(1)
    dist = gap.max(1)
    return dist, directions[critical] * np.maximum(dist, 0.0)[:, None]


def _support_offset(legs):
    """Pelvis relative to the ankle midpoint, minus the scaled source."""
    return 0.5 * sum(
        (leg.src[:, 3, :2] - leg.src[:, 0, :2]) * leg.scale
        + leg.orig[:, leg.root, :2] - leg.p[:, :2]
        for leg in legs
    )


def recover(legs, z):
    """Look for a persistent offset between the supporting ankles and the
    upper body. Do not adjust a rolling single support impulse."""
    a, b = legs
    shoulders = [
        i
        for i, n in enumerate(z["names"])
        if str(n).lower().endswith(("_shoulder", "_shoulder_pitch_link"))
    ]
    if len(shoulders) != 2:
        return
    pelvis = a.orig[:, a.root, :2]
    chest = a.orig[:, shoulders, :2].mean(1)
    line = pelvis + 0.30 * (chest - pelvis)
    deviation = _support_offset(legs)
    contact = a.plant * b.plant
    dip = (a.orig[:, a.root, 2] - a.orig[:, shoulders, 2].mean(1)) / a.reach
    bias = line - 0.5 * (a.p[:, :2] + b.p[:, :2])
    strength = np.minimum(norm(deviation), norm(bias))
    sustained = smooth(strength / a.reach * contact, 4.0)
    if sustained.max() < 0.12:
        return
    # Qualify a correction by sustained distance outside the sole patches.
    # Brief gait transitions and a natural forward stride need no re-plan.
    dist, _ = demand(legs, z)
    pressure = smooth(np.clip(dist / a.reach, 0.0, 0.18) * contact, 4.0)
    # In a crouch, the arms and head can reach well past the upper
    # trunk. Anticipate this only when both support and source disagree.
    pressure += np.clip((sustained - 0.17) * 0.55, 0.0, 0.04) * np.clip(dip * 3.0, 0, 1)
    if pressure.max() < 0.05:
        return
    risk = smooth(np.clip((strength / a.reach - 0.12) / 0.055, 0, 1) * contact, 2.0)
    risk *= np.clip((maximum_filter1d(sustained, size=13) - 0.09) / 0.045, 0.0, 1.0)
    risk *= np.clip((maximum_filter1d(pressure, size=19) - 0.035) / 0.035, 0.0, 1.0)
    if risk.max() < 0.25:
        return
    for leg in legs:
        origin = leg.delta.copy()
        # Translate both feet toward the support line, limited by how
        # far they can reach in that direction.
        shift = smooth(risk[:, None] * (0.65 * bias + 1.35 * deviation), 2.5)
        advance = (
            shift
            * np.minimum(1.0, (0.26 * leg.reach) / np.maximum(norm(shift), 0.1))[
                :, None
            ]
        )
        advance = advance + 0.65 * banded_anchor(advance, leg.plant)
        leg.xy += advance * np.clip(0.60 + 3.5 * dip, 0.6, 1.55)[:, None]
        leg.delta.fill(0.0)
        leg.fk()
        leg.solve()
        leg.avoid()
        candidate = leg.delta.copy()
        active = maximum_filter1d(risk > 0.08, size=9)
        alpha = smooth(active.astype(float), 2.0)[:, None]
        leg.delta = origin + alpha * (candidate - origin)
        leg.fk()
        if leg.lowest()[:, 2].min() < 0.10:
            leg.repair()
        if leg.conflict() is not None:
            leg.clear_rim()
        if leg.conflict() is not None or leg.lowest()[:, 2].min() < 0.10:
            leg.delta = origin
            leg.fk()


def _fit_legs(z, source, model, scale, heading_weight, stance=None):
    legs = [Leg(z, model, side, source_leg(source, side)) for side in SIDES]
    for leg in legs:
        leg.heading_weight = heading_weight
        leg.goals(z, source, scale)
    coordinate(legs, z, source, scale)
    if stance is not None:
        stance(legs, z, source, scale)
    for leg in legs:
        leg.solve()
        leg.avoid()
    recover(legs, z)
    for leg in legs:
        if not leg.mech:
            continue

        # Near joint limits, independent IK branches can alternate. Refit
        # the full trajectory with stronger angular coupling. Reject a
        # branch that loses floor contact or creates a collision.
        def motion_cost():
            jump = np.max(abs(np.diff(leg.angles + leg.delta, axis=0)))
            travel = norm(np.diff(leg.p[:, :2], axis=0))
            planted = np.minimum(leg.plant[:-1], leg.plant[1:])
            score = jump + (travel.max() + np.max(travel * planted)) / leg.reach
            return jump, score

        peak, cost = motion_cost()
        if peak <= 0.50:
            continue
        prior = leg.delta.copy()
        target = leg.xy.copy()
        other = legs[1] if leg is legs[0] else legs[0]
        opposite = other.lowest()[:, 2]
        flight = np.minimum(leg.lowest()[:, 2], opposite).max()
        for damping in (4200.0, 17000.0):
            leg.xy = target.copy()
            leg.damping = damping
            leg.solve()
            leg.avoid()
            angle, quality = motion_cost()
            bottom = leg.lowest()[:, 2]
            if (
                quality < cost
                and bottom.min() >= 0.10
                and np.minimum(bottom, opposite).max() <= max(flight, 1.8)
                and leg.conflict() is None
            ):
                cost = quality
                prior = leg.delta.copy()
                if angle < 0.40:
                    break
        leg.delta = prior
        leg.fk()
    height = np.column_stack([leg.lowest()[:, 2] for leg in legs])
    air = height.min(1) > 1.65
    if air.any():
        for leg in legs:
            active = air & (leg.gap < 1.4)
            if not active.any():
                continue
            saved = leg.delta.copy()
            leg.ground_support(active)
            if leg.lowest()[:, 2].min() < 0.11 or leg.conflict() is not None:
                leg.delta = saved
                leg.fk()
    for leg in legs:
        leg.soften_switch()
    return legs


def _heading_error(legs):
    errors = []
    for leg in legs:
        front = leg.R @ leg.bind[:, 0]
        turn, _ = heading_terms(front, leg.forward, leg.X)
        errors.append(
            abs(turn) * leg.stance * leg.direction_confidence * norm(front[:, :2])
        )
    return np.max(smooth(np.stack(errors, axis=1), 1.0))


def _support_budget(legs, z):
    # Unlike planning, acceptance must exclude the rim of the swinging shoe.
    dist, _ = demand(legs, z, grounded=True)
    reach = min(leg.reach for leg in legs)
    air = np.minimum(*(leg.lowest()[:, 2] for leg in legs))
    dist = np.where(air > 2.0, 0.0, dist)
    peak = max(abs(np.diff(leg.angles + leg.delta, axis=0)).max() for leg in legs)
    # A clip-wide peak can hide a newly lost stance elsewhere. Assess
    # each instant where the footprint AND source support disagree.
    offset = norm(_support_offset(legs)) / reach
    risk = np.maximum(0.0, dist / reach) * np.clip((offset - 0.12) / 0.12, 0, 1)
    budget = np.array(
        [
            max(0.0, dist.max()) / reach,
            max(0.0, smooth(dist, 2.0).max()) / reach,
            peak,
            (air > 2.0).sum(),
            air.max() / reach,
        ]
    )
    return budget, risk


def _safe_stance(legs):
    return all(
        leg.lowest()[:, 2].min() >= 0.10 and leg.conflict() is None for leg in legs
    )


def _match_plant_heading(legs, z, source, model, scale, stance=None):
    """Choose one continuous fit. Never splice individual planted frames."""
    initial = _heading_error(legs)
    if initial < np.deg2rad(5.0):
        return legs
    # Bound both instantaneous and sustained loss of the support footprint.
    # Allow small, leg-scaled variation but no extra simultaneous flight.
    budget, risk = _support_budget(legs, z)
    ceiling = np.maximum(
        budget + [0.04, 0.035, 0.04, 0., 0.01], [0.10, 0.08, 0.35, 0., 0.025]
    )
    risk_limit = maximum_filter1d(risk, size=3) + 0.04
    for weight in (0.50, 0.25, 0.125):
        alternative = _fit_legs(z, source, model, scale, weight, stance)
        if not _safe_stance(alternative) or _heading_error(alternative) >= initial:
            continue
        cost, local = _support_budget(alternative, z)
        if np.all(cost <= ceiling) and np.all(local <= risk_limit):
            legs, budget, risk = alternative, cost, local
            break
    # When a fast branch switch survives smoothing, verify that relaxing
    # the old motion bounds did not displace a planted leg under load.
    prior = model.get("motion_limit")
    if (
        budget[2] > 0.50
        and prior is not None
        and not np.array_equal(prior, model["limit"])
    ):
        conservative = _fit_legs(
            z, source, dict(model, limit=prior), scale, 0.0, stance
        )
        cost, local = _support_budget(conservative, z)
        if (
            np.any(risk > maximum_filter1d(local, size=3) + 0.04)
            and cost[3] <= budget[3]
            and _safe_stance(conservative)
        ):
            return conservative
    return legs


def refine(z, source, flags, model, scale, *, stance=None):
    before = stats(z, source, model)
    z = align_base(z, source, model)
    out = dict(z, world=z["world"].copy())
    legs = _fit_legs(z, source, model, scale, 0.0, stance)
    if "qpos" in z:
        out["qpos"] = z["qpos"].copy()
        legs = _match_plant_heading(legs, z, source, model, scale, stance)
    for leg in legs:
        leg.write(out)
    return out, dict(before=before, after=stats(out, source, model))


def from_sole_profile(profile):
    """Convert a GetReplaySoleProfile packet into ankle-local samples.
    The imported ankle scale is restored from the actual pose in foot().
    """
    if not profile.get("valid") or len(profile.get("feet", ())) != 2:
        raise ValueError("Expected a calibrated two-foot UE sole profile")
    fields = {}
    for side, part in zip(SIDES, profile["feet"], strict=True):
        fields[side + "_points"] = np.asarray(part["sole_points_cm"], dtype=float)
        fields[side + "_axes"] = Rotation.from_quat(
            part["reference_xyzw"]
        ).as_matrix().T @ np.array([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]])
    return fields


def fit_support(pose, source, model, object_scale=1.0, *, stance=None):
    """Return a fresh support-corrected pose packet and geometric diagnostics.

    Inputs are synchronized 30 Hz arrays. The object track, thorax and hand
    tracks stay fixed. Source positions/vertices are right-handed metres and
    world transforms are UE centimetres (xyz, xyzw, scale). A driven rig needs
    its link-axis descriptor and distal foot hulls. A ball-joint skeleton
    needs the ankle-local calibration returned by from_sole_profile().
    """
    w = pose["world"]
    n = len(w)
    if (
        n < 2
        or w.shape != (n, len(pose["names"]), 10)
        or not np.issubdtype(w.dtype, np.floating)
    ):
        raise ValueError("Expected a sequence of UE bone transforms")
    if (
        source["positions"].shape != (n, len(source["joint_names"]), 3)
        or len(pose["objects"]) != n
    ):
        raise ValueError("Source, retarget and object tracks must be synchronized")
    if not np.isfinite(object_scale) or object_scale <= 0:
        raise ValueError("Object scale must be finite and positive")
    if "time_seconds" in source and (
        len(source["time_seconds"]) != n
        or not np.allclose(np.diff(source["time_seconds"]), 1.0 / 30.0, atol=2e-5)
    ):
        raise ValueError("Resample the synchronized packet at 30 Hz before fitting")
    for arr in (w, pose["objects"], source["positions"], source["object_vertices"]):
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite pose, source, or object geometry")
    if "qpos" in pose:
        if not np.array_equal(pose["names"], model["names"]) or pose["qpos"].shape != (
            n,
            len(model["limit"]) + 7,
        ):
            raise ValueError("Pose does not match the supplied mechanical rig")
        if not np.isfinite(pose["qpos"]).all():
            raise ValueError("Nonfinite joint drivers")
    for side in SIDES:
        _, v, axes = foot(pose, model, side)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or len(v) < 3
            or not np.isfinite(v).all()
            or not np.allclose(axes.T @ axes, E, atol=1.0e-4)
            or np.max((v @ axes)[:, 0]) <= 0.0
        ):
            raise ValueError(
                "Missing, degenerate or invalid ankle-local foot calibration"
            )
        if (
            length(source_leg(source, side)) < 1.0e-5
            or length(w[:, indices(pose, model, side), :3]) < 1.0e-5
        ):
            raise ValueError("Degenerate leg chain")
    out, stats = refine(pose, source, None, model, object_scale, stance=stance)
    if not np.isfinite(out["world"]).all() or stats["after"]["buried_frames"]:
        raise ValueError(
            "Leg constraints infeasible for this fixed upper body and sole profile"
        )
    return out, stats
