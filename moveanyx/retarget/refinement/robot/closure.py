"""Check measured hand skin separation and close sustained residual gaps.

The free wrist of a skeletal arm is already placed on a triangle by the
ball-joint solver. Mechanical arms may have residuals from active hinge
limits. Here damped differential IK makes a *bounded* second correction,
anchored in object coordinates. Only arm hinges may move. Never translate
a prop, stretch a limb, or project the elbow through the opposite pole.
"""

from dataclasses import dataclass

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ...support_posture import mat, mv, norm, tr
from .box_posture import _Chain

F = np.array([1.0, -1.0, 1.0])


@dataclass(frozen=True)
class Probes:
    bones: np.ndarray
    local: np.ndarray
    weights: np.ndarray

    @classmethod
    def build(cls, skin):
        # Retain convex supports per phalanx, plus uniform samples of the
        # actual weighted surface to represent concavities between fingers.
        largest = skin.weights.argmax(1)
        rows = np.arange(len(largest))
        driver = skin.ids[rows, largest]
        directions = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        selected = [np.linspace(0, len(rows) - 1, min(len(rows), 192)).astype(int)]
        for k in np.unique(driver):
            ids = rows[driver == k]
            coords = skin.local[ids, largest[ids]]
            selected.append(ids[np.argmax(coords @ directions.T, axis=0)])
        ids = np.unique(np.concatenate(selected))
        return cls(skin.map[skin.ids[ids]], skin.local[ids] * F, skin.weights[ids])

    def cloud(self, w, R):
        p = np.zeros((len(w), len(self.local), 3))
        for j in range(self.bones.shape[1]):
            sel = np.flatnonzero(self.weights[:, j] > 0.0)
            if not len(sel):
                continue
            i = self.bones[sel, j]
            x = mv(R[:, i], self.local[sel, j] * w[:, i, 7:10]) + w[:, i, :3] * 0.01
            p[:, sel] += self.weights[sel, j, None] * x
        return p


class Surface:
    def __init__(self, vertices, faces):
        self.v = np.ascontiguousarray(vertices, dtype=float)
        self.f = np.ascontiguousarray(faces, dtype=np.int64)
        lo, hi = self.v.min(0), self.v.max(0)
        self.box = len(np.unique(self.v, axis=0)) == 8 and np.all((self.v == lo) | (self.v == hi))
        self.lo, self.hi = lo, hi
        if not self.box:
            self.tree = cKDTree(self.v)
            self.aabb = igl.AABB()
            self.aabb.init(self.v, self.f)

    def closest(self, points):
        # Return the distance, signed for a solid box, and a material
        # displacement on the actual triangle surface of a scan.
        if self.box:
            diff = np.clip(points, self.lo, self.hi) - points
            inside = np.minimum(points - self.lo, self.hi - points).min(-1)
            d = norm(diff) - np.maximum(inside, 0.0)
        else:
            # Broad phase on mesh vertices, then exact point-to-triangle
            # projections on the closest probes of every frame.
            r = self.tree.query(points)[0]
            n = min(24, points.shape[1])
            ids = np.argpartition(r, n - 1, axis=1)[:, :n]
            pts = np.take_along_axis(points, ids[:, :, None], axis=1)
            dd, _, q = self.aabb.squared_distance(
                self.v, self.f, np.ascontiguousarray(pts.reshape(-1, 3))
            )
            d = np.sqrt(dd.clip(0.0)).reshape(len(points), n)
            diff = q.reshape(pts.shape) - pts
        rows = np.arange(len(points))
        i = d.argmin(1)
        return d[rows, i], diff[rows, i]


def hinge_step(z, model, side, requested):
    c = _Chain(
        z,
        list(zip(model["index"], model["axis"], model["limit"], model["driver"])),
        dict(zip(model["frame_keys"], model["frames"])),
        {},
    )
    a, b, w = (c.ix[side + "_" + n + "_link"] for n in ("shoulder_pitch", "elbow", "wrist_yaw"))
    cols = np.flatnonzero((c.mask[w, :, 0] - c.mask[c.par[a], :, 0]) > 0)
    joints = cols - 6
    assert np.all(joints >= 0)
    bones = np.flatnonzero(c.mask[:, 6 + c.bybone[a], 0])
    target = c.orig[:, w] + requested
    q0 = c.q0[:, joints]
    lo = np.maximum(np.minimum(q0, c.lim[joints, 0]), q0 - 0.25)
    hi = np.minimum(np.maximum(q0, c.lim[joints, 1]), q0 + 0.25)
    for _ in range(8):
        c.fk()
        J = c.jac(w, c.P[:, w])[:, :, cols]
        turn = tr(c.X[:, cols])
        dr = c.rot[:, w] @ tr(c.R[:, w])
        rot = Rotation.from_matrix(dr).as_rotvec()
        bias = c.q[:, joints] - q0
        A = tr(J) @ J + 0.024 * tr(turn) @ turn + 0.0015 * np.eye(len(cols))
        v = mv(tr(J), target - c.P[:, w]) + 0.024 * mv(tr(turn), rot) - 0.001 * bias
        step = np.linalg.solve(A, v[..., None])[..., 0]
        offset = gaussian_filter1d(bias + 0.72 * step, 1.5, axis=0, mode="nearest")
        c.q[:, joints] = np.clip(q0 + offset, lo, hi)
    diff = c.q[:, joints] - q0
    c.fk()
    if np.max(np.abs(np.diff(diff, axis=0)), initial=0.0) > 0.045:
        return None, "angular velocity"
    if norm(c.P[:, b] - c.orig[:, b]).max() > 0.07:
        return None, "elbow displacement"
    if norm(Rotation.from_matrix(c.R[:, w] @ tr(c.rot[:, w])).as_rotvec()).max() > 0.15:
        return None, "wrist angle"
    if norm(c.P[:, w] - c.orig[:, w]).max() > 0.08:
        return None, "wrist displacement"
    out = dict(z, world=z["world"].copy(), qpos=z["qpos"].copy())
    out["qpos"][:, 7 + joints] = c.q[:, joints]
    out["world"][:, bones, :3] = c.P[:, bones] * 100.0
    q = c.quat(c.R[:, bones])
    q *= np.where(np.sum(q[0] * z["world"][0, bones, 3:7], axis=-1) < 0.0, -1.0, 1.0)[:, None]
    out["world"][:, bones, 3:7] = q
    fixed = np.max(np.abs(diff), axis=1) <= 1.0e-10
    for n in ("world", "qpos"):
        out[n][fixed] = z[n][fixed]
    return out, None


def describe(gap, active):
    return dict(
        active=int(active.sum()),
        over_20mm=int((gap[active] > 0.02).sum()),
        p95_mm=round(float(np.percentile(gap[active], 95) * 1000), 3),
        peak_mm=round(float(gap[active].max() * 1000), 3),
        minimum_mm=round(float(gap.min() * 1000), 3),
    )


def correct(z, source, flags, scale, probes, model=None):
    surface = Surface(source["object_vertices"] * scale * F, source["object_faces"])
    object_rotation = mat(z["objects"][:, 3:7])
    o = z["objects"][:, None, :3] * 0.01
    stats = {}
    out = z

    def measure(skin, packet):
        world = packet["world"]
        cloud = skin.cloud(world, mat(world[..., 3:7]))
        return surface.closest((cloud - o) @ object_rotation)

    for i, side in enumerate(("left", "right")):
        active = flags[:, i]
        if not active.any():
            stats[side] = dict(status="no source contact")
            continue
        gap, delta = measure(probes[i], out)
        info = describe(gap, active)
        row = stats[side] = dict(before=info, after=info, status="unchanged")
        if model is None:
            row["status"] = "ball joint fit"
            continue
        mask = active & (gap > 0.012)
        if uniform_filter1d(mask.astype(float), 5, mode="nearest").max() < 0.8:
            continue
        # A conservative step with a residual clearance. Smooth in the
        # object's frame so rotation of the payload does not cause sliding.
        magnitude = np.minimum((gap - 0.0035).clip(0.0), 0.07) * mask
        step = delta * (magnitude / np.maximum(norm(delta), 1.0e-9))[:, None]
        step = gaussian_filter1d(step, 1.75, axis=0, mode="nearest")
        candidate, reason = hinge_step(out, model, side, mv(object_rotation, step))
        if candidate is None:
            row["status"] = reason
            continue
        next_gap, _ = measure(probes[i], candidate)
        # Avoid new box penetration and loss of an already supported hand.
        if np.any(next_gap < np.minimum(gap - 0.0005, -0.001)) or np.any(
            next_gap[active] > np.maximum(gap[active] + 0.003, 0.008)
        ):
            row["status"] = "clearance guard"
            continue
        gain = np.maximum(gap[mask], 0.0) - np.maximum(next_gap[mask], 0.0)
        if (
            gain.mean() < 0.002
            or np.percentile(next_gap[active], 95) > np.percentile(gap[active], 95) + 0.0005
        ):
            row["status"] = "insufficient gain"
            continue
        row.update(after=describe(next_gap, active), status="accepted")
        out = candidate
    return out, stats
