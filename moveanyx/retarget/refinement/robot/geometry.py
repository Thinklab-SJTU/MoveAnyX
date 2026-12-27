"""Faster, equivalent linear blend skinning and exact nearest-triangle pruning."""

import numpy as np
import torch
from numba import njit
from scipy.spatial.transform import Rotation

from ...hand_fit import HandSkin
from .surface_metrics import closest


@njit(cache=True)
def blend(ids, local, w, b, r, p):
    out = np.zeros((len(ids), 3))
    for i in range(len(ids)):
        for j in range(ids.shape[1]):
            if w[i, j] == 0:
                continue
            k = ids[i, j]
            x = local[i, j, 0] * b[k, 7]
            y = local[i, j, 1] * b[k, 8]
            z = local[i, j, 2] * b[k, 9]
            for d in range(3):
                out[i, d] += w[i, j] * (r[k, d, 0] * x + r[k, d, 1] * y + r[k, d, 2] * z + p[k, d])
    return out


@njit(cache=True)
def prune(p, faces, a):
    bound = 1.0e100
    for i in range(len(faces)):
        for j in range(3):
            v = 0.0
            for k in range(3):
                v += (p[faces[i, j], k] - a[k]) ** 2
            bound = min(bound, v)
    out = np.empty(len(faces), np.int64)
    n = 0
    for i in range(len(faces)):
        v = 0.0
        for k in range(3):
            x = p[faces[i, 0], k]
            y = p[faces[i, 1], k]
            z = p[faces[i, 2], k]
            v += max(min(x, y, z) - a[k], a[k] - max(x, y, z), 0.0) ** 2
            if v > bound + 1.0e-12:
                break
        if v <= bound + 1.0e-12:
            out[n] = i
            n += 1
    return out[:n]


def witness(hand, surface, world):
    frames = np.flatnonzero(hand.active)
    if hand.fixed is None or not len(frames):
        return None
    faces, weights = [], []
    for frame in frames:
        p = surface.world_to_local(hand.skin.reference.points(world[frame]), frame)
        a = hand.fixed
        cand = hand.skin.faces[prune(p, hand.skin.faces, a)]
        if not len(cand):
            cand = hand.skin.faces
        q, _, hit = closest(a[None], p, cand, face_chunk=8192)
        ids = cand[hit[0]]
        tri = p[ids]
        uv = np.linalg.lstsq((tri[1:] - tri[0]).T, q[0] - tri[0], rcond=None)[0]
        faces.append(ids)
        weights.append([1.0 - uv.sum(), *uv])
    return frames, np.asarray(faces), np.asarray(weights)


class WeightedSkin(HandSkin):
    """Evaluate the skin with a sparse, fixed-order accumulation."""

    def points(self, frame):
        bones = frame[self.map]
        mirror = np.diag([1.0, -1.0, 1.0])
        rotations = mirror @ Rotation.from_quat(bones[:, 3:7]).as_matrix() @ mirror
        return blend(
            self.ids, self.local, self.weights, bones, rotations, bones[:, :3] * [0.01, -0.01, 0.01]
        )


def paired_points(skin, positions, rotations, frames, ids):
    """Sparse frame-specific LBS, with no all-frame/vertex cross product."""
    bones = skin.bones[ids]
    frame = frames[:, None, None]
    moved = (rotations[frame, bones] @ skin.local[ids, ..., None]).squeeze(-1) + positions[
        frame, bones
    ]
    return (moved * skin.weights[ids, ..., None]).sum(-2)


class NativeHandSkin:
    def __init__(self, binding, side, names, scales, device, dtype):
        self.reference = binding["skins"][("left", "right").index(side)]
        source = self.reference
        if np.max(np.abs(scales - scales[0])) > 1e-8:
            raise ValueError("Time-varying bone scales are forbidden")
        columns = np.flatnonzero(np.any(source.weights != 0, axis=0))
        self.bones = torch.as_tensor(
            source.map[source.ids[:, columns]], device=device, dtype=torch.long
        )
        self.weights = torch.as_tensor(source.weights[:, columns], device=device, dtype=dtype)
        local = source.local[:, columns] * scales[0, source.map[source.ids[:, columns]]]
        self.local = torch.as_tensor(local, device=device, dtype=dtype)
        self.faces = source.faces

    def points(self, positions, rotations, ids):
        ids = torch.as_tensor(ids, device=positions.device, dtype=torch.long)
        bones = self.bones[ids]
        moved = (rotations[:, bones] @ self.local[ids, :, :, None]).squeeze(-1) + positions[
            :, bones
        ]
        return (moved * self.weights[ids, :, None]).sum(dim=2)


def convex_signed_planes(points, planes, chunk=32):
    """Same normalized original-hull plane maximum as the frozen depth metric."""
    result = None
    for start in range(0, len(planes), chunk):
        p = planes[start : start + chunk]
        value = torch.max(points @ p[:, :3].T + p[:, 3], dim=-1).values
        result = value if result is None else torch.maximum(result, value)
    return result
