"""Differentiable separation of active triangle pairs on open scans."""

import numpy as np
import torch
from numba import njit

from .compiled_triangle_crossings import TriangleIndex, predicate
from .surface_metrics import transverse_triangle_pairs


@njit(cache=True)
def first_pairs(
    points, faces, triangles, node_lo, node_hi, children, offsets, counts, leaf_faces, epsilon
):
    result = np.full(len(faces), -1, np.int64)
    stack = np.empty(len(node_lo), np.int64)
    for f in range(len(faces)):
        a = points[faces[f]]
        lo = np.minimum(np.minimum(a[0], a[1]), a[2])
        hi = np.maximum(np.maximum(a[0], a[1]), a[2])
        stack[0] = 0
        size = 1
        while size:
            size -= 1
            node = stack[size]
            outside = False
            for k in range(3):
                outside |= hi[k] < node_lo[node, k] - epsilon or lo[k] > node_hi[node, k] + epsilon
            if outside:
                continue
            if counts[node] < 0:
                stack[size] = children[node, 0]
                stack[size + 1] = children[node, 1]
                size += 2
                continue
            for i in range(offsets[node], offsets[node] + counts[node]):
                object_face = leaf_faces[i]
                b = triangles[object_face]
                outside = False
                for k in range(3):
                    outside |= (
                        hi[k] < min(b[0, k], b[1, k], b[2, k]) - epsilon
                        or lo[k] > max(b[0, k], b[1, k], b[2, k]) + epsilon
                    )
                if outside:
                    continue
                hit, _ = predicate(a, b, epsilon)
                if hit:
                    result[f] = object_face
                    size = 0
                    break
    return result


class ActiveScanPairs:
    def __init__(self, vertices, faces):
        self.index = TriangleIndex(vertices, faces)

    def query(self, points, hand_faces):
        """At most one exact crossing witness per hand face, for optimization."""
        idx = self.index
        hand_faces = np.asarray(hand_faces, np.int64)
        matched = first_pairs(
            np.asarray(points, float),
            hand_faces,
            idx.tri,
            idx.node_lo,
            idx.node_hi,
            idx.children,
            idx.offsets,
            idx.counts,
            idx.leaf_faces,
            1e-7,
        )
        hand = np.flatnonzero(matched >= 0)
        objects = matched[hand]
        exact = transverse_triangle_pairs(np.asarray(points)[hand_faces[hand]], idx.tri[objects])
        return hand[exact], objects[exact]


def pair_separation_depth(hand_triangles, object_triangles, return_signed=False):
    """Minimum SAT separating translation for zero-thickness triangle pairs.

    Positive for transverse intersection; zero for separated/tangent pairs.
    Units are meters. Returned values are NOT solid hand penetration depths.
    """
    a, b = hand_triangles, object_triangles
    ea = torch.roll(a, -1, dims=-2) - a
    eb = torch.roll(b, -1, dims=-2) - b
    na = torch.linalg.cross(ea[..., 0, :], ea[..., 1, :])
    nb = torch.linalg.cross(eb[..., 0, :], eb[..., 1, :])
    edge_axes = torch.linalg.cross(ea[..., :, None, :], eb[..., None, :, :]).flatten(-3, -2)
    axes = torch.cat([na[..., None, :], nb[..., None, :], edge_axes], dim=-2)
    lengths = torch.linalg.vector_norm(axes, dim=-1)
    axes = axes / lengths.clamp_min(1e-20)[..., None]
    pa = torch.einsum("...vi,...ki->...kv", a, axes)
    pb = torch.einsum("...vi,...ki->...kv", b, axes)
    depth = torch.minimum(
        pa.max(-1).values - pb.min(-1).values, pb.max(-1).values - pa.min(-1).values
    )
    depth = torch.where(lengths > 1e-16, depth, torch.full_like(depth, float("inf")))
    valid = (torch.linalg.vector_norm(na, dim=-1) > 1e-16) & (
        torch.linalg.vector_norm(nb, dim=-1) > 1e-16
    )
    signed = depth.min(-1).values
    result = signed if return_signed else torch.relu(signed)
    return torch.where(valid, result, torch.zeros_like(result))
