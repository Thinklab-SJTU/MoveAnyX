"""Compiled triangle crossing predicate and flat bounds for open-scan queries."""

import numpy as np
from numba import njit

from .surface_metrics import TriangleIndex as Original


@njit(cache=True)
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def cross(a, b):
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    )


@njit(cache=True)
def predicate(a, b, epsilon):
    ea = np.empty((3, 3))
    eb = np.empty((3, 3))
    for j in range(3):
        ea[j] = a[(j + 1) % 3] - a[j]
        eb[j] = b[(j + 1) % 3] - b[j]
    na, nb = cross(ea[0], ea[1]), cross(eb[0], eb[1])
    la, lb = np.sqrt(dot(na, na)), np.sqrt(dot(nb, nb))
    if abs(la - 1e-16) < 1e-25 or abs(lb - 1e-16) < 1e-25:
        return False, True
    if la <= 1e-16 or lb <= 1e-16:
        return False, False
    na /= max(la, 1e-30)
    nb /= max(lb, 1e-30)
    amin, amax, bmin, bmax = np.inf, -np.inf, np.inf, -np.inf
    for j in range(3):
        da, db = dot(b[j] - a[0], na), dot(a[j] - b[0], nb)
        amin, amax = min(amin, da), max(amax, da)
        bmin, bmax = min(bmin, db), max(bmax, db)
    ambiguous = (
        abs(amin + epsilon) < 1e-12
        or abs(amax - epsilon) < 1e-12
        or abs(bmin + epsilon) < 1e-12
        or abs(bmax - epsilon) < 1e-12
    )
    if not (amin < -epsilon and amax > epsilon and bmin < -epsilon and bmax > epsilon):
        return False, ambiguous
    for i in range(3):
        for j in range(3):
            axis = cross(ea[i], eb[j])
            length = np.sqrt(dot(axis, axis))
            if abs(length - 1e-16) < 1e-25:
                ambiguous = True
            axis /= max(length, 1e-30)
            pa0, pb0 = dot(a[0], axis), dot(b[0], axis)
            lo_a, hi_a, lo_b, hi_b = pa0, pa0, pb0, pb0
            for k in range(1, 3):
                pa, pb = dot(a[k], axis), dot(b[k], axis)
                lo_a, hi_a = min(lo_a, pa), max(hi_a, pa)
                lo_b, hi_b = min(lo_b, pb), max(hi_b, pb)
            gap_a, gap_b = lo_b - epsilon - hi_a, lo_a - epsilon - hi_b
            if length > 1e-16:
                ambiguous |= abs(gap_a) < 1e-12 or abs(gap_b) < 1e-12
                if gap_a > 0 or gap_b > 0:
                    return False, ambiguous
    return True, ambiguous


class TriangleIndex(Original):
    def __init__(self, vertices, faces, leaf_size=24):
        super().__init__(vertices, faces, leaf_size)
        self.node_lo = np.asarray([n[0] for n in self.nodes])
        self.node_hi = np.asarray([n[1] for n in self.nodes])
        self.children = np.full((len(self.nodes), 2), -1, np.int64)
        self.offsets = np.zeros(len(self.nodes), np.int64)
        self.counts = np.full(len(self.nodes), -1, np.int64)
        ids = []
        for i, (_, _, faces, children) in enumerate(self.nodes):
            if children is not None:
                self.children[i] = children
            else:
                self.offsets[i] = len(ids)
                self.counts[i] = len(faces)
                ids.extend(faces)
        self.leaf_faces = np.asarray(ids, np.int64)
