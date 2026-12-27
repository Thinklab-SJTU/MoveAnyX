"""Signed probe distances for arbitrary closed, convex triangular surfaces."""

import numpy as np

from ...support_posture import norm, unit


class Hull:
    def __init__(self, v, f, tree):
        self.v = v
        self.f = f
        self.tree = tree
        self.origin = v.mean(0)
        tri = v[f]
        n = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        plane = ((tri[:, 0] - self.origin) * n).sum(-1)
        self.normals = n * np.sign(plane[:, None])
        self.outer = norm(v - self.origin).max()
        self.inner = np.abs(plane).min()

    @classmethod
    def certify(cls, v, f, tree):
        # Clean triangulations of convex solids are connected, orientable,
        # closed and genus zero. Scanned sheets need unsigned distances.
        if 2 * len(v) - 4 != len(f):
            return None
        e = np.sort(np.concatenate([f[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1)
        if np.any(np.unique(e, axis=0, return_counts=True)[1] != 2):
            return None
        hull = cls(v, f, tree)
        if hull.inner <= 1.0e-8 or np.any(norm(hull.normals) < 0.99999):
            return None
        for a in range(0, len(f), 256):
            n = hull.normals[a : a + 256]
            p = (n * v[f[a : a + 256, 0]]).sum(-1)
            if np.max(v @ n.T - p) > 1.0e-7:
                return None
        return hull

    def support(self, cloud):
        # Bounding spheres enclose the signed distance between radius-outer
        # and radius-inner, including for internal points. Only evaluate
        # triangles for probes that could still minimise the distance.
        radius = norm(cloud - self.origin)
        live = radius - self.outer <= radius.min(1, keepdims=True) - self.inner + 1.0e-10
        x = np.ascontiguousarray(cloud[live], dtype=float)
        d, k, point = self.tree.squared_distance(self.v, self.f, x)
        delta = x - point
        dist = np.sqrt(d.clip(0.0))
        inside = (delta * self.normals[k]).sum(1) < 0.0
        dist[inside] *= -1.0
        score = np.full(radius.shape, np.inf)
        score[live] = dist
        rows = np.arange(len(radius))
        col = score.argmin(1)
        index = np.cumsum(live.sum(1)) - live.sum(1) + live.cumsum(1)[rows, col] - 1
        g = dist[index]
        normal = unit(delta[index]) * np.sign(g[:, None])
        zero = np.abs(g) < 1.0e-8
        normal[zero] = self.normals[k[index[zero]]]
        return g, cloud[rows, col], normal
