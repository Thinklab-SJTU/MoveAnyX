"""Closest triangles and convex surface geometry for contact fitting."""

import numpy as np
from scipy.spatial import ConvexHull


class TriangleIndex:
    """Triangle bounding volume hierarchy for open object surfaces."""

    def __init__(self, vertices, faces, leaf_size=24):
        self.vertices = np.array(vertices, float, copy=True)
        self.faces = np.array(faces, int, copy=True)
        self.tri = self.vertices[self.faces]
        self.nodes = []

        def build(ids):
            tri = self.tri[ids]
            lo = tri.min((0, 1))
            hi = tri.max((0, 1))
            i = len(self.nodes)
            self.nodes.append(None)
            if len(ids) <= leaf_size:
                self.nodes[i] = (lo, hi, ids, None)
            else:
                centres = tri.mean(1)
                axis = np.argmax(np.ptp(centres, axis=0))
                order = ids[np.argsort(centres[:, axis], kind="stable")]
                mid = len(order) // 2
                self.nodes[i] = (lo, hi, None, (build(order[:mid]), build(order[mid:])))
            return i

        build(np.arange(len(self.faces)))


def transverse_triangle_pairs(a, b, epsilon=1e-7):
    """Pairwise noncoplanar triangle interior crossing, meters throughout."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ea = np.roll(a, -1, axis=1) - a
    eb = np.roll(b, -1, axis=1) - b
    na = np.cross(ea[:, 0], ea[:, 1])
    nb = np.cross(eb[:, 0], eb[:, 1])
    la = np.linalg.norm(na, axis=1)
    lb = np.linalg.norm(nb, axis=1)
    valid = (la > 1e-16) & (lb > 1e-16)
    na = na / np.maximum(la[:, None], 1e-30)
    nb = nb / np.maximum(lb[:, None], 1e-30)
    da = np.einsum("nvi,ni->nv", b - a[:, :1], na)
    db = np.einsum("nvi,ni->nv", a - b[:, :1], nb)
    valid &= (
        (da.min(1) < -epsilon)
        & (da.max(1) > epsilon)
        & (db.min(1) < -epsilon)
        & (db.max(1) > epsilon)
    )
    # Plane-straddling alone is insufficient when intersection intervals miss.
    for i in range(3):
        for j in range(3):
            axis = np.cross(ea[:, i], eb[:, j])
            length = np.linalg.norm(axis, axis=1)
            axis = axis / np.maximum(length[:, None], 1e-30)
            pa = np.einsum("nvi,ni->nv", a, axis)
            pb = np.einsum("nvi,ni->nv", b, axis)
            separate = (pa.max(1) < pb.min(1) - epsilon) | (pb.max(1) < pa.min(1) - epsilon)
            valid &= ~((length > 1e-16) & separate)
    return valid


def closest(points, vertices, faces, point_chunk=256, face_chunk=128):
    """Exact nearest point on all supplied triangles, bounded intermediate memory."""
    p = np.asarray(points, float)
    tri = np.asarray(vertices, float)[np.asarray(faces, int)]
    if p.ndim != 2 or p.shape[1] != 3 or not len(tri):
        raise ValueError("Invalid geometry")
    answers = np.empty_like(p)
    distance = np.full(len(p), np.inf)
    indices = np.full(len(p), -1, int)
    for start in range(0, len(p), point_chunk):
        pp = p[start : start + point_chunk, None]
        best = np.full(len(pp), np.inf)
        for lo in range(0, len(tri), face_chunk):
            t = tri[lo : lo + face_chunk]
            a, b, c = t[:, 0], t[:, 1], t[:, 2]
            ab = b - a
            ac = c - a
            n = np.cross(ab, ac)
            nn = np.sum(n * n, axis=1)
            dot = np.sum((pp - a) * n, axis=2)
            projected = (
                pp - n * np.divide(dot, nn, out=np.zeros_like(dot), where=nn > 1e-24)[..., None]
            )
            inside = np.ones(projected.shape[:2], bool)
            for x, y in ((a, b), (b, c), (c, a)):
                inside &= np.sum(np.cross(y - x, projected - x) * n, axis=2) >= -1e-12 * nn
            ds = np.sum((pp - projected) ** 2, axis=2)
            ds[~inside | (nn[None] <= 1e-24)] = np.inf
            selected = projected.copy()
            for x, y in ((a, b), (b, c), (c, a)):
                d = y - x
                den = np.sum(d * d, axis=1)
                ratio = np.clip(
                    np.divide(
                        np.sum((pp - x) * d, axis=2), den, out=np.zeros_like(ds), where=den > 1e-24
                    ),
                    0,
                    1,
                )
                q = x + ratio[..., None] * d
                value = np.sum((pp - q) ** 2, axis=2)
                replace = value < ds
                ds[replace] = value[replace]
                selected[replace] = q[replace]
            idx = np.argmin(ds, axis=1)
            values = ds[np.arange(len(pp)), idx]
            changed = values < best
            absolute = np.arange(start, start + len(pp))[changed]
            answers[absolute] = selected[np.arange(len(pp))[changed], idx[changed]]
            indices[absolute] = lo + idx[changed]
            best[changed] = values[changed]
        distance[start : start + len(pp)] = np.sqrt(best)
    return answers, distance, indices


def closed_convex_planes(vertices, faces, tolerance=2e-7):
    """Only certify signed convex metrics on closed, surface-matching geometry.

    Welding is used for a topology check only, never changes evaluated vertices.
    A convex hull is not silently substituted for a concave or open scan.
    """
    v = np.asarray(vertices, float)
    f = np.asarray(faces, int)
    _, inverse = np.unique(np.round(v / tolerance).astype(np.int64), axis=0, return_inverse=True)
    welded = inverse[f]
    edges = np.sort(
        np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]]), axis=1
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts != 2):
        return None, dict(certified=False, reason="not a closed two-manifold triangle surface")
    hull = ConvexHull(v)
    planes = hull.equations
    tri = v[f]
    centres = tri.mean(1)
    distance = centres @ planes[:, :3].T + planes[:, 3]
    # Every actual triangle must lie on the hull boundary; interior concave
    # walls and duplicated internal faces do not qualify.
    if np.any(np.max(distance, axis=1) < -tolerance):
        return None, dict(certified=False, reason="actual faces differ from convex hull surface")
    area = (
        0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    )
    if abs(area - hull.area) > max(1e-8, hull.area * 1e-5):
        return None, dict(
            certified=False, reason="triangle area differs from closed convex surface"
        )
    return planes, dict(
        certified=True,
        reason="closed original surface matches its convex hull",
        topology_weld_tolerance_m=tolerance,
        area_m2=float(area),
    )
