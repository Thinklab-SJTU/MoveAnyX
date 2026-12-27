"""Measure object-local hand geometry in metres and report distances in mm.

Hand sequences are ordered left, right. Each may load one (V, 3) frame at
a time. Source and target object triangles must have matching vertex order.
"""

import igl
import numpy as np
from scipy.spatial import ConvexHull, QhullError


SOURCE_MM = 15
ROBOT_SAMPLES = 1024


def _faces(faces, size):
    f = np.asarray(faces)
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= size):
        raise ValueError("Expected nonempty triangles with valid vertex indices")
    return np.ascontiguousarray(f, dtype=np.int64)


def _surface(vertices, faces):
    v = np.ascontiguousarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Expected finite object vertices of shape (V, 3)")
    f = _faces(faces, len(v))
    tree = igl.AABB()
    tree.init(v, f)
    return v, f, tree


def _frames(hand, count):
    if hand.shape != (count, hand.shape[1], 3) or not hand.shape[1]:
        raise ValueError("Hand frame count or vertex shape mismatch")
    for i in range(count):
        xyz = np.ascontiguousarray(hand[i], dtype=float)
        if xyz.shape != hand.shape[1:] or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid hand mesh at frame {i}")
        yield i, xyz


def _gap(surface, points):
    v, f, tree = surface
    squared, _, _ = tree.squared_distance(v, f, points)
    return np.sqrt(np.maximum(0, squared.min())) * 1000


def _anchor(v, f, joints):
    # Degenerate faces cannot define a unique barycentric patch. Keep the
    # original face numbers even if some triangles have to be skipped here.
    a, b, c = v[f].transpose(1, 0, 2)
    valid = np.flatnonzero(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-14)
    if not len(valid):
        raise ValueError("No nondegenerate object face for the anchor")
    squared, hits, nearest = igl.point_mesh_squared_distance(joints, v, f[valid])
    j = squared.argmin()
    face = int(valid[hits[j]])
    corners = v[f[face]]
    bary = igl.barycentric_coordinates(nearest[[j]], *(p[None] for p in corners))[0]
    if not np.allclose(bary @ corners, nearest[j], atol=1e-8, rtol=0):
        raise ValueError("Unstable source triangle coordinates")
    return face, bary


def source_measurements(vertices, faces, hands, fingers, calibration_frame):
    """Return (T, 2) fitted skin gaps and one raw BVH finger anchor per active side.

    Supply all vertices dominated by wrist/finger weights, and the 15 raw
    finger joints per side in (T, 2, 15, 3) order. Ties use the earlier frame.
    """
    surface = _surface(vertices, faces)
    fingers = np.ascontiguousarray(fingers, dtype=float)
    n = len(fingers)
    if (len(hands) != 2 or fingers.shape != (n, 2, 15, 3) or not np.isfinite(fingers).all()
            or not isinstance(calibration_frame, (int, np.integer)) or not 0 <= calibration_frame < n):
        raise ValueError("Invalid source hand timeline or calibration frame")
    gaps = np.empty((n, 2), dtype=np.float32)
    anchors = [None, None]
    for side, hand in enumerate(hands):
        for t, points in _frames(hand, n):
            gaps[t, side] = _gap(surface, points)
        active = np.flatnonzero(gaps[:, side] <= SOURCE_MM)
        if active.size:
            t = active[np.argmin(abs(active - calibration_frame))]
            anchors[side] = _anchor(surface[0], surface[1], fingers[t, side])
    return gaps, anchors


def _max_plane(points, planes):
    """Largest outward signed distance per point, with bounded scratch space."""
    result = np.empty(len(points))
    block = max(1, 1_000_000 // len(planes))
    for first in range(0, len(points), block):
        window = slice(first, first + block)
        distances = points[window] @ planes[:, :3].T
        distances += planes[:, 3]
        result[window] = distances.max(axis=1)
    return result


def _closed_convex(v, f, tolerance=2e-7):
    # Weld only for the edge test. The original triangles must themselves
    # cover the convex boundary before its planes can define penetration.
    _, ids = np.unique(np.rint(v / tolerance).astype(np.int64), axis=0, return_inverse=True)
    welded = ids.reshape(-1)[f]
    edges = np.concatenate([welded[:, pair] for pair in ((0, 1), (1, 2), (2, 0))])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if np.any(counts != 2):
        return None
    try:
        hull = ConvexHull(v)
    except QhullError:
        return None
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2
    if abs(area - hull.area) > max(1e-8, hull.area * 1e-5):
        return None
    planes = np.unique(hull.equations, axis=0)
    if np.any(_max_plane(tri.mean(axis=1), planes) < -tolerance):
        return None
    return planes


def _depth(points, planes, lower, upper):
    # Only points inside the object's bounding box can have positive depth.
    inside = np.all((points >= lower) & (points <= upper), axis=1)
    if not inside.any():
        return 0.0
    return -_max_plane(points[inside], planes).min(initial=0.0) * 1000


def _reference(points, faces, used, target):
    # A referenced vertex gives an upper bound. Prune triangles whose bounding
    # boxes cannot be closer, then measure the full remaining triangle surface.
    offsets = points - target
    bound = np.einsum("ij,ij->i", offsets, offsets)[used].min() + 1e-12
    distance2 = 0.0
    for axis in range(3):
        x, y, z = offsets[faces.T, axis]
        lo = np.minimum(np.minimum(x, y), z)
        hi = np.maximum(np.maximum(x, y), z)
        distance2 = distance2 + np.maximum(np.maximum(lo, -hi), 0.0) ** 2
        keep = distance2 <= bound
        faces, distance2 = faces[keep], distance2[keep]
    squared, _, _ = igl.point_mesh_squared_distance(target[None], points, faces)
    return np.sqrt(max(0, squared[0])) * 1000


def robot_measurements(vertices, faces, hands, hand_faces, flags, anchors):
    """Return sampled gaps, P95 fixed-reference distance and P95 maximum depth.

    Reference pools source-contact hand frames only. Depth pools both hands
    over all frames and is undefined for uncertified objects. Only the gap
    calculation subsamples hand vertices.
    """
    v, f, tree = _surface(vertices, faces)
    flags = np.asarray(flags)
    n = len(flags)
    if (not n or flags.shape != (n, 2) or not np.isin(flags, [0, 1]).all()
            or not len(hands) == len(hand_faces) == len(anchors) == 2):
        raise ValueError("Expected two hands and binary (T, 2) source flags")
    planes = _closed_convex(v, f)
    lower, upper = v.min(axis=0), v.max(axis=0)
    gaps = np.empty((n, 2))
    refs, depths = [], []
    for side, hand in enumerate(hands):
        size = hand.shape[1]
        sample = np.linspace(0, size - 1, min(size, ROBOT_SAMPLES), dtype=int)
        triangles = _faces(hand_faces[side], size)
        if flags[:, side].any():
            if anchors[side] is None:
                raise ValueError("Missing source anchor for an active hand")
            index, bary = anchors[side]
            bary = np.asarray(bary, dtype=float)
            if (not 0 <= index < len(f) or bary.shape != (3,) or not np.isfinite(bary).all()
                    or not np.isclose(bary.sum(), 1.0) or bary.min() < -1e-8):
                raise ValueError("Invalid source anchor")
            target = bary @ v[f[index]]
            used = np.unique(triangles)
        for t, points in _frames(hand, n):
            gaps[t, side] = _gap((v, f, tree), points[sample])
            if flags[t, side]:
                refs.append(_reference(points, triangles, used, target))
            if planes is not None:
                depths.append(_depth(points, planes, lower, upper))

    def p95(values):
        return float(np.percentile(values, 95)) if values else None

    return gaps, p95(refs), p95(depths)
