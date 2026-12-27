"""Vectorized narrow-phase tests; no simulator imports."""
import numpy as np


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def triangles_intersect_box(triangles, minimum, maximum):
    """Exact separating-axis triangle/AABB overlap, including crossing faces.

    Inputs are in the box's local frame. The caller can shrink its bounds by
    the allowed penetration before querying. Degenerate separating axes are skipped.
    """
    triangles = np.asarray(triangles, dtype=float)
    if not len(triangles):
        return np.zeros(0, dtype=bool)
    center = (np.asarray(minimum) + maximum) * .5
    half = (np.asarray(maximum) - minimum) * .5
    if (half <= 0).any():
        return np.zeros(len(triangles), dtype=bool)
    v = triangles - center
    alive = ((v.max(axis=1) >= -half) & (v.min(axis=1) <= half)).all(axis=1)
    # Failed coordinate-axis tests already prove separation. Evaluate the
    # unchanged remaining SAT axes only for potential intersections.
    candidates = np.flatnonzero(alive)
    result = np.zeros(len(triangles), dtype=bool)
    if not len(candidates):
        return result
    v = v[candidates]
    alive = np.ones(len(candidates), dtype=bool)
    edges = np.roll(v, -1, axis=1) - v
    axes = [np.cross(edges[:, 0], edges[:, 1])]
    basis = np.eye(3)
    for edge in range(3):
        for axis in basis:
            axes.append(np.cross(edges[:, edge], axis))
    for axis in axes:
        projection = np.einsum('ntd,nd->nt', v, axis)
        radius = np.abs(axis) @ half
        nondegenerate = (axis * axis).sum(axis=1) > 1e-20
        separated = (projection.min(axis=1) > radius + 1e-10) | (projection.max(axis=1) < -radius - 1e-10)
        alive &= ~(nondegenerate & separated)
    result[candidates] = alive
    return result
