"""Preserve source contact locations while reshaping fingers.

All distances refer to the same object-local surface landmark. The inputs
must already be geometry checked at both endpoints. No evaluation scores,
task identities, file paths, or embodiment identifiers enter the decision.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt


def apply(old, current, flags, distance_mm, blend, invalid=None):
    """Restrict driver changes independently per hand near a lost contact.

    distance_mm(pose, mask) returns distances on requested hand frames.
    invalid(pose, mask) checks intermediate blends against the full skin.
    Omitting it is only for evaluating the unblended endpoints.
    """
    active = np.asarray(flags, dtype=bool)
    if active.ndim != 2 or active.shape[1] != 2:
        raise ValueError("Expected one contact flag per frame and hand")
    alpha = np.ones(active.shape, dtype=float)
    blocked = np.zeros_like(active)

    def measure(packet, request):
        data = np.asarray(distance_mm(packet, request), dtype=float)
        if (
            data.shape != request.shape
            or not np.isfinite(data[request]).all()
            or (data[request] < 0).any()
        ):
            raise ValueError("Missing or invalid active hand surface distances")
        return data

    base = measure(old, active)

    def lost(packet, request):
        bad = np.zeros_like(active)
        if request.any():
            dist = measure(packet, request)
            bad[request] = dist[request] > base[request] + 1.0
        return bad

    bad = lost(current, active)
    report = dict(detached=bad.sum(0).tolist(), retries=0)
    result = current
    while bad.any():
        # Fade over about one third of a second at 30 Hz. Distance to the
        # closest blocked frame bridges short gaps in a failed interval.
        blocked |= bad
        previous = alpha.copy()
        for side in np.flatnonzero(bad.any(axis=0)):
            x = np.clip(
                (distance_transform_edt(~blocked[:, side]) - 1.0) / 10.0, 0.0, 1.0
            )
            alpha[:, side] = x**3 * (10.0 + x * (-15.0 + 6.0 * x))
            if report["retries"] >= 6 or invalid is None:
                alpha[:, side] = 0.0
        report["retries"] += 1
        result = blend(old, current, alpha)
        check = (alpha != previous) & (alpha > 0) & (alpha < 1)
        if not check.any():
            break
        unsafe = np.asarray(invalid(result, check), dtype=bool)
        if unsafe.shape != check.shape:
            raise ValueError("Expected one collision decision per hand and frame")
        bad = (unsafe & check) | lost(result, active & check)
    report.update(
        alpha=alpha.tolist(),
        restored=(alpha == 0).sum(0).tolist(),
        blended=((alpha > 0) & (alpha < 1)).sum(0).tolist(),
    )
    return result, report


def triangle_distance(point, vertices, faces):
    """Euclidean distance to a triangle soup, including edge closest points."""
    # The nearest referenced vertex bounds the answer. Discard only triangles
    # whose AABB cannot beat that bound, without assuming a closed hand.
    rel = vertices - point

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    best = dot(rel, rel)[faces].min()
    tri = rel[faces]
    near = np.maximum(np.maximum(tri.min(axis=1), -tri.max(axis=1)), 0.0)
    tri = tri[dot(near, near) <= best]
    if not len(tri):
        return float(np.sqrt(best))
    a, b, c = tri.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    length2 = dot(normal, normal)
    inside = length2 > 0
    for u, v in ((a, b), (b, c), (c, a)):
        edge = v - u
        inside &= dot(np.cross(edge, -u), normal) >= 0
        scale = np.clip(-dot(edge, u) / np.maximum(dot(edge, edge), 1.0e-30), 0.0, 1.0)
        offset = u + scale[:, None] * edge
        best = min(best, dot(offset, offset).min())
    if inside.any():
        d = dot(a, normal)[inside]
        best = min(best, (d * d / length2[inside]).min())
    return float(np.sqrt(best))


def landmarks(source, scale):
    """Map a source-only contact witness to the unchanged, scaled topology."""
    points = np.full((2, 3), np.nan)
    vertices = np.asarray(source["object_vertices"], dtype=float)
    faces = np.asarray(source["object_faces"])
    for side, name in enumerate(("left", "right")):
        contact = source["object_relative_contacts"].get(name)
        if contact is None:
            continue
        row = contact["source_surface_provenance"]
        tri = int(row["source_triangle"])
        ids = np.asarray(row["source_triangle_vertex_ids"])
        if (
            not 0 <= tri < len(faces)
            or ids.shape != (3,)
            or not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any()
            or (ids >= len(vertices)).any()
            or not np.array_equal(faces[tri], ids)
        ):
            raise ValueError("Source and target contact triangles disagree")
        weights = np.asarray(row["source_barycentric"], dtype=float)
        if (
            weights.shape != (3,)
            or (weights < -1e-6).any()
            or not np.isclose(weights.sum(), 1.0)
        ):
            raise ValueError("Invalid barycentric coordinates for source contact")
        a, b, c = vertices[ids]
        if np.linalg.norm(np.cross(b - a, c - a)) < 1.0e-12:
            raise ValueError("Degenerate source contact triangle")
        points[side] = weights @ (vertices[ids] * scale)
    return points


def distances(anchors, hands, surface):
    """Build a query on fixed left/right landmarks in scaled object-local metres."""
    anchors = np.asarray(anchors, dtype=float)
    if anchors.shape != (2, 3):
        raise ValueError("Expected one fixed object-space point per hand")

    def distance_mm(packet, mask):
        data = np.full(mask.shape, np.nan)
        for side, skin in enumerate(hands):
            frames = np.flatnonzero(mask[:, side])
            if len(frames) and not np.isfinite(anchors[side]).all():
                raise ValueError("Active hand is missing a contact landmark")
            for f in frames:
                points = surface.world_to_local(skin.points(packet["world"][f]), f)
                data[f, side] = 1000.0 * triangle_distance(
                    anchors[side], points, skin.faces
                )
        return data

    return distance_mm
