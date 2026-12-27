"""A smaller, fully audited correction for residual flexion during walking."""

import numpy as np

from .gait import (
    NS,
    F,
    audit,
    constrained_walk,
    eligible,
    hier,
    intersects,
    intervals,
    mat,
    mv,
    setup_walk,
    tr,
    visuals,
)
from .visual_frames import collision_basis, complete


def audit_collision(g, z, changed_only=False):
    d = g.d
    c = g.c
    A = visuals(d.rig, tuple(c.names)).copy()
    obj = len(c.names)
    poses = np.concatenate([x["world"] for x in (d.z, z)])
    base = collision_basis(c.names, d.m, A, poses)
    A[obj] = hier(np.ascontiguousarray(d.src["object_vertices"][d.src["object_faces"]] * d.scale))
    names = list(map(str, c.names)) + ["object"]
    props = np.concatenate([x["objects"] for x in (d.z, z)])
    P = np.concatenate([poses[:, :, :3], props[:, None, :3]], axis=1) * 0.01
    R = np.concatenate([mat(poses[:, :, 3:7]) @ base, mat(props[:, None, 3:7]) * F], axis=1)
    assert len(P) == 2 * c.t

    def broad(i):
        x = A[i][1][0]
        return P[:, i] + mv(R[:, i], x[:3]), mv(np.abs(R[:, i]), x[3:])

    bounds = {i: broad(i) for i in A}
    counts = {}
    narrow = 0
    for i in A:
        for j in A:
            if i >= j:
                continue
            if j != obj:
                # Exclude rigid clusters, neighbors separated by one joint,
                # and within-hand articulation inherited verbatim.
                if np.count_nonzero(c.mask[i] != c.mask[j]) <= 1:
                    continue
            p, a = bounds[i]
            q, b = bounds[j]
            near = (np.abs(p - q) <= a + b + 1.0e-10).all(1)
            if changed_only:
                near &= np.tile(g.active, 2)
            if not near[c.t :].any():
                continue
            narrow += int(near.sum())
            rel = tr(R[near, i]) @ R[near, j]
            offset = mv(tr(R[near, i]), P[near, j] - P[near, i])
            hit = np.zeros(len(P), bool)
            hit[near] = intersects(A[i], A[j], rel, offset)
            if np.any(hit[c.t :] & ~hit[: c.t]):
                return {
                    "introduced": names[i] + " / " + names[j],
                    "frames": intervals(hit[c.t :] & ~hit[: c.t]),
                }
            if not hit.any():
                continue
            before, after = hit.reshape(2, -1)
            counts[names[i] + " / " + names[j]] = dict(
                old=int(before.sum()),
                new=int(after.sum()),
                introduced=intervals(after & ~before),
                removed=intervals(before & ~after),
                after=intervals(after),
            )
    return dict(
        links=len(A) - 1,
        triangles=sum(len(v[0]) for v in A.values()),
        pair_frames=narrow,
        hits=counts,
    )


def improve(z, source, model, rig, scale):
    model = complete(z, model, rig.binding, rig.urdf)
    d = NS(z=z, src=source, m=model, rig=rig, scale=scale)
    g = setup_walk(d)
    if g is None or not eligible(g):
        return z, dict(status="unchanged")
    steady = g.alpha > 0.95
    # Aim to relieve deep crouching when a near-upright walker is in
    # support. Do not straighten a knee that the source actually bends.
    excessive = (g.original.mean(1) > np.deg2rad(60.0)) & (g.src.mean(1) < np.deg2rad(30.0))
    if not (steady & excessive).any():
        return z, dict(status="unchanged")
    probe = int(np.argmax(g.alpha * (g.original - g.src).mean(1)))
    row = audit(g, constrained := constrained_walk(g, extension=0.5), probe)
    for phase in ("original", "corrected"):
        for field in ("walking_peak", "walking_p95"):
            if not np.isfinite(row[phase][field]):
                row[phase][field] = None
                row["rejected"].append("missing support")
    if not row["rejected"]:
        row["crossing"] = audit_collision(g, constrained, True)
        if "introduced" in row["crossing"]:
            row["rejected"].append("new triangle crossing")
    if row["rejected"]:
        return z, dict(row, status="rejected")
    return constrained, dict(row, status="accepted")
