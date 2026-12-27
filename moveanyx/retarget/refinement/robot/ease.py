"""Temporal arm smoothing on calibrated hinges, retaining hand skin support."""

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from ...support_posture import coupled, mat, mv, norm, tr
from .box_posture import _bounded, _Chain, exp, log
from .material import F, Surface, contact_plane


def fair(R):
    # Quadratic velocity, acceleration and jerk objective on the
    # rotation-matrix embedding. The polar factor gives proper rotations.
    n = len(R)
    system = eye(n, format="csc")
    for k, (coeff, weight) in enumerate(
        (([-1.0, 1.0], 4.0), ([1.0, -2.0, 1.0], 460.0), ([-1.0, 3.0, -3.0, 1.0], 1600.0)), 1
    ):
        if n <= k:
            continue
        D = diags(coeff, np.arange(k + 1), shape=(n - k, n), format="csc")
        system = system + weight * (D.T @ D)
    free = spsolve(system.tocsc(), R.reshape(n, 9)).reshape(n, 3, 3)
    left_vectors, _, r = np.linalg.svd(free)
    left_vectors[:, :, 2] *= np.sign(np.linalg.det(left_vectors @ r))[:, None]
    return left_vectors @ r


def markers(surface, cloud):
    """Initial supporting skin probe, in the same geometry as Surface.closest."""
    rows = np.arange(len(cloud))
    if surface.hull is not None:
        d, x, _ = surface.hull.support(cloud)
        return norm(cloud - x[:, None]).argmin(1), d
    if surface.box:
        d = norm(cloud - np.clip(cloud, surface.lo, surface.hi)) - np.maximum(
            0.0, np.minimum(cloud - surface.lo, surface.hi - cloud).min(2)
        )
        j = d.argmin(1)
        return j, d[rows, j]
    count = min(24, cloud.shape[1])
    indices = surface.closest_probes(cloud, count)
    p = cloud[rows[:, None], indices].reshape(-1, 3)
    sq, _, _ = surface.aabb.squared_distance(surface.v, surface.f, np.ascontiguousarray(p))
    d = np.sqrt(sq.reshape(len(cloud), count).clip(0.0))
    j = d.argmin(1)
    return indices[rows, j], d[rows, j]


def ease_arm(c, side, wrist, skin, object_rotation, o, surface, active, anchor):
    shoulder = c.ix[side + "_shoulder_pitch_link"]
    cols = np.flatnonzero((c.mask[wrist, :, 0] - c.mask[c.par[shoulder], :, 0]) > 0.0)
    joints = cols - 6
    initial = c.q[:, joints].copy()
    lo = np.maximum(np.minimum(c.lim[joints, 0], initial), initial - 0.30)
    hi = np.minimum(np.maximum(c.lim[joints, 1], initial), initial + 0.30)
    rest = c.orig[:, wrist]
    rot = c.rot[:, wrist]
    ref = fair(rot)
    cloud = (skin - o[:, None]) @ object_rotation
    selected, d0 = markers(surface, cloud)
    point = skin[np.arange(c.t), selected]
    offset = mv(tr(rot), point - rest)
    local = (skin - rest[:, None]) @ rot
    near = np.argmin(norm(skin - anchor[:, None]), axis=1)
    contact = skin[np.arange(c.t), near]
    radius = norm(contact - anchor)
    patch = mv(tr(rot), contact - rest)
    eye = np.eye(len(joints))
    # A single open chain can be evaluated without updating either the
    # fingers or the rest of the body. Export still uses full-body FK.
    chain = []
    joint = wrist
    while joint != c.par[shoulder]:
        chain.append(joint)
        joint = c.par[joint]

    def arm_fk():
        D = exp((c.q[:, joints] - initial)[..., None] * c.local[joints])
        for b in reversed(chain):
            parent = c.par[b]
            c.P[:, b] = c.P[:, parent] + mv(c.R[:, parent], c.off[:, b])
            c.R[:, b] = c.R[:, parent] @ c.rel[:, b]
            if b in c.bybone:
                c.R[:, b] = c.R[:, b] @ D[:, lookup[c.bybone[b]]]
        c.X[:, cols] = mv(c.R[:, c.bones[joints]], c.local[joints])
        c.C[:, cols] = c.P[:, c.bones[joints]]

    lookup = {b: i for i, b in enumerate(joints)}
    # Adjacent changes in the rotation correction are penalized throughout
    # the clip, including both sides of each grip or release.
    edge = (active[1:] != active[:-1]).astype(float)
    velocity = 36.0 + 95.0 * edge + 35.0 * (np.r_[0.0, edge[:-1]] + np.r_[edge[1:], 0.0])
    for it in range(20):
        arm_fk()
        R = c.R[:, wrist]
        P = c.P[:, wrist]
        a = c.X[:, cols]
        A = tr(a)
        C = c.C[:, cols]
        x = P + mv(R, offset)
        J = tr(np.cross(a, x[:, None] - C))
        K = tr(np.cross(a, P[:, None] - C))
        error = log(R @ tr(ref))
        q = c.q[:, joints]
        # Follow the moving measured support on the hand. The rotation
        # about this point remains free throughout the trajectory.
        lock = np.where(active, 112.0, np.clip((0.020 - d0) / 0.01, 0.0, 1.0) * 160.0)
        H = tr(A) @ A + (tr(J) @ J) * (lock**2)[:, None, None] + (tr(K) @ K) * 81.0 + 0.14 * eye
        rhs = (
            -mv(tr(A), error)
            + mv(tr(J), point - x) * (lock**2)[:, None]
            + mv(tr(K), rest - P) * 81.0
            - 0.10 * (q - initial)
        )
        site = P + mv(R, patch)
        d = site - anchor
        length = norm(d)
        h = (d[:, None] @ tr(np.cross(a, site[:, None] - C)))[:, 0] / length[:, None].clip(1.0e-8)
        # Smooth positive part of the increase in material-point error.
        # Sliding closer to the source patch incurs no additional penalty.
        err = length - radius
        root = np.sqrt(err * err + 0.00010**2)
        h *= 0.5 * (1.0 + err / root)[:, None]
        err = 0.5 * (err + root)
        ww = np.where(active, min(1600.0, 20.0 * 1.38**it), 0.0)
        H += h[:, :, None] * h[:, None, :] * (ww**2)[:, None, None]
        rhs -= h * (err * ww**2)[:, None]
        if surface.solid:
            y = (local @ tr(R) + P[:, None] - o[:, None]) @ object_rotation
            d, v, normal = contact_plane(surface, y, active)
            j = (
                mv(object_rotation, normal)[:, None]
                @ tr(np.cross(a, (o + mv(object_rotation, v))[:, None] - C))
            )[:, 0]
            extra = np.where(active, d0 - d, np.maximum(0.0, np.minimum(d0, 0.015) - d))
            w = np.where(active | (extra > 1.0e-8), min(5500.0, 60.0 * 1.45**it), 0.0)
            H += j[:, :, None] * j[:, None, :] * (w**2)[:, None, None]
            rhs += j * (extra * w**2)[:, None]
        else:
            points = mv(tr(object_rotation), x - o)
            sq, _, support = surface.aabb.squared_distance(
                surface.v, surface.f, np.ascontiguousarray(points)
            )
            r = np.sqrt(sq.clip(0.0))
            normal = mv(object_rotation, (points - support) / r[:, None].clip(1.0e-10))
            j = (normal[:, None] @ J)[:, 0]
            extra = np.where(active, d0 - r, np.maximum(0.0, np.minimum(0.015, d0) - r))
            w = np.where(active | (extra > 1.0e-9), min(3000.0, 40.0 * 1.42**it), 0.0)
            H += j[:, :, None] * j[:, None, :] * (w**2)[:, None, None]
            rhs += j * (extra * w**2)[:, None]
        dx = coupled(H, rhs, q - 0.4 * initial, A, error, velocity, lo - q, hi - q, 2.4)
        c.q[:, joints] = np.clip(
            q + dx * np.minimum(0.85, 0.099 / np.abs(dx).max(1, keepdims=True).clip(1.0e-9)), lo, hi
        )
    # Remove residual error from rotation linearisation. Re-query the
    # support during the projection, allowing a change in nearest triangle.
    # This is a hinge-space projection; it never translates a bone.
    for step in range(10):
        arm_fk()
        R = c.R[:, wrist]
        P = c.P[:, wrist]
        a = c.X[:, cols]
        C = c.C[:, cols]
        if surface.solid or step in (0, 5):
            skin_obj = (local @ tr(R) + P[:, None] - o[:, None]) @ object_rotation
        if surface.solid:
            actual, u, n = contact_plane(surface, skin_obj, active)
            target = np.where(
                active, d0 + np.clip(-d0, 0.0, 0.00012), np.maximum(actual, np.minimum(d0, 0.014))
            )
        else:
            if step in (0, 5):
                indices, _ = markers(surface, skin_obj)
            u = mv(tr(object_rotation), P + mv(R, local[np.arange(c.t), indices]) - o)
            dist, _, proj = surface.aabb.squared_distance(
                surface.v, surface.f, np.ascontiguousarray(u)
            )
            actual = np.sqrt(dist.clip(0.0))
            n = (u - proj) / actual[:, None].clip(1.0e-10)
            target = np.where(
                active, np.minimum(d0, actual), np.maximum(actual, np.minimum(d0, 0.014))
            )
        h = (
            mv(object_rotation, n)[:, None]
            @ tr(np.cross(a, (o + mv(object_rotation, u))[:, None] - C))
        )[:, 0]
        site = P + mv(R, patch)
        d = site - anchor
        length = norm(d)
        J = tr(np.cross(a, site[:, None] - C))
        # Project the grasp marker onto its original error ball. Use the
        # full vector as the radial derivative is singular near its center.
        violation = np.maximum(length - radius, 0.0) * active
        shift = d * (violation / length.clip(1.0e-10))[:, None]
        q = c.q[:, joints]
        residual = (target - actual) ** 2 + violation**2
        # At an incompatible hinge boundary damp towards the known feasible
        # joint values, continuously releasing the prior at convergence.
        prior = active * 0.42 * residual / (residual + 0.00032**2)
        H = (
            h[:, :, None] * h[:, None, :]
            + (tr(J) @ J) * (violation > 0.0)[:, None, None]
            + 0.00010 * eye
        )
        rhs = (
            h * (target - actual)[:, None]
            - mv(tr(J), shift)
            + 0.00010 * prior[:, None] * (initial - q)
        )
        c.q[:, joints] = q + _bounded(H, rhs, np.maximum(lo - q, -0.02), np.minimum(hi - q, 0.02))
    return shoulder


def refine(packet, source, flags, scale, probes, model, goals):
    """Apply to the output and goals of material.refine, before leg IK."""
    if len(flags) < 2:
        return packet
    surface = Surface(source["object_vertices"] * F * scale, source["object_faces"])
    c = _Chain(
        packet,
        list(zip(model["index"], model["axis"], model["limit"], model["driver"])),
        dict(zip(model["frame_keys"], model["frames"])),
        {},
    )
    object_rotation = mat(packet["objects"][:, 3:7])
    o = packet["objects"][:, :3] * 0.01
    changed = np.zeros(len(c.names), dtype=bool)
    for j, (side, w, p, r, active, _, material) in enumerate(goals):
        np.testing.assert_array_equal(active, flags[:, j])
        skin = probes[j].cloud(packet["world"], c.rot)
        anchor = p + mv(r, material)
        a = ease_arm(c, side, w, skin, object_rotation, o, surface, active, anchor)
        changed |= c.mask[:, 6 + c.bybone[a], 0] > 0.0
    out = c.export(packet)
    out["world"][:, ~changed] = packet["world"][:, ~changed]
    out["qpos"][:, :7] = packet["qpos"][:, :7]
    return out
