"""Contact refinement with a shared hand material point, on measured arm chains.

Choose a representative grip from current geometry, then solve all frames
against that local material constraint.
Release is a smooth motion along the same surface normal.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ...hand_fit import _chains
from ...support_posture import mat, mv, norm, tr, unit
from .box_posture import _bounded, _Chain, exp, log
from .closure import F
from .closure import Surface as Mesh
from .convex import Hull
from .landmark import at_handoff


class Surface(Mesh):
    """Conservative support envelope for slightly noisy orthogonal solids."""

    def __init__(self, v, f):
        super().__init__(v, f)
        # Millimetre-level mesh acquisition noise must not switch off
        # signed distances. Require a full, watertight, eight-corner hull.
        if len(v) == 8 and len(f) == 12:
            corners = (self.v - self.lo) > (self.hi - self.v)
            error = np.max(np.abs(self.v - np.where(corners, self.hi, self.lo)))
            edges = np.sort(np.concatenate([self.f[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1)
            _, counts = np.unique(edges, axis=0, return_counts=True)
            self.box = bool(
                len(np.unique(corners, axis=0)) == 8
                and np.all(counts == 2)
                and error < 0.0001
                and np.all(np.any(np.ptp(corners[self.f].astype(int), axis=1) == 0, axis=1))
            )

        self.hull = None if self.box else Hull.certify(self.v, self.f, self.aabb)
        self.solid = self.box or self.hull is not None

    def closest(self, points):
        if self.hull is not None:
            g, _, n = self.hull.support(points)
            return g, -n * g[:, None]
        return super().closest(points)

    def closest_probes(self, points, count):
        # Distance to a fixed vertex set is 1-Lipschitz. A probe that
        # cannot enter the closest set need not be queried again. Its
        # last exact position and distance stay paired until refreshed.
        # Cache lifetime is one mesh of one solve, never another job.
        if getattr(self, "previous", None) is None or self.previous.shape != points.shape:
            self.previous = points.copy()
            self.dist = self.tree.query(points)[0]
        else:
            motion = norm(points - self.previous)
            bound = np.partition(self.dist + motion, count - 1, axis=1)[:, count - 1]
            live = self.dist - motion <= bound[:, None] + 1.0e-10
            self.dist[live] = self.tree.query(points[live])[0]
            self.previous[live] = points[live]
        return np.argpartition(self.dist, count - 1, axis=1)[:, :count]


def smooth(x, w):
    return gaussian_filter1d(x, w, axis=0, mode="nearest")


def fade(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (10.0 + t * (6.0 * t - 15.0))


def filtered_rotation(R, width):
    # The proper polar factor is defined even at a nearly antipodal turn.
    left_vectors, _, r = np.linalg.svd(smooth(R, width))
    left_vectors[:, :, 2] *= np.sign(np.linalg.det(left_vectors @ r))[:, None]
    return left_vectors @ r


def choose(surface, cloud, local_r, local_p, indices, points, base, reach):
    center = np.median(local_p[indices], axis=0)
    qref = Rotation.from_matrix(local_r[indices]).mean().as_matrix()
    samples = indices[np.linspace(0, len(indices) - 1, min(13, len(indices))).round().astype(int)]
    costs = []
    for frame in samples:
        skin = cloud[frame]
        palm = local_p[frame]
        anchor = points[0]
        # Use the face on the same side as the exposed hand. Recessed
        # anchors on open scans need not lie on the convex hull.
        if surface.box:
            x = np.r_[anchor - surface.lo, surface.hi - anchor]
            axis = np.vstack([-np.eye(3), np.eye(3)])
            near = np.flatnonzero(x < 0.012)
            normals = axis[near]
        elif surface.hull is not None:
            _, idx, _ = surface.aabb.squared_distance(surface.v, surface.f, anchor[None].copy())
            normals = surface.hull.normals[idx]
        else:
            _, idx, _ = surface.aabb.squared_distance(surface.v, surface.f, anchor[None].copy())
            tri = surface.v[surface.f[idx[0]]]
            n = unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
            u = unit(palm - anchor)
            if n @ u < 0:
                n = -n
            normals = [n, unit(n + u), u]
        angular = norm(log(local_r[frame] @ qref.T))
        for n in normals:
            distance = (skin - anchor) @ n
            # Search exposed skin supports near the primary patch. At a
            # corner it can be better to use the neighboring exterior plane.
            h = anchor + n * np.min(distance)
            tangent = (skin - h) - (distance - distance.min())[:, None] * n
            slack = np.maximum(0.0, distance - distance.min() - 0.001)
            contact = np.argmin(norm(tangent) ** 2 + 40.0 * slack**2)
            marker = skin[contact]
            correction = anchor - marker
            separation = -0.0005
            if surface.box:
                side = np.where(n > 0, surface.hi, surface.lo)
                separation += max(0.0, (side - anchor) @ n)
            correction += n * (separation + distance[contact] - distance.min())
            if not surface.solid:
                # Thin scans and concave grips: prevent a remote part of
                # the hand from imposing a fictitious tangent plane.
                correction = anchor + n * 0.0007 - skin[np.argmin(norm(skin - anchor))]
            shift = palm + correction - center
            coverage = np.min(norm(skin[:, None] + correction - points[None]), axis=0)
            # Use actual shoulder-to-wrist span throughout the hold.
            # A reachable patch matters more than matching one frame.
            shortfall = np.maximum(
                0.0, norm(palm + correction - base[indices]) - reach[indices] + 0.014
            )
            cost = (
                0.58 * norm(shift)
                + 0.034 * angular
                + 0.3 * norm(correction)
                + 2.5 * coverage[0]
                + 0.15 * np.minimum(coverage[1:], 0.04).sum()
                + 1.7 * shortfall.mean()
                + 0.9 * np.percentile(shortfall, 90)
            )
            if surface.box:
                cost += 0.65 * max(0.0, 0.01 - (palm + correction - anchor) @ n)
            costs.append((cost, frame, correction, n))
    _, i, delta, n = min(costs, key=lambda row: row[0])
    return i, local_p[i] + delta, local_r[i], n


def build_targets(packet, source, flags, scale, probes, hand_model, surface):
    assignments = []
    world = packet["world"]
    object_rotation = mat(packet["objects"][:, 3:7])
    o = packet["objects"][:, :3] * 0.01
    R = mat(world[..., 3:7])
    axes = {v.lower(): i for i, v in enumerate(packet["names"])}
    candidates = at_handoff(source, flags) * scale * F
    pose = _chains.clone(packet)
    t = np.arange(len(flags))
    for j, (side, chains) in enumerate(_chains.specs(packet, hand_model)):
        wrist = axes[side + "_wrist_yaw_link"]
        initial = world[:, wrist, :3] * 0.01
        local_p = mv(tr(object_rotation), initial - o)
        local_r = tr(object_rotation) @ R[:, wrist]
        shoulder = world[:, axes[side + "_shoulder_pitch_link"], :3] * 0.01
        elbow = world[:, axes[side + "_elbow_link"], :3] * 0.01
        base = mv(tr(object_rotation), shoulder - o)
        reach = norm(shoulder - elbow) + norm(elbow - initial)
        active = flags[:, j]
        target = smooth(initial, 2.4)
        ori = R[:, wrist].copy()
        pivot = np.zeros_like(target)
        cloud = (probes[j].cloud(world, R) - o[:, None]) @ object_rotation
        w = np.zeros(len(active))
        q = packet["finger_angles"].copy()
        if active.any():
            spans = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int))).reshape(-1, 2)
            for a, b in spans:
                ids = np.arange(a, b)
                i, p, r, n = choose(
                    surface, cloud, local_r, local_p, ids, candidates[j], base, reach
                )
                outside = np.maximum(np.maximum(a - t, t - b + 1), 0)
                envelope = fade(1.0 - outside / 15.0)
                take = envelope > w
                w[take] = envelope[take]
                # Move away from the surface at release. Smoothly return
                # to the free arm track before the next support interval.
                retreat = 0.064 * np.tanh(0.31 * outside)
                target[take] = (o + mv(object_rotation, p + n * retreat[:, None]))[take]
                ori[take] = (object_rotation @ r)[take]
                pivot[take] = (candidates[j, 0] - p) @ r
                q[take] = packet["finger_angles"][i]
            for chain in chains.values():
                chain.write(pose, (q[:, chain.idx] - chain.q) * w[:, None])
        # Filter the free motion on SO(3), without averaging antipodal
        # quaternion signs. Preserve the endpoints of a short transition.
        free = R[:, wrist].copy()
        free = filtered_rotation(free, 3.5)
        ori = exp(log(ori @ tr(free)) * w[:, None]) @ free
        target = smooth(initial, 3.1) * (1.0 - w[:, None]) + target * w[:, None]
        assignments.append((side, wrist, target, ori, active, w, pivot * w[:, None]))
    return pose, assignments


def move(c, side, wrist, target, orient, active, weight, pivot):
    target = target + mv(orient, pivot)
    orient = filtered_rotation(orient, 4.75)
    shoulder = c.ix[side + "_shoulder_pitch_link"]
    cols = np.flatnonzero((c.mask[wrist, :, 0] - c.mask[c.par[shoulder], :, 0]) > 0.0)
    joints = cols - 6
    q0 = c.q0[:, joints]
    lower = np.maximum(np.minimum(c.lim[joints, 0], q0), q0 - 1.15)
    upper = np.minimum(np.maximum(c.lim[joints, 1], q0), q0 + 1.15)
    eye = np.eye(len(joints))
    for it in range(30):
        c.fk()
        p = c.P[:, wrist] + mv(c.R[:, wrist], pivot)
        J = c.jac(wrist, p)[:, :, cols]
        A = tr(c.X[:, cols])
        dx = target - p
        turn = log(orient @ tr(c.R[:, wrist]))
        # Orientation is soft near reach limits; preserve arm direction
        # without sacrificing the wrist position to a singularity.
        rotation_weight = 0.040
        bias = c.q[:, joints] - q0
        damping = max(8.0e-6, 0.004 * 0.72**it)
        posture = 0.00048 * (1 - weight) + 0.000002
        H = tr(J) @ J + rotation_weight**2 * (tr(A) @ A) + eye * (damping + posture[:, None, None])
        g = mv(tr(J), dx) + rotation_weight**2 * mv(tr(A), turn) - posture[:, None] * bias
        step = _bounded(H, g, lower - c.q[:, joints], upper - c.q[:, joints])
        delta = step * np.minimum(
            0.78, 0.14 / np.maximum(np.abs(step).max(1, keepdims=True), 1.0e-8)
        )
        goal = np.clip(c.q[:, joints] + delta, lower, upper)
        strength = max(0.0, 1.0 - it / 26.0)
        goal += (smooth(goal, 1.25) - goal) * strength
        c.q[:, joints] = np.clip(goal, lower, upper)
    c.fk()
    # Prevent jumps in nearly singular directions by damping only the
    # adjustment outside the physical speed envelope.
    q = c.q[:, joints]
    for _ in range(3):
        excess = np.maximum(0.0, norm(np.diff(q, axis=0)) - 0.12)
        w = np.clip(np.maximum(np.r_[0.0, excess], np.r_[excess, 0.0]) / 0.06, 0.0, 1.0)
        q = np.clip(q + (smooth(q, 1.4) - q) * w[:, None], lower, upper)
    c.q[:, joints] = q


def contact_plane(surface, local, active):
    """Nearest sampled support and its outward direction in the object frame."""
    if surface.hull is not None:
        return surface.hull.support(local)
    if surface.box:
        delta = local - np.clip(local, surface.lo, surface.hi)
        depth = np.minimum(local - surface.lo, surface.hi - local).min(2)
        distance = norm(delta) - np.maximum(0.0, depth)
        idx = distance.argmin(1)
        rows = np.arange(len(idx))
        x = local[rows, idx]
        g = distance[rows, idx]
        n = unit(delta[rows, idx])
        inward = g <= 1.0e-8
        if inward.any():
            y = x[inward]
            sel = np.concatenate([y - surface.lo, surface.hi - y], axis=1).argmin(1)
            n[inward] = np.vstack([-np.eye(3), np.eye(3)])[sel]
        return g, x, n
    count = min(12, local.shape[1])
    sel = surface.closest_probes(local, count)
    pts = np.take_along_axis(local, sel[:, :, None], axis=1)
    d, ids, q = surface.aabb.squared_distance(
        surface.v, surface.f, np.ascontiguousarray(pts.reshape(-1, 3))
    )
    i = np.argmin(d.reshape(len(local), -1), axis=1) + np.arange(len(local)) * count
    x = pts.reshape(-1, 3)[i]
    n = unit(x - q[i])
    # The outside of a thin or open scan is not globally oriented. On
    # release, use the nearest supporting patch toward the hand, keeping
    # all skin on the free side of it until the hand is safely clear.
    g = np.sqrt(d[i].clip(0.0))
    near = (~active) & (g < 0.026)
    if near.any():
        tri = surface.v[surface.f[ids[i[near]]]]
        a = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        u = unit(local[near].mean(1) - q[i[near]])
        a *= np.where((u * a).sum(1, keepdims=True) > 0.0, 1.0, -1.0)
        normal = unit(a + u)
        rel = local[near] - q[i[near], None]
        h = (rel * normal[:, None]).sum(-1)
        r2 = np.maximum((rel**2).sum(-1) - h * h, 0.0)
        select = np.argmin(h + r2 / 0.095, 1)
        proj = h[np.arange(len(select)), select]
        x[near] = local[near, select]
        n[near] = normal
        g[near] = np.minimum(g[near], proj)
    return g, x, n


def project(c, pose, surface, probe, side, wrist, target, ori, active, weight, pivot):
    """Resolve residual skin constraints after the rigid grip IK.

    A rank-one contact normal allows tangential motion near the reach
    limit. Preserve the smooth posture whenever the surface is supported.
    """
    c.fk()
    shoulder = c.ix[side + "_shoulder_pitch_link"]
    cols = np.flatnonzero((c.mask[wrist, :, 0] - c.mask[c.par[shoulder], :, 0]) > 0.0)
    joints = cols - 6
    q0 = c.q[:, joints].copy()
    lower = np.maximum(np.minimum(c.lim[joints, 0], q0), q0 - 0.53)
    upper = np.minimum(np.maximum(c.lim[joints, 1], q0), q0 + 0.53)
    object_rotation = mat(pose["objects"][:, 3:7])
    o = pose["objects"][:, :3] * 0.01
    skin = (probe.cloud(pose["world"], c.rot) - c.orig[:, wrist, None]) @ c.rot[:, wrist]
    reg = np.eye(len(joints))
    # Project a filtered Cartesian path into the contacting arm manifold.
    # Near entry and exit the free wrist can move more than the pinned
    # contact point. Rotation has a longer integration window than position.
    rest = c.P[:, wrist].copy()
    rot0 = c.R[:, wrist].copy()
    hold = active[:, None]
    posref = np.where(hold, smooth(rest, 2.4), smooth(rest, 3.5))
    rotref = filtered_rotation(rot0, 5.3)
    point = rest + mv(rot0, pivot)
    mark = target + mv(ori, pivot)
    center = point + 0.72 * (mark - point)
    for it in range(20):
        c.fk()
        local = (skin @ tr(c.R[:, wrist]) + c.P[:, wrist, None] - o[:, None]) @ object_rotation
        g, x, n = contact_plane(surface, local, active)
        direction = mv(object_rotation, n)
        aim = np.where(active, 0.0006, 0.019)
        use = np.where(active, (g > 0.0018) | (g < -0.00015), g < aim)
        if not use.any() and it >= 14:
            break
        y = o + mv(object_rotation, x)
        J = c.jac(wrist, y)[:, :, cols]
        j = direction[:, None] @ J
        projected = tr(j) * use[:, None, None]
        A = tr(c.X[:, cols])
        bias = c.q[:, joints] - q0
        point = c.P[:, wrist] + mv(c.R[:, wrist], pivot)
        K = c.jac(wrist, point)[:, :, cols]
        line = np.where(hold, center, posref) - point
        r = log(rotref @ tr(c.R[:, wrist]))
        follow = np.clip((16 - it) / 5.0, 0.0, 1.0)
        # The primary normal correction progressively takes precedence
        # over the soft wrist pose. Limit crossings at closed edges.
        pa = 0.0016 * follow + 0.000065
        pc = 0.024 * follow + 0.001
        H = projected @ j + pc * (tr(K) @ K) + pa * (tr(A) @ A) + (0.00012 + 0.00014 * follow) * reg
        rhs = (
            projected[:, :, 0] * (aim - g)[:, None]
            + follow * (pc * mv(tr(K), line) + pa * mv(tr(A), r))
            - 0.000023 * bias
        )
        step = _bounded(H, rhs, lower - c.q[:, joints], upper - c.q[:, joints])
        delta = step * np.minimum(
            0.87, 0.14 / np.maximum(np.abs(step).max(1, keepdims=True), 1.0e-8)
        )
        trial = bias + delta
        strength = 0.58 * max(0.0, 1.0 - it / 16.0)
        trial += (smooth(trial, 1.2) - trial) * strength
        c.q[:, joints] = np.clip(q0 + trial, lower, upper)
    q = c.q[:, joints]
    for _ in range(3):
        excess = np.maximum(0.0, norm(np.diff(q, axis=0)) - 0.135)
        w = np.clip(np.maximum(np.r_[0.0, excess], np.r_[excess, 0.0]) / 0.085, 0.0, 1.0)
        q = np.clip(q + (smooth(q, 1.3) - q) * w[:, None], lower, upper)
    c.q[:, joints] = q
    # The speed limiter couples free and loaded samples. Restore support
    # at the ends of each hold using an arm correction that extends into
    # neighbouring free frames, where clearance remains one-sided.
    ref = q.copy()
    for it in range(12):
        c.fk()
        local = (skin @ tr(c.R[:, wrist]) + c.P[:, wrist, None] - o[:, None]) @ object_rotation
        g, x, n = contact_plane(surface, local, active)
        use = np.where(active, (g > 0.0023) | (g < -0.0007), g < 0.011)
        if not use.any():
            break
        y = o + mv(object_rotation, x)
        J = c.jac(wrist, y)[:, :, cols]
        j = mv(tr(J), mv(object_rotation, n))
        aim = np.where(active, 0.0005, 0.0145)
        # Retain a regular wrist path by distributing the normal step
        # through the remaining degrees of freedom at a joint limit.
        delta = (aim - g).clip(-0.048, 0.036)
        amp = np.where(active, 1.0, 0.43)
        H = j[:, :, None] * j[:, None] + 0.003 * tr(J) @ J + 0.00028 * reg
        step = _bounded(
            H, j * (delta * amp * use)[:, None], lower - c.q[:, joints], upper - c.q[:, joints]
        )
        step *= np.minimum(0.95, 0.060 / np.maximum(np.abs(step).max(1, keepdims=True), 1.0e-8))
        trial = c.q[:, joints] - ref + step
        strength = 0.9 * max(0.0, 1.0 - it / 10.0)
        blend = np.where(use & active, 0.36, 0.98)
        trial += (smooth(trial, 1.4) - trial) * (strength * blend[:, None])
        # A moving closest triangle on an open scan is not a reliable
        # release direction. Do not let it generate a detached wrist kick.
        trial[~active] = np.clip(trial[~active], -0.06, 0.06)
        c.q[:, joints] = np.clip(ref + trial, lower, upper)
    q = c.q[:, joints].copy()
    for _ in range(10):
        speed = norm(np.diff(q, axis=0))
        excess = np.maximum(np.r_[0.0, speed], np.r_[speed, 0.0])
        amount = np.where(active, 0.0, 0.8 * fade((excess - 0.072) / 0.085))
        q += amount[:, None] * (smooth(q, 0.96) - q)
        q = np.clip(
            q,
            np.minimum(c.lim[joints, 0], c.q0[:, joints]),
            np.maximum(c.lim[joints, 1], c.q0[:, joints]),
        )
    c.q[:, joints] = q


def refine(packet, source, flags, scale, probes, model, hand_model):
    surface = Surface(source["object_vertices"] * F * scale, source["object_faces"])
    pose, goals = build_targets(packet, source, flags, scale, probes, hand_model, surface)
    c = _Chain(
        pose,
        list(zip(model["index"], model["axis"], model["limit"], model["driver"])),
        dict(zip(model["frame_keys"], model["frames"])),
        {},
    )
    for args in goals:
        move(c, *args)
    for probe, args in zip(probes, goals):
        project(c, pose, surface, probe, *args)
    result = c.export(pose)
    original = packet["world"]
    changed = np.zeros(len(c.names), dtype=bool)
    for side, *_ in goals:
        a = c.ix[side + "_shoulder_pitch_link"]
        changed |= c.mask[:, 6 + c.bybone[a], 0] > 0.0
    result["world"][:, ~changed] = original[:, ~changed]
    result["qpos"][:, :7] = packet["qpos"][:, :7]
    return result, goals
