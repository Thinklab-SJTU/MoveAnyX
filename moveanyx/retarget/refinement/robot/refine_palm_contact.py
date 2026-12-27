"""Fit real palm skin against a moving triangle mesh with the body track locked."""

from dataclasses import dataclass
from itertools import combinations

import igl
import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .contact_sheet import ContactSheet
from .geometry import NativeHandSkin, convex_signed_planes, paired_points
from .geometry import witness as material_witness
from .native import F
from .open_surface_pairs import ActiveScanPairs, pair_separation_depth
from .surface_metrics import closed_convex_planes

SIDES = ("left", "right")


def unit(value):
    length = np.linalg.norm(value, axis=-1, keepdims=True)
    if (length < 1e-8).any():
        raise ValueError("Degenerate anatomical axis")
    return value / length


def palm_samples(rig, palm, skin, side):
    """Sample the anatomical palm only; other hand skin is used for clearance."""
    roots = [i for i, parent in enumerate(rig.parents) if parent == palm]
    index = [i for i in roots if "index" in rig.names[i].lower()]
    middle = [i for i in roots if "middle" in rig.names[i].lower()]
    fingers = [i for i in roots if i not in rig.locked and "thumb" not in rig.names[i].lower()]
    if not index or not middle or not fingers:
        raise ValueError(f"Palm {rig.names[palm]} lacks anatomical digit landmarks")
    p = rig.positions[0].cpu().numpy()
    r = rig.rotations[0, palm].cpu().numpy()
    reference = skin.reference
    weights_on_palm = (reference.weights * (reference.map[reference.ids] == palm)).sum(axis=1)
    points = reference.points(rig.world[0])
    proximal = p[palm]
    direction = unit(p[fingers].mean(axis=0) - proximal)
    normal = unit(np.cross(direction, p[index].mean(axis=0) - p[middle].mean(axis=0)))
    normal *= 1 if side == "left" else -1
    across = np.cross(normal, direction)
    rigid = np.flatnonzero(weights_on_palm >= 0.70)
    if len(rigid) < 12:
        raise ValueError("Insufficient actual palm skin")
    coordinates = (points[rigid] - proximal) @ np.stack((direction, across, normal)).T
    lng = float(np.linalg.norm(p[fingers].mean(axis=0) - proximal))
    low, high = np.percentile(coordinates[:, :2], [10, 90], axis=0)
    low[0] = max(low[0], 0.20 * lng)
    high[0] = min(high[0], 1.02 * lng)
    if np.any(high - low < 0.001):
        raise ValueError("Palm skin has no measureable patch")
    eligible = ((coordinates[:, :2] >= low) & (coordinates[:, :2] <= high)).all(axis=1)
    chosen = []
    points2 = coordinates[:, :2]
    for first in np.linspace(low[0], high[0], 4):
        for second in np.linspace(low[1], high[1], 3):
            distance = np.linalg.norm(points2 - [first, second], axis=1)
            cost = np.where(eligible, distance - 0.45 * coordinates[:, 2], np.inf)
            chosen.append(rigid[np.argmin(cost)])
    chosen = np.unique(chosen)
    if (
        len(chosen) < 5
        or np.linalg.matrix_rank(points[chosen] - points[chosen].mean(axis=0), tol=0.001) < 2
    ):
        raise ValueError("Could not isolate distributed anatomical palm skin")
    _, _, axes = np.linalg.svd(points[chosen] - points[chosen].mean(axis=0), full_matrices=False)
    fit = axes[-1] * np.sign(axes[-1] @ normal)
    return chosen, fit @ r, direction @ r


def spans(mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True)


def contact_intent(anchors, normals, flags):
    """If the captured hands oppose each other, resolve corner ambiguity toward that pair."""
    across = anchors[:, 1] - anchors[:, 0]
    lengths = np.linalg.norm(across, axis=-1, keepdims=True)
    across = across / np.maximum(lengths, 1e-8)
    inward = np.stack((across, -across), axis=1)
    alignment = (normals * inward).sum(axis=-1)
    opposed = flags.all(axis=1) & (alignment > 0.45).all(axis=1) & (lengths[:, 0] > 0.025)
    result = normals.copy()
    for start, stop in spans(flags.all(axis=1)):
        if opposed[start:stop].mean() >= 0.55:
            # Pick one material orientation for the shared hold, including the corner frames.
            result[start:stop] = 0.30 * normals[start:stop] + 0.70 * inward[start:stop]
    return result


class ObjectSurface:
    def __init__(self, vertices, faces, objects):
        self.vertices = np.ascontiguousarray(vertices, dtype=float)
        self.faces = np.ascontiguousarray(faces, dtype=np.int64)
        self.tree = igl.AABB()
        self.tree.init(self.vertices, self.faces)
        self.planes, self.certification = closed_convex_planes(self.vertices, self.faces)
        self.bounds = np.array([self.vertices.min(axis=0), self.vertices.max(axis=0)])
        self.scan = ActiveScanPairs(self.vertices, self.faces) if self.planes is None else None
        if self.planes is not None:
            self.planes = np.unique(self.planes, axis=0)
        self.triangles = vertices[faces]
        normals = np.cross(
            self.triangles[:, 1] - self.triangles[:, 0], self.triangles[:, 2] - self.triangles[:, 0]
        )
        self.normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-15)
        self.position = objects[:, :3] * [0.01, -0.01, 0.01]
        self.rotation = F @ Rotation.from_quat(objects[:, 3:7]).as_matrix() @ F
        bottom = self.position[:, 2] + (self.rotation[:, 2, :] @ self.vertices.T).min(axis=1)
        support = max(np.median(bottom[:5]), np.median(bottom[-5:]))
        # Separate an actual lift from the millimetre-scale tilt/registration
        # variation of a supported slide. Once lifted, keep approach and
        # landing frames down to the support plane's resolution.
        self.airborne = (bottom > support + 0.001) & (bottom.max() > support + 0.015)

    def nearest(self, points):
        shape = points.shape
        distances, faces, closest = self.tree.squared_distance(
            self.vertices, self.faces, np.ascontiguousarray(points.reshape(-1, 3))
        )
        return (
            closest.reshape(shape),
            np.sqrt(np.maximum(distances, 0.0)).reshape(shape[:-1]),
            faces.reshape(shape[:-1]),
        )

    def anchor(self, observed, approach, authored_outward, palm_width):
        closest, _, face = self.nearest(observed[None, :])
        point = closest[0]
        if self.planes is not None:
            normals = self.planes[:, :3]
            distances = normals @ point + self.planes[:, 3]
            cost = (
                np.abs(distances) / palm_width
                - 0.7 * (normals @ authored_outward)
                - 0.18 * (normals @ approach)
            )
            plane = int(np.argmin(cost))
            normal = normals[plane]
            point = point - distances[plane] * normal
        else:
            normal = self.normals[face[0]]
            normal = normal if normal @ approach >= 0 else -normal
        return point, normal

    def world_to_local(self, points, frame):
        return (points - self.position[frame]) @ self.rotation[frame]

    def scan_pairs(self, points, faces):
        return self.scan.query(points, faces)

    def place_pad(self, anchor, outward, offsets):
        """Keep distributed palm samples inside the finite material surface."""
        if self.planes is None:
            projected, _, _ = self.nearest(anchor + offsets)
            return projected + 0.0013 * outward
        _, _, axes = np.linalg.svd(outward[None], full_matrices=True)
        tangent = axes[1:].T
        nearby = self.planes[:, :3] @ outward < 0.99999
        normals = self.planes[nearby, :3]
        b = self.planes[nearby, 3]
        limits = -(normals @ anchor + b + (offsets @ normals.T).max(axis=0)) - 0.001
        feasible = minimize(
            lambda x: float(x @ x),
            np.zeros(2),
            jac=lambda x: 2.0 * x,
            constraints=[LinearConstraint(normals @ tangent, -np.inf, limits)],
            method="SLSQP",
            options={"ftol": 1e-10, "maxiter": 35},
        )
        correction = tangent @ feasible.x if feasible.success else np.zeros(3)
        projected, _, _ = self.nearest(anchor + correction + offsets)
        return projected + 0.0013 * outward

    def witnesses(self, hand, world):
        queries = []
        for frame, pose in enumerate(world):
            local = self.world_to_local(hand.skin.reference.points(pose), frame)
            in_bounds = ((local >= self.bounds[0] - 0.005) & (local <= self.bounds[1] + 0.005)).all(
                axis=1
            )
            if self.scan is None:
                ids = np.flatnonzero(in_bounds)
                if len(ids):
                    signed = (local[ids] @ self.planes[:, :3].T + self.planes[:, 3]).max(axis=1)
                    deepest = np.argsort(signed)[:16]
                    queries.extend(
                        (frame, i) for i in ids[deepest] if signed[deepest].min() < 0.004
                    )
            elif in_bounds.any():
                hit, obj = self.scan_pairs(local, hand.skin.faces)
                if len(hit):
                    triangles = hand.skin.faces[hit]
                    normals = self.normals[obj]
                    exterior = hand.normals[frame]
                    agreement = normals @ exterior
                    wrist = self.world_to_local(pose[hand.palm, :3] * [0.01, -0.01, 0.01], frame)
                    wrist_side = (normals * (wrist - self.triangles[obj, 0])).sum(axis=-1)
                    signs = np.where(
                        np.where(np.abs(agreement) >= 0.25, agreement, wrist_side) < 0.0, -1, 1
                    )
                    corner_distance = (
                        (local[triangles] - self.triangles[obj, :1]) * normals[:, None]
                    ).sum(axis=-1)
                    danger = -(corner_distance * signs[:, None]).min(axis=-1)
                    deepest = np.argsort(danger)[-40:]
                    spread = np.linspace(0, len(hit) - 1, min(len(hit), 24), dtype=int)
                    for index in np.unique(np.r_[deepest, spread]):
                        queries.append((frame, *triangles[index], obj[index], signs[index]))
        return np.asarray(queries, dtype=int)


@dataclass
class Hand:
    skin: NativeHandSkin
    palm: int
    pad: np.ndarray
    anatomical_normal: np.ndarray
    active: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    targets: np.ndarray
    spans: np.ndarray
    tangent_axes: np.ndarray
    sheets: list
    contact_triangles: np.ndarray
    witnesses: np.ndarray
    fixed: np.ndarray | None
    fixed_witness: tuple | None = None


def create_hand(
    rig, surface, binding, side, column, flags, source_anchor, source_normal, reference
):
    palm = rig.palms[column]
    skin = NativeHandSkin(
        binding, side, rig.names, rig.world[:, :, 7:10], rig.positions.device, torch.float32
    )
    pad, normal, heading = palm_samples(rig, palm, skin, side)
    active = flags[:, column]
    points = np.zeros((len(active), 3))
    normals = np.zeros_like(points)
    targets = np.zeros((len(active), len(pad), 3))
    labels = np.full(len(active), -1, dtype=int)
    tangents = []
    sheets = []
    seed = rig.positions[:, palm].cpu().numpy()
    anatomical = rig.rotations[:, palm].cpu().numpy() @ normal
    local_seed = np.einsum("ti,tij->tj", seed - surface.position, surface.rotation)
    local_normal = np.einsum("ti,tij->tj", anatomical, surface.rotation)
    patch = skin.reference.points(rig.world[0])[pad]
    world_heading = rig.rotations[:, palm].cpu().numpy() @ heading
    local_heading = np.einsum("ti,tij->tj", world_heading, surface.rotation)
    span = np.column_stack((world_heading[0], np.cross(anatomical[0], world_heading[0])))
    footprint = (patch - patch.mean(axis=0)) @ span
    palm_width = max(float(np.ptp(footprint[:, 1])), 0.02)
    for group, (start, stop) in enumerate(spans(active)):
        anchor = np.median(source_anchor[start:stop, column], axis=0)
        wrist_side = np.median(local_seed[start:stop], axis=0) - anchor
        authored_outward = -np.median(local_normal[start:stop], axis=0)
        approach = unit(wrist_side + 0.05 * authored_outward)
        intent = unit(-np.median(source_normal[start:stop, column], axis=0))
        point, outward = surface.anchor(anchor, approach, intent, palm_width)
        forward = np.median(local_heading[start:stop], axis=0)
        forward -= (forward @ outward) * outward
        if np.linalg.norm(forward) < 1e-4:
            forward = np.cross(np.eye(3)[np.argmin(np.abs(outward))], outward)
        forward = unit(forward)
        across = np.cross(-outward, forward)
        offsets = footprint @ np.stack((forward, across))
        if surface.scan is None:
            targets[start:stop] = surface.place_pad(point, outward, offsets)
            points[start:stop] = targets[start:stop].mean(axis=1) - 0.0013 * outward
        else:
            chart = ContactSheet(
                surface.triangles,
                point,
                forward,
                across,
                outward,
                max(0.13, 3.0 * palm_width),
                rig.positions.device,
            )
            sheets.append((np.arange(start, stop), chart))
            targets[start:stop] = chart.project(point + offsets, 0.0022)
            points[start:stop] = chart.project(point[None], 0.0)[0]
        normals[start:stop] = outward
        labels[start:stop] = group
        tangents.append(np.stack((forward, across)) * min(0.034, palm_width))
    axes = np.asarray(tangents).reshape(-1, 2, 3)
    triples = np.asarray(list(combinations(range(len(pad)), 3)))
    corners = footprint[triples]
    a, b = (corners[:, 1:] - corners[:, :1]).transpose(1, 0, 2)
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    contact_triangles = triples[area >= min(0.00045, 0.65 * area.max())]
    return Hand(
        skin,
        palm,
        pad,
        normal,
        active,
        points,
        normals,
        targets,
        labels,
        axes,
        sheets,
        contact_triangles,
        np.empty(0, dtype=int),
        reference,
    )


def local_paired(hand, positions, rotations, prop, basis, frame, ids):
    points = paired_points(hand.skin, positions, rotations, frame, ids)
    return (points - prop[frame, None]) @ basis[frame]


def collision_loss(hand, surface, positions, rotations, prop, basis, planes):
    witnesses = hand.witnesses
    if not len(witnesses):
        return positions.sum() * 0.0
    frame = witnesses[:, 0]
    if surface.scan is None:
        local = local_paired(hand, positions, rotations, prop, basis, frame, witnesses[:, 1:2])
        depth = torch.relu(0.0005 - convex_signed_planes(local, planes))
    else:
        local = local_paired(hand, positions, rotations, prop, basis, frame, witnesses[:, 1:4])
        triangles = torch.as_tensor(
            surface.triangles[witnesses[:, 4]], device=positions.device, dtype=positions.dtype
        )
        signed = pair_separation_depth(local, triangles, return_signed=True)
        depth = torch.relu(signed + 0.0010)
    flat = depth.square().reshape(len(frame), -1).amax(dim=-1)
    frame_max = torch.zeros(len(positions), device=flat.device, dtype=flat.dtype)
    frame_max = frame_max.scatter_reduce(
        0, torch.as_tensor(frame, device=flat.device), flat, reduce="amax"
    )
    return depth.square().mean() + frame_max.mean() + 0.25 * flat.max()


def rotation_steps(values):
    relative = Rotation.from_quat(values[1:]) * Rotation.from_quat(values[:-1]).inv()
    return np.degrees(relative.magnitude())


def grip_goal(hand, surface, world, start, stop):
    """Select one feasible material patch from the fitted, anatomically facing grasp."""
    outward = hand.normals[start]
    _, _, axes = np.linalg.svd(outward[None], full_matrices=True)
    tangent = axes[1:]
    planes = surface.planes
    candidates = []
    frames = np.unique(np.linspace(start, stop - 1, min(13, stop - start), dtype=int))
    for frame in frames:
        grip = surface.world_to_local(hand.skin.reference.points(world[frame]), frame)
        center = grip[hand.pad].mean(axis=0)
        for angles in (
            (0, 0),
            (-7, 0),
            (7, 0),
            (0, -7),
            (0, 7),
            (-12, 0),
            (12, 0),
            (0, -12),
            (0, 12),
        ):
            rotation = Rotation.from_rotvec(np.deg2rad(angles) @ tangent).as_matrix()
            moved = (grip - center) @ rotation.T + center
            pad = moved[hand.pad]
            distances = (pad - hand.points[frame]) @ outward
            for shift in (-0.006, -0.003, 0.0, 0.003, 0.006):
                near = (distances + shift <= 0.005) & (distances + shift >= -0.002)
                if near.sum() < 3:
                    continue
                signed = (
                    moved @ planes[:, :3].T + planes[:, 3] + shift * (planes[:, :3] @ outward)
                ).max(axis=1)
                depth = max(0.0, -signed.min())
                near &= signed[hand.pad] <= 0.005
                if near.sum() < 3:
                    continue
                try:
                    area = ConvexHull(pad[near] @ tangent.T).volume * 10000.0
                except QhullError:
                    continue
                # Keep thin areas and deeply intersecting templates out of
                # the hold. Favor clearance before adding more palm coverage.
                value = min(area, 18.0) - 1300.0 * depth - 0.025 * np.linalg.norm(angles) ** 2
                value -= 1300.0 * max(depth - 0.003, 0.0)
                if hand.fixed is not None:
                    source_gap = np.linalg.norm(moved + shift * outward - hand.fixed, axis=-1).min()
                    value -= 310.0 * source_gap
                candidates.append(
                    (value, pad + shift * outward, frame, rotation, center, shift * outward)
                )
    return max(candidates, key=lambda candidate: candidate[0])[1:] if candidates else None


def fit(
    rig,
    vertices,
    faces,
    binding,
    flags,
    anchors,
    source_normal,
    references,
    fps,
    *,
    steps,
    warm=None,
    lock_grip=False,
    source_arms,
    depth_budget_mm=None,
):
    """Use one geometric objective for all pose adapters."""
    t = rig.t

    surface = ObjectSurface(vertices, faces, rig.data["objects"])
    source_normal = contact_intent(anchors, source_normal, flags)
    hands = [
        create_hand(
            rig, surface, binding, side, col, flags, anchors, source_normal, references.get(side)
        )
        for col, side in enumerate(SIDES)
    ]
    duration = (len(flags) - 1) / fps
    seconds = np.arange(len(flags)) / fps
    holding = flags.all(axis=1) & surface.airborne
    interval = (0.078 if lock_grip else 0.135) if holding.sum() > 0.12 * len(flags) else 0.30
    knots = np.r_[np.zeros(4), np.arange(interval, duration, interval), np.full(4, duration)]
    weights = t(BSpline.design_matrix(seconds, knots, 3).toarray())
    start = np.zeros((weights.shape[1], len(rig.limit)))
    if warm is not None:
        normalized = rig.corrections_from(warm) / rig.limit.cpu().numpy()
        start = np.linalg.lstsq(weights.cpu().numpy(), normalized, rcond=None)[0].clip(-1.0, 1.0)
    params = torch.nn.Parameter(t(start))
    shifts = [torch.nn.Parameter(t(np.zeros((len(hand.tangent_axes), 2)))) for hand in hands]
    optimizer = torch.optim.Adam([params, *shifts], lr=0.016 if warm is not None else 0.022)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1), eta_min=0.0025)
    speed_limit = np.column_stack(
        [np.maximum(rotation_steps(rig.world[:, hand.palm, 3:7]) + 1.0, 2.8) for hand in hands]
    )
    chord_limit = t(8 * np.sin(np.deg2rad(speed_limit) / 2.0) ** 2)
    prop, basis = t(surface.position), t(surface.rotation)
    arm_targets = {side: t(source_arms[side]) for side in SIDES}

    planes = t(surface.planes) if surface.planes is not None else None

    seed_rotation = rig.rotations[:, rig.palms]

    refresh = set(range(0, steps, max(1, steps // 8)))
    samples = [
        np.linspace(0, len(hand.skin.local) - 1, min(len(hand.skin.local), 320), dtype=int)
        for hand in hands
    ]
    sheet_ids = [[] for _ in hands]
    grip_locks = [[] for _ in hands]
    if lock_grip:
        if warm is None or planes is None:
            raise ValueError("A refined grip on a certified solid is required for material lock")
        for hand, locks in zip(hands, grip_locks, strict=True):
            f = np.flatnonzero(hand.active)
            for start, stop in spans(hand.active & holding):
                template = grip_goal(hand, surface, warm["world"], start, stop)
                if template is None:
                    continue
                target = template[0]

                blend = np.minimum(f - start, stop - 1 - f)
                blend = np.clip((blend + 5) / 5, 0.0, 1.0)
                blend = blend * blend * (3.0 - 2.0 * blend)
                locks.append((t(target), t(blend), (f >= start) & (f < stop)))
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        correction = (weights @ params) * rig.limit
        positions, rotations = rig.forward(correction)

        if step in refresh:
            world = rig.encode(positions, rotations)
            for index, hand in enumerate(hands):
                if surface.scan is None:
                    hand.witnesses = surface.witnesses(hand, world)
                else:
                    selected = []
                    with torch.no_grad():
                        for f, chart in hand.sheets:
                            ids = np.arange(len(hand.skin.local))
                            local = (
                                hand.skin.points(positions[f], rotations[f], ids) - prop[f, None]
                            ) @ basis[f]
                            depth = chart.depth(local)
                            selected.append(
                                depth.topk(min(32, len(ids)), dim=-1).indices.cpu().numpy()
                            )
                    sheet_ids[index] = selected
                    if step == 0 or step in sorted(refresh)[2::2]:
                        hand.witnesses = surface.witnesses(hand, world)
                hand.fixed_witness = material_witness(hand, surface, world)
        velocity = torch.diff(correction, dim=0) * fps
        acceleration = torch.diff(velocity, dim=0) * fps
        loss = 0.02 * correction.square().mean() + 0.03 * velocity.square().mean()
        if acceleration.numel():
            loss = loss + 0.0006 * acceleration.square().mean()

        palm_r = rotations[:, rig.palms]
        chord = (palm_r - seed_rotation).square().sum(dim=(-1, -2))
        loss = loss + 0.04 * chord.mean() + 3.0 * torch.relu(chord - 2.55).square().mean()
        change = torch.diff(palm_r - seed_rotation, dim=0) * fps
        palm_steps = torch.diff(palm_r, dim=0).square().sum(dim=(-1, -2))
        excess = torch.relu(palm_steps - chord_limit)
        loss = (
            loss
            + 0.05 * change.square().mean()
            + 120 * excess.square().mean()
            + 45 * excess.square().max()
        )
        angular_curvature = torch.diff(palm_r, n=2, dim=0) * fps**2
        loss = loss + 0.00055 * angular_curvature.square().mean()
        for side, target in arm_targets.items():
            arm_error = (
                (rig.arm_directions(positions, rotations, basis, side) - target)
                .square()
                .sum(dim=-1)
            )
            # The same anatomical directions drive the source-faithfulness
            # score. Penalize both the sequence and the tail through turns.
            tail = arm_error.flatten().topk(max(1, arm_error.numel() // 10)).values
            loss = loss + (2.8 * arm_error.mean() + 2.4 * tail.mean())
        for index, (hand, shift) in enumerate(zip(hands, shifts, strict=True)):
            ids = samples[index]
            if planes is not None:
                loss = loss + 8500.0 * collision_loss(
                    hand, surface, positions, rotations, prop, basis, planes
                )
                points = (hand.skin.points(positions, rotations, ids) - prop[:, None]) @ basis
                depth = torch.relu(0.0005 - convex_signed_planes(points, planes))
                loss = loss + 2400 * depth.amax(dim=1).square().mean()
                loss = loss + 95000 * torch.relu(depth - 0.0021).square().amax(dim=1).mean()
                if depth_budget_mm is not None:
                    budget = 0.001 * depth_budget_mm
                    excess_depth = torch.relu(depth.amax(dim=1) - budget)
                    loss = (
                        loss
                        + 450000 * excess_depth.square().mean()
                        + 85000 * excess_depth.square().max()
                    )
            else:
                loss = loss + 195000.0 * collision_loss(
                    hand, surface, positions, rotations, prop, basis, planes
                )
                for (f, chart), extra in zip(hand.sheets, sheet_ids[index], strict=True):
                    points = (
                        hand.skin.points(positions[f], rotations[f], ids) - prop[f, None]
                    ) @ basis[f]
                    whole = chart.depth(points, margin=0.0015)
                    close = chart.depth(
                        local_paired(hand, positions, rotations, prop, basis, f, extra),
                        margin=0.0015,
                    )
                    loss = loss + 4800 * whole.amax(dim=1).square().mean()
                    loss = (
                        loss
                        + 12000 * close.square().mean()
                        + 7000 * close.amax(dim=1).square().mean()
                    )
            if hand.fixed_witness is not None:
                frames, face_ids, barycentric = hand.fixed_witness
                triangle = local_paired(hand, positions, rotations, prop, basis, frames, face_ids)
                fixed = (triangle * t(barycentric)[:, :, None]).sum(1)
                error = (fixed - t(hand.fixed)).square().sum(-1)
                tail = error.topk(max(1, len(error) // 10)).values
                loss = loss + 2100.0 * error.mean() + 1700.0 * tail.mean()

            if not hand.active.any():
                continue
            f = np.flatnonzero(hand.active)
            pad = (hand.skin.points(positions[f], rotations[f], hand.pad) - prop[f, None]) @ basis[
                f
            ]

            target = t(hand.points[f])
            normal = t(hand.normals[f])
            residual = pad - target[:, None]
            gap = (residual * normal[:, None]).sum(-1)
            tangent = residual.mean(1) - gap.mean(1)[:, None] * normal
            facing = ((rotations[f, hand.palm] @ t(hand.anatomical_normal))[:, None] @ basis[f])[
                :, 0
            ]
            goal = t(hand.targets[f])
            if planes is not None:
                groups = hand.spans[f]
                move = (shift[groups, None] @ t(hand.tangent_axes[groups]))[:, 0]
                goal = goal + move[:, None]
                allowed = planes[:, :3] @ normal.T < 0.99999
                outside = goal @ planes[:, :3].T + planes[:, 3]
                loss = (
                    loss
                    + 2200 * (torch.relu(outside) * allowed.T[:, None]).square().amax(dim=-1).mean()
                )
                loss = loss + 85 * move.square().sum(-1).mean()
            patch_loss = (pad - goal).square().sum(-1)
            grip_blend = torch.zeros(len(f), device=pad.device, dtype=pad.dtype)
            for target, blend, in_hold in grip_locks[index]:
                grip_blend = torch.maximum(grip_blend, blend)
                error = (pad - target[None]).square().sum(-1)
                weight = 22000.0 + 40000.0 * step / steps
                loss = loss + weight * (error * blend[:, None]).mean()
                loss = loss + 0.22 * weight * error[in_hold].mean(dim=-1).max()
            patch_weight = 2400.0
            loss = loss + patch_weight * (patch_loss * (1.0 - grip_blend[:, None])).mean()
            if planes is not None:
                loss = loss + 2200 * ((gap - 0.0019).square() * (1.0 - grip_blend[:, None])).mean()
                surface_distance = convex_signed_planes(pad, planes)
                distance = torch.maximum(gap - 0.004, -0.0016 - gap)
                violation = torch.relu(torch.maximum(distance, surface_distance - 0.0045))
                spread = violation[:, hand.contact_triangles].amax(dim=-1).amin(dim=-1)
                loss = loss + 30000.0 * spread.square().mean() + 7000.0 * spread.square().max()
            loss = loss + 45 * tangent.square().sum(-1).mean()
            loss = loss + 2.2 * torch.relu((facing * normal).sum(-1) + 0.96).square().mean()
            for start, stop in spans(hand.active & holding):
                in_hold = (f >= start) & (f < stop)
                stable = pad[in_hold]
                hold_error = (stable - stable.mean(dim=0)).square().sum(-1)
                loss = loss + 10000 * hold_error.mean() + 12000 * hold_error.amax(dim=0).mean()
            contiguous = np.diff(f) == 1
            if contiguous.any():
                drift = torch.diff(pad, dim=0)[contiguous]
                loss = loss + 950 * drift.square().sum(-1).mean()
                surface_normal = normal[1:][contiguous]
                tangent = (
                    drift
                    - (drift * surface_normal[:, None]).sum(-1, keepdim=True)
                    * surface_normal[:, None]
                )
                travel = torch.sqrt(tangent.square().sum(-1) + 1e-8) - 0.0001
                loss = loss + 320.0 * travel.mean() + 7600.0 * tangent.square().sum(-1).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite palm fitting objective")
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            params.clamp_(-1.0, 1.0)
            for shift in shifts:
                shift.clamp_(-1.0, 1.0)

    with torch.no_grad():
        correction = (weights @ params) * rig.limit

        result = rig.export(correction, *rig.forward(correction))

    for key in ("objects", "source_frames", "blend_frames", "blend_alpha"):
        np.testing.assert_array_equal(result[key], rig.data[key])
    np.testing.assert_array_equal(result["world"][:, rig.locked], rig.world[:, rig.locked])
    return result
