"""Placement of a rigid carry prop in the current anatomical frame."""

from __future__ import annotations

import math

import numpy as np


def carried_box_heading(actor_yaw, body_forward, blend):
    """Keep the lift heading at entry and follow the evaluated body through turns."""
    dx, dy = body_forward[:2]
    if not np.isfinite((dx, dy)).all() or np.hypot(dx, dy) < 1.e-6:
        return actor_yaw
    body_yaw = float(np.degrees(np.arctan2(dy, dx)))
    delta = (body_yaw - actor_yaw + 180.) % 360. - 180.
    return actor_yaw + blend * delta


def carry_correction_limits(arm_reaches, half_extent, elapsed):
    """Scale correction speed and settling time by the rig and the held prop."""
    arm_length = min(arm_reaches)
    load_ratio = min(1., float(np.linalg.norm(half_extent)) / arm_length)
    return (
        0.10 * (1. + 2. * load_ratio),
        1.8 * arm_length * elapsed / (1. + load_ratio),
    )


def stabilize_carry_heading(previous, hip_forward, shoulders, actor_yaw, blend,
                            held_offset, arm_reaches, half_extent, elapsed, turning):
    """Use both the pelvis and the supporting upper body for the held heading."""
    length = min(arm_reaches)
    lever = max(length, math.hypot(*held_offset[:2]) + math.hypot(*half_extent[:2]))
    hip_yaw = carried_box_heading(actor_yaw, hip_forward, 1.)
    left, right = shoulders
    shoulder_forward = (right[1] - left[1], left[0] - right[0])
    shoulder_yaw = carried_box_heading(hip_yaw, shoulder_forward, 1.)
    orientation = hip_yaw + lever / (lever + length) * (shoulder_yaw - hip_yaw)
    heading = actor_yaw + blend * ((orientation - actor_yaw + 180.) % 360. - 180.)
    if previous is None:
        return heading
    # Preserve ordinary motion directly and bound only steps that require
    # excessive box-edge travel relative to the length of the shorter arm.
    limit = math.degrees((5.2 if turning else 4.4) * length * elapsed / lever)
    offset = (heading - previous + 180.) % 360. - 180.
    return previous + max(-limit, min(limit, offset))


def limit_carry_sway(lateral_cm, rotation_degrees, arm_reaches, wrist_offsets, half_extent):
    """Bound the authored sideways motion by its displacement at the grip."""
    arm_length = min(arm_reaches)
    wrist_radius = max((math.hypot(*wrist) for wrist in wrist_offsets), default=0.0)
    grip_radius = max(math.hypot(*half_extent), wrist_radius)
    rotation_travel = grip_radius * math.radians(math.hypot(*rotation_degrees))
    excursion = abs(lateral_cm) + rotation_travel
    # A larger lever uses more of the short arm's comfortable motion range.
    budget = 0.10 * arm_length / (1.0 + grip_radius / arm_length)
    scale = budget / math.hypot(budget, excursion)
    return lateral_cm * scale, tuple(angle * scale for angle in rotation_degrees)


def periodic_carry_residuals(samples):
    """Keep the authored motion within a carry cycle and remove its net drift."""
    values = np.asarray(samples, dtype=float).copy()
    values[:, 3:6] = np.rad2deg(np.unwrap(np.deg2rad(values[:, 3:6]), axis=0))
    values -= np.linspace(values[0], values[-1], len(values))
    return tuple(tuple(float(value) for value in frame) for frame in values)


def fit_reachable_wrist_on_box_face(wrist, shoulder, wrist_from_palm, face_axis, half_extent, reach):
    """Move a palm along its acquired box face to restore elbow flexion."""
    wrist = np.asarray(wrist, dtype=float)
    shoulder = np.asarray(shoulder, dtype=float)
    wrist_from_palm = np.asarray(wrist_from_palm, dtype=float)
    delta = wrist - shoulder
    tangent = delta.copy()
    tangent[face_axis] = 0.0
    radius = np.sqrt(max((0.90 * reach) ** 2 - delta[face_axis] ** 2, 0.0))
    scale = min(1.0, radius / max(float(np.linalg.norm(tangent)), 1e-8))
    adjusted = shoulder + tangent * scale
    adjusted = np.clip(adjusted - wrist_from_palm, -np.asarray(half_extent), half_extent) + wrist_from_palm
    adjusted[face_axis] = wrist[face_axis]
    if np.linalg.norm(adjusted - shoulder) < np.linalg.norm(delta):
        return tuple(float(value) for value in adjusted)
    return None


def solve_box_center(
    preferred,
    pelvis,
    clearance_axis,
    torso_support_cm,
    half_extent_cm,
    box_axes,
    shoulders,
    arm_reach_cm,
    wrist_offsets=(),
    *,
    keep_grasp=False,
    torso_clearance_blend=1.0,
):
    """Keep the torso and box separated while preserving both wrist contacts.

    The direction comes from the authored grip in anatomical coordinates. The
    box support in that direction comes from its actual oriented dimensions.
    Each fixed wrist contact gives a sphere of reachable box centres. Projection
    seeks the closest pose to the authored grip subject to those three bounds.
    """
    normal = np.asarray(clearance_axis, dtype=float)
    half_extent = np.asarray(half_extent_cm, dtype=float)
    axes = np.asarray(box_axes, dtype=float)
    box_support = float(np.abs(axes @ normal) @ half_extent)
    limit = float(torso_support_cm) + box_support + 1.0
    origin = np.asarray(pelvis, dtype=float)
    desired = np.asarray(preferred, dtype=float) - origin
    # Start an acquired grip at the observed lift pose. Blend in the
    # conservative torso plane while the caller checks the real mesh.
    limit -= (1.0 - torso_clearance_blend) * max(0.0, limit - float(desired @ normal))
    reaches = tuple(
        (np.asarray(shoulder) - origin - np.asarray(wrist_offset), float(reach) * 0.97)
        for shoulder, wrist_offset, reach in zip(shoulders, wrist_offsets, arm_reach_cm)
    )

    def clear_torso(center):
        return center + max(limit - float(center @ normal), 0.0) * normal

    def within_reach(point, shoulder, reach):
        delta = point - shoulder
        distance = float(np.linalg.norm(delta))
        return shoulder + min(1.0, reach / max(distance, 1e-8)) * delta

    # Dykstra projections retain the preferred centre when it is feasible.
    # Work relative to the current pelvis so the solver has no world-space lag.
    center = desired.copy()
    residuals = [np.zeros(3) for _ in range(1 + len(reaches))]
    for _ in range(20):
        previous = center.copy()
        moved = center + residuals[0]
        center = clear_torso(moved)
        residuals[0] = moved - center
        for index, (shoulder, reach) in enumerate(reaches, 1):
            moved = center + residuals[index]
            center = within_reach(moved, shoulder, reach)
            residuals[index] = moved - center
        if np.linalg.norm(center - previous) < 1e-4 and center @ normal >= limit - 1e-4:
            break

    center = clear_torso(center)
    if keep_grasp:
        # An acquired material point cannot move when the conservative torso
        # plane conflicts with the wrist reach. Keep the closest feasible grip.
        for _ in range(20):
            previous = center.copy()
            for shoulder, reach in reaches:
                center = within_reach(center, shoulder, reach)
            if np.linalg.norm(center - previous) < 1e-4:
                break
    overreach_cm = max(
        (max(0.0, float(np.linalg.norm(center - shoulder)) - reach)
         for shoulder, reach in reaches),
        default=0.0,
    )
    clearance_cm = float(center @ normal) - float(torso_support_cm) - box_support
    return tuple(float(value) for value in center + origin), overreach_cm, clearance_cm
