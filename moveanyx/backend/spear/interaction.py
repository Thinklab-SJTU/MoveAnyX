"""SPEAR implementation of humanoid-object interactions."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from statistics import median
from typing import Any

from ...humanoid import Humanoid
from moveanyx.interactions.fetch import FetchInteraction
from moveanyx.hoi.model import HoiNavInteraction, HoiNavPlaybackMode
from moveanyx.interactions.model import (
    BoxingInteraction,
    CarryHoldDirection,
    CarryInteraction,
    DoorInteraction,
    DoorMode,
    Interaction,
    InteractionMode,
    InteractionStatus,
    InteractionTarget,
    KickInteraction,
    PressButtonInteraction,
    PullInteraction,
    PushInteraction,
    SitInteraction,
)
from ...humanoid import AnimationRequest
from .carry_transport import (
    carried_box_heading, carry_correction_limits, fit_reachable_wrist_on_box_face,
    limit_carry_sway, periodic_carry_residuals, solve_box_center, stabilize_carry_heading,
)


def _carry_box_entry_blend(elapsed_seconds: float, transition_seconds: float) -> float:
    if elapsed_seconds <= 0.0:
        return 0.0
    if elapsed_seconds >= transition_seconds:
        return 1.0
    alpha = elapsed_seconds / transition_seconds
    return alpha * alpha * (3.0 - 2.0 * alpha)


def _bind_native_action_assets(interaction, assets):
    """Resolve native action slots against the actor's animation library."""
    if isinstance(interaction, HoiNavInteraction) or not assets:
        return interaction
    if isinstance(interaction, CarryInteraction):
        slots = {
            "pickup_animation_asset": "carry_pickup",
            "idle_animation_asset": "carry_hold",
            "walk_animation_asset": "carry_walk",
            "place_animation_asset": "carry_place",
        }
    elif isinstance(interaction, (PushInteraction, PullInteraction)):
        slots = {
            "animation_asset": interaction.kind,
            "stop_animation_asset": f"{interaction.kind}_stop",
        }
    elif isinstance(interaction, (BoxingInteraction, KickInteraction, PressButtonInteraction, SitInteraction)):
        slots = {"animation_asset": interaction.kind}
    else:
        return interaction
    overrides = {
        field.name: assets[key]
        for field in fields(interaction)
        if (key := slots.get(field.name)) in assets
        and getattr(interaction, field.name) == field.default
    }
    return replace(interaction, **overrides) if overrides else interaction


def _field(value: dict[str, Any], name: str, default: Any = None) -> Any:
    if "ReturnValue" in value:
        value = value["ReturnValue"]
    normalized = {key.replace("_", "").lower(): item for key, item in value.items()}
    return normalized.get(name.replace("_", "").lower(), default)


def _vector(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        normalized = {str(key).lower(): item for key, item in value.items()}
        return {axis: float(normalized.get(axis.lower(), 0.0)) for axis in "XYZ"}
    return {
        axis: float(getattr(value, axis, getattr(value, axis.lower(), 0.0)))
        for axis in "XYZ"
    }


def _grip_basis(left: tuple[float, float, float],
                right: tuple[float, float, float]):
    """Return center, forward/side/up basis, and hand span.

    A two-hand frame is independent of the humanoid actor yaw.  This matters
    during path following: the navigation controller can turn the actor while
    the authored upper-body overlay and its two wrists are still blending.
    """
    center = tuple(0.5 * (left[i] + right[i]) for i in range(3))
    side_raw = tuple(right[i] - left[i] for i in range(3))
    span = math.sqrt(sum(value * value for value in side_raw))
    if span <= 1e-6:
        side = (0.0, 1.0, 0.0)
    else:
        side = tuple(value / span for value in side_raw)
    # Cross(side, world-up).  For the canonical UE pose, +Y is the right-hand
    # direction and this yields +X, the character forward direction.
    forward_raw = (side[1], -side[0], 0.0)
    forward_length = math.hypot(forward_raw[0], forward_raw[1])
    if forward_length <= 1e-6:
        forward = (1.0, 0.0, 0.0)
    else:
        forward = tuple(value / forward_length for value in forward_raw)
    # Cross(forward, side), re-normalized because the hand segment can tilt.
    up_raw = (
        forward[1] * side[2] - forward[2] * side[1],
        forward[2] * side[0] - forward[0] * side[2],
        forward[0] * side[1] - forward[1] * side[0],
    )
    up_length = math.sqrt(sum(value * value for value in up_raw))
    up = ((0.0, 0.0, 1.0) if up_length <= 1e-6 else
          tuple(value / up_length for value in up_raw))
    return center, (forward, side, up), span


def _body_grip_basis(
    pelvis: tuple[float, float, float],
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[tuple[float, float, float], ...]:
    """Build a full body-relative frame from pelvis and both palm pads.

    A two-hand frame fixes the hand midpoint and span but leaves the prop's
    relation to the torso unconstrained. That ambiguity can rotate a valid
    grasp back through the abdomen when UE evaluates a slightly different
    SMPL-X hand triangle. The pelvis supplies the missing third landmark.
    """
    center = tuple(0.5 * (left[i] + right[i]) for i in range(3))
    side_raw = tuple(right[i] - left[i] for i in range(3))
    side_length = math.sqrt(sum(value * value for value in side_raw))
    side = ((0.0, 1.0, 0.0) if side_length <= 1e-6 else
            tuple(value / side_length for value in side_raw))
    torso_raw = tuple(center[i] - pelvis[i] for i in range(3))
    side_component = sum(torso_raw[i] * side[i] for i in range(3))
    forward_raw = tuple(
        torso_raw[i] - side_component * side[i] for i in range(3)
    )
    forward_length = math.sqrt(sum(value * value for value in forward_raw))
    if forward_length <= 1e-6:
        forward = _grip_basis(left, right)[1][0]
    else:
        forward = tuple(value / forward_length for value in forward_raw)
    up_raw = (
        forward[1] * side[2] - forward[2] * side[1],
        forward[2] * side[0] - forward[0] * side[2],
        forward[0] * side[1] - forward[1] * side[0],
    )
    up_length = math.sqrt(sum(value * value for value in up_raw))
    up = ((0.0, 0.0, 1.0) if up_length <= 1e-6 else
          tuple(value / up_length for value in up_raw))
    return (forward, side, up)


def _map_object_through_body_grip(
    source_object: tuple[float, float, float],
    source_pelvis: tuple[float, float, float],
    source_left: tuple[float, float, float],
    source_right: tuple[float, float, float],
    live_pelvis: tuple[float, float, float],
    live_left: tuple[float, float, float],
    live_right: tuple[float, float, float],
) -> tuple[
    tuple[float, float, float], tuple[tuple[float, float, float], ...]
]:
    """Map a prop with the pelvis/palm triangle as the rigid reference."""
    source_basis = _body_grip_basis(source_pelvis, source_left, source_right)
    live_basis = _body_grip_basis(live_pelvis, live_left, live_right)
    offset = tuple(source_object[i] - source_pelvis[i] for i in range(3))
    coordinates = tuple(
        sum(offset[i] * axis[i] for i in range(3)) for axis in source_basis
    )
    location = tuple(
        live_pelvis[i]
        + sum(coordinates[j] * live_basis[j][i] for j in range(3))
        for i in range(3)
    )
    return location, live_basis


def _two_hand_object_location(
    source_object: tuple[float, float, float],
    source_left: tuple[float, float, float],
    source_right: tuple[float, float, float],
    live_left: tuple[float, float, float],
    live_right: tuple[float, float, float],
    residual_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[tuple[float, float, float], tuple[tuple[float, float, float], ...]]:
    """Map an authored object point from its source hands to the live hands.

    The former implementation treated the source recording's world-space
    object offset as actor-local and then rotated it by navigation yaw.  That
    produces visible drift on turns.  This frame maps forward/side/up relative
    to the actual wrist pair; the side coordinate scales with retargeted hand
    span so the object keeps the same normalized position between both hands.
    """
    source_center, source_basis, source_span = _grip_basis(source_left, source_right)
    live_center, live_basis, live_span = _grip_basis(live_left, live_right)
    source_offset = tuple(source_object[i] - source_center[i] for i in range(3))
    coordinates = [
        sum(source_offset[i] * axis[i] for i in range(3))
        for axis in source_basis
    ]
    if source_span > 1e-6:
        coordinates[1] *= live_span / source_span
    coordinates = [coordinates[i] + residual_local[i] for i in range(3)]
    location = tuple(
        live_center[i] + sum(coordinates[j] * live_basis[j][i] for j in range(3))
        for i in range(3)
    )
    return location, live_basis


def _rotate_ue_vector(
    vector: tuple[float, float, float],
    rotation_degrees: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Apply an Unreal Rotator (roll, pitch, yaw) to a vector.

    This matches FRotationMatrix's row-vector convention, including Unreal's
    pitch sign.  Keeping it explicit avoids depending on a backend math type
    when fitting the carried object's fixed contacts.
    """
    roll, pitch, yaw = (math.radians(value) for value in rotation_degrees)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    x, y, z = vector
    return (
        cp * cy * x + (sr * sp * cy - cr * sy) * y
        - (cr * sp * cy + sr * sy) * z,
        cp * sy * x + (sr * sp * sy + cr * cy) * y
        + (cy * sr - cr * sp * sy) * z,
        sp * x - sr * cp * y + cr * cp * z,
    )


def _inverse_rotate_ue_vector(
    vector: tuple[float, float, float],
    rotation_degrees: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Apply the transpose of an Unreal Rotator matrix."""
    basis = tuple(
        _rotate_ue_vector(axis, rotation_degrees)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    return tuple(sum(vector[i] * basis[j][i] for i in range(3)) for j in range(3))


def _box_vertical_extent(half_size, rotation):
    return math.fsum(
        size * abs(_rotate_ue_vector(axis, rotation)[2])
        for size, axis in zip(half_size, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    )


def _sample_indices(position, count):
    position = max(0.0, min(position, count - 1))
    first = int(position)
    return first, min(first + 1, count - 1), position - first


def _sample_carry_overlay(trajectory, position, span, overlap):
    """Blend the prop over the same source-time interval as the native pose."""
    def sample(frame):
        a, b, alpha = _sample_indices(frame, len(trajectory))
        return tuple(start + alpha * (end - start)
                     for start, end in zip(trajectory[a], trajectory[b]))

    tail = sample(position)
    overlap_time = position - (span - overlap)
    if overlap <= 0.0 or overlap_time <= 0.0:
        return tail
    progress = min(overlap_time / overlap, 1.0)
    alpha = progress * progress * (3.0 - 2.0 * progress)
    return tuple(start + alpha * (end - start)
                 for start, end in zip(tail, sample(overlap_time)))


def _slide_box_grasp(begin, end, half_size, alpha):
    """Move along the box surface as the reach changes during set-down."""
    start_face = max(range(3), key=lambda i: abs(begin[i]) / half_size[i])
    end_face = max(range(3), key=lambda i: abs(end[i]) / half_size[i])
    if alpha <= 0.0 or (start_face == end_face and begin[start_face] * end[end_face] < 0.0):
        return begin
    if alpha >= 1.0:
        return end
    point = tuple(a + alpha * (b - a) for a, b in zip(begin, end))
    ratio = max(abs(value) / size for size, value in zip(half_size, point))
    return tuple(value / max(ratio, 1e-8) for value in point) if ratio < 1.0 else point


def _object_axes_in_grip(
    rotation_degrees: tuple[float, float, float],
    grip_basis: tuple[tuple[float, float, float], ...],
) -> tuple[tuple[float, float, float], ...]:
    """Store an object's three axes in a calibrated two-hand frame."""
    world_axes = tuple(
        _rotate_ue_vector(axis, rotation_degrees)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    return tuple(
        tuple(sum(axis[i] * basis[i] for i in range(3)) for basis in grip_basis)
        for axis in world_axes
    )


def _object_rotation_from_grip(
    axes_in_grip: tuple[tuple[float, float, float], ...],
    grip_basis: tuple[tuple[float, float, float], ...],
) -> tuple[float, float, float]:
    """Reconstruct an Unreal Roll/Pitch/Yaw from a live two-hand frame."""
    world_axes = tuple(
        tuple(
            sum(axis[j] * grip_basis[j][i] for j in range(3))
            for i in range(3)
        )
        for axis in axes_in_grip
    )
    # ``world_axes`` are the columns of the matrix used by
    # ``_rotate_ue_vector``.  Extract Unreal's roll/pitch/yaw convention.
    pitch = math.asin(max(-1.0, min(1.0, world_axes[0][2])))
    roll = math.atan2(-world_axes[1][2], world_axes[2][2])
    yaw = math.atan2(world_axes[0][1], world_axes[0][0])
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


def _map_object_rotation_between_grips(
    source_rotation_degrees: tuple[float, float, float],
    source_left: tuple[float, float, float],
    source_right: tuple[float, float, float],
    live_left: tuple[float, float, float],
    live_right: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Retarget an authored object orientation through the two-hand frame.

    Mapping only the object position leaves its faces in the source world
    orientation when the target skeleton's wrist pair has a different grip
    frame.  That can turn an authored adjacent-face grasp into an impossible
    opposite-face grasp.  Express the source object axes in the authored grip
    basis, then reconstruct them in the evaluated target grip basis.
    """
    _, source_basis, _ = _grip_basis(source_left, source_right)
    _, live_basis, _ = _grip_basis(live_left, live_right)
    return _object_rotation_from_grip(
        _object_axes_in_grip(source_rotation_degrees, source_basis),
        live_basis,
    )


def _object_location_from_fixed_contacts(
    left_contact_local: tuple[float, float, float],
    right_contact_local: tuple[float, float, float],
    left_wrist_world: tuple[float, float, float],
    right_wrist_world: tuple[float, float, float],
    rotation_degrees: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Fit object translation to a frozen two-hand local contact pair.

    Navigation IK follows contacts stored in object-local space.  Once those
    contacts are acquired, fitting their midpoint to the live wrist midpoint
    keeps object motion and IK on the same rigid constraint.  Any residual span
    mismatch is shared symmetrically by the two arms.
    """
    contact_midpoint_local = tuple(
        0.5 * (left_contact_local[i] + right_contact_local[i])
        for i in range(3)
    )
    wrist_midpoint_world = tuple(
        0.5 * (left_wrist_world[i] + right_wrist_world[i])
        for i in range(3)
    )
    contact_midpoint_offset = _rotate_ue_vector(
        contact_midpoint_local, rotation_degrees,
    )
    return tuple(
        wrist_midpoint_world[i] - contact_midpoint_offset[i]
        for i in range(3)
    )


def _align_object_rotation_to_contact_pair(
    rotation_degrees: tuple[float, float, float],
    left_contact_local: tuple[float, float, float],
    right_contact_local: tuple[float, float, float],
    left_wrist_world: tuple[float, float, float],
    right_wrist_world: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate a rigid prop so its local anchor pair follows the live wrists.

    The base rotation retains the authored object orientation. Mapping it from
    the currently predicted anchor frame into the evaluated wrist frame adds
    only the residual rigid rotation required by the two-point constraint. The
    object moves; the accepted upper-body animation remains untouched.
    """
    predicted_left = _rotate_ue_vector(left_contact_local, rotation_degrees)
    predicted_right = _rotate_ue_vector(right_contact_local, rotation_degrees)
    return _map_object_rotation_between_grips(
        rotation_degrees,
        predicted_left, predicted_right,
        left_wrist_world, right_wrist_world,
    )


def _place_finger_grip_needs_refresh(
    enabled: bool, frame: int, support_frame: int, last_frame: int | None,
) -> bool:
    """Refresh component-space digit targets as the placed prop moves."""
    return bool(enabled and frame <= support_frame and frame != last_frame)


def _box_hand_contact_surfaces(
    left_world: dict[str, float],
    right_world: dict[str, float],
    object_world: dict[str, float],
    object_rotation_degrees: tuple[float, float, float],
    local_bounds_size_cm: tuple[float, float, float],
    preferred_normal_local: dict[str, tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Fit each live wrist to the closest point on a box surface.

    HiPHI contains side, top, edge and corner grasps.  A wrist outside two or
    three bounds at once is an edge/corner contact: selecting only the nearest
    axis-aligned face discards part of the authored palm orientation (0107, for
    example, places both hands over the upper corners).  In that case use the
    AABB closest point and its outward vector as a diagonal surface normal.
    A wrist inside the box still falls back to the nearest single face.
    """
    half = tuple(0.5 * float(value) for value in local_bounds_size_cm)
    if len(half) != 3 or any(value <= 0.0 for value in half):
        raise ValueError("local box bounds must contain three positive values")
    local = {}
    for side, wrist in (("left", left_world), ("right", right_world)):
        local[side] = _inverse_rotate_ue_vector(
            tuple(wrist[axis] - object_world[axis] for axis in "XYZ"),
            object_rotation_degrees,
        )
    result: dict[str, Any] = {
        "half_extents_cm": half, "local_wrist": local,
    }
    for side in ("left", "right"):
        point_local = [
            max(-half[index], min(half[index], local[side][index]))
            for index in range(3)
        ]
        outside_vector = [
            local[side][index] - point_local[index] for index in range(3)
        ]
        outside_length = math.sqrt(sum(value * value for value in outside_vector))
        preferred = None if preferred_normal_local is None else preferred_normal_local.get(side)
        preferred_length = 0.0 if preferred is None else math.sqrt(
            sum(float(value) * float(value) for value in preferred)
        )
        if preferred_length > 1e-6:
            # Use the captured palm plane when available.  At an edge/corner,
            # the wrist's closest-point vector can point toward a different
            # face than the palm (notably the left hand in HiPHI 0107).
            normal_local = [float(value) / preferred_length for value in preferred]
            axis_index = max(range(3), key=lambda index: abs(normal_local[index]))
            sign = -1.0 if normal_local[axis_index] < 0.0 else 1.0
        elif outside_length > 1e-6:
            normal_local = [value / outside_length for value in outside_vector]
            axis_index = max(range(3), key=lambda index: abs(normal_local[index]))
            sign = -1.0 if normal_local[axis_index] < 0.0 else 1.0
        else:
            # The wrist centre can lie inside a large proxy even while the
            # skinned palm reaches its surface.  Pick the closest exit face.
            axis_index, sign = min(
                ((axis, candidate_sign)
                 for axis in range(3) for candidate_sign in (-1.0, 1.0)),
                key=lambda item: abs(
                    item[1] * half[item[0]] - local[side][item[0]]),
            )
            point_local[axis_index] = sign * half[axis_index]
            normal_local = [0.0, 0.0, 0.0]
            normal_local[axis_index] = sign
        active_axes = "".join(
            "XYZ"[index] for index, value in enumerate(normal_local)
            if abs(value) > 0.15
        )
        point_offset = _rotate_ue_vector(tuple(point_local), object_rotation_degrees)
        normal_world = _rotate_ue_vector(tuple(normal_local), object_rotation_degrees)
        result[side] = {
            "axis": active_axes or "XYZ"[axis_index],
            "axis_index": axis_index,
            "sign": sign,
            "point_local": tuple(point_local),
            "normal_local": tuple(normal_local),
            "point_world": {
                axis: object_world[axis] + point_offset[index]
                for index, axis in enumerate("XYZ")
            },
            "normal_world": {
                axis: normal_world[index] for index, axis in enumerate("XYZ")
            },
        }
    axes = {result[side]["axis_index"] for side in ("left", "right")}
    result["axis"] = "XYZ"[next(iter(axes))] if len(axes) == 1 else "mixed"
    result["axis_index"] = next(iter(axes)) if len(axes) == 1 else None
    return result


def _opposing_source_box_normals(plan, frames, rotations):
    """Find persistent opposing side faces in the live proxy's frame."""
    tracks = (getattr(plan, "left_palm_surface_normals_local", ()),
              getattr(plan, "right_palm_surface_normals_local", ()))
    if any(len(track) < frames.stop for track in tracks):
        return None
    aligned = [
        [_inverse_rotate_ue_vector(_rotate_ue_vector(track[frame], plan.object_rotations_degrees[frame]),
                                   rotations[frame]) for frame in frames]
        for track in tracks
    ]
    left_median = tuple(median(values) for values in zip(*aligned[0]))
    axis = max(range(3), key=lambda i: abs(left_median[i]))
    if axis == 2:
        return None
    sign = math.copysign(1.0, left_median[axis])
    votes = sum(
        sign * left[axis] >= 0.80 and sign * right[axis] <= -0.80
        for left, right in zip(*aligned, strict=True)
    )
    if votes < 0.80 * len(frames):
        return None
    normal = tuple(sign if i == axis else 0.0 for i in range(3))
    return {"left": normal, "right": tuple(-value for value in normal)}


def _captured_carry_box_surfaces(plan, interaction, carry_frame, carry_end, rotations, size):
    """Project one bilateral capture grasp onto the live box."""
    if not plan.source_palm_points_local_cm:
        return None
    frames = range(carry_frame, max(carry_frame + 1, carry_end))
    local = []
    for track in plan.source_palm_points_local_cm:
        samples = []
        for frame in frames:
            centered = tuple(p - c for p, c in zip(track[frame], interaction.original_object_local_center_cm))
            world = _rotate_ue_vector(centered, plan.object_rotations_degrees[frame])
            samples.append(_inverse_rotate_ue_vector(world, rotations[frame]))
        local.append(tuple(median(values) for values in zip(*samples)))
    normals = _opposing_source_box_normals(plan, frames, rotations)
    if normals is not None:
        # The source palm surface defines the face, including at a corner.
        # Keep tangent coordinates while projecting onto the resized face.
        local = [tuple(n * extent / 2.0 if n else value
                       for n, extent, value in zip(normals[side], size, point))
                 for side, point in zip(("left", "right"), local, strict=True)]
    surface = _box_hand_contact_surfaces(
        *(dict(zip("XYZ", point)) for point in local),
        dict.fromkeys("XYZ", 0.0), (0.0, 0.0, 0.0), size,
        preferred_normal_local=normals,
    )
    left = surface["left"]
    right = surface["right"]
    if normals is not None:
        left["source_face_locked"] = right["source_face_locked"] = True
        return surface
    for axis in (0, 1):
        half = surface["half_extents_cm"][axis]
        if abs(left["point_local"][axis] - right["point_local"][axis]) >= 2.0 * half - 1e-6:
            # At a shared top edge, retain the opposing horizontal sides so
            # reach adjustment cannot bring both palms onto the same corner.
            left["axis_index"] = right["axis_index"] = axis
            break
    return surface


def source_carry_box_surfaces(interaction, size):
    """Resolve the capture's grasp in the same proxy axes used for live carry."""
    plan = interaction.original_motion()
    loop = interaction.split_motion().loop
    start = min(loop.start - plan.start, plan.frame_count - 1)
    end = min(loop.end - plan.start, plan.frame_count)
    yaw_offset = _box_proxy_yaw_offset(
        plan, start, size, interaction.original_object_local_center_cm,
    )
    rotations = [(roll, pitch, yaw + yaw_offset)
                 for roll, pitch, yaw in plan.object_rotations_degrees]
    return _captured_carry_box_surfaces(plan, interaction, start, end, rotations, size)


def _carry_box_height_from_palms(grip, rotation, default_height):
    """Fit the held box height to the authored palm heights with fixed anchors."""
    heights = [
        hand["authored_palm_height_cm"] - _rotate_ue_vector(hand["active_palm_anchor"], rotation)[2]
        for hand in grip.values() if hand["authored_palm_height_cm"] is not None
    ]
    return math.fsum(heights) / len(heights) if heights else default_height


def _same_box_contact_faces(
    reference: dict[str, Any], candidate: dict[str, Any],
) -> bool:
    """Return whether both hands remain on their acquired finite box faces."""
    return all(
        int(reference[side]["axis_index"]) == int(candidate[side]["axis_index"])
        and float(reference[side]["sign"]) == float(candidate[side]["sign"])
        for side in ("left", "right")
    )


def _project_object_to_reachable_hand_surfaces(
    object_world: tuple[float, float, float],
    object_rotation_degrees: tuple[float, float, float],
    left_wrist_world: tuple[float, float, float],
    right_wrist_world: tuple[float, float, float],
    surfaces: dict[str, Any],
    clearance_cm: float,
    minimum_gap_cm: float = -0.25,
    max_translation_cm: float = 8.0,
) -> tuple[float, float, float]:
    """Translate a carried box into a reachable, nonpenetrating gap band.

    Arm IK must preserve segment lengths.  An asymmetric grip can therefore
    leave one wrist short of its selected face even though the other arm has
    ample reach.  Project the object onto the two half-space constraints
    ``minimum_gap <= wrist_gap <= clearance`` instead of stretching that arm.
    The lower bound also prevents a reach-limited solve from leaving a wrist
    inside an adjacent box face.  The minimum-norm translation is used and
    capped to keep this a contact correction.
    """
    constraints: list[tuple[tuple[float, float, float], float]] = []
    for side, wrist in (("left", left_wrist_world), ("right", right_wrist_world)):
        item = surfaces[side]
        point_offset = _rotate_ue_vector(
            tuple(item["point_local"]), object_rotation_degrees,
        )
        normal = _rotate_ue_vector(
            tuple(item["normal_local"]), object_rotation_degrees,
        )
        surface_point = tuple(
            object_world[index] + point_offset[index] for index in range(3)
        )
        gap = sum(
            (wrist[index] - surface_point[index]) * normal[index]
            for index in range(3)
        )
        target_gap = float(item.get("wrist_clearance_cm", clearance_cm))
        excess = gap - target_gap
        if excess > 1e-4:
            constraints.append((normal, excess))
        penetration = minimum_gap_cm - gap
        if penetration > 1e-4:
            constraints.append((tuple(-value for value in normal), penetration))
    if not constraints:
        return object_world

    candidates: list[tuple[float, float, float]] = []
    for normal, excess in constraints:
        candidates.append(tuple(excess * value for value in normal))
    if len(constraints) == 2:
        (normal0, excess0), (normal1, excess1) = constraints
        cosine = sum(normal0[index] * normal1[index] for index in range(3))
        denominator = 1.0 - cosine * cosine
        if denominator > 1e-4:
            weight0 = (excess0 - cosine * excess1) / denominator
            weight1 = (excess1 - cosine * excess0) / denominator
            if weight0 >= 0.0 and weight1 >= 0.0:
                candidates.append(tuple(
                    weight0 * normal0[index] + weight1 * normal1[index]
                    for index in range(3)
                ))

    feasible = [candidate for candidate in candidates if all(
        sum(normal[index] * candidate[index] for index in range(3))
        >= excess - 1e-4
        for normal, excess in constraints
    )]
    if not feasible:
        return object_world
    correction = min(feasible, key=lambda value: sum(item * item for item in value))
    length = math.sqrt(sum(value * value for value in correction))
    if length > max_translation_cm:
        scale = max_translation_cm / length
        correction = tuple(value * scale for value in correction)
    return tuple(object_world[index] + correction[index] for index in range(3))


def _source_proxy_center(
    plan: Any, frame: int,
    local_center_cm: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Return a centred UE proxy position for a pivot-authored object track."""
    frame = max(0, min(int(frame), plan.frame_count - 1))
    origin = plan.object_locations_cm[frame]
    offset = _rotate_ue_vector(
        tuple(float(value) for value in local_center_cm),
        plan.object_rotations_degrees[frame],
    )
    return tuple(origin[index] + offset[index] for index in range(3))


def _box_proxy_yaw_offset(
    plan: Any, frame: int,
    local_bounds_size_cm: tuple[float, float, float] | None,
    local_center_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> float:
    """Align a rectangular proxy's closest horizontal side to the grip span."""
    if local_bounds_size_cm is None:
        return 0.0
    frame = max(0, min(int(frame), plan.frame_count - 1))
    object_location = _source_proxy_center(plan, frame, local_center_cm)
    rotation = plan.object_rotations_degrees[frame]
    wrists_local = [
        _inverse_rotate_ue_vector(
            tuple(wrist[index] - object_location[index] for index in range(3)),
            rotation,
        )
        for wrist in (
            plan.left_hand_locations_cm[frame], plan.right_hand_locations_cm[frame],
        )
    ]
    delta = tuple(wrists_local[1][index] - wrists_local[0][index] for index in range(3))
    grip_axis = max((0, 1), key=lambda index: abs(delta[index]))
    grip_span = math.sqrt(sum(value * value for value in delta))
    desired_axis = min(
        (0, 1),
        key=lambda index: abs(float(local_bounds_size_cm[index]) - grip_span),
    )
    return 90.0 if desired_axis != grip_axis else 0.0


def _source_contacts_on_live_object(
    source_object: tuple[float, float, float],
    source_rotation: tuple[float, float, float],
    source_left: tuple[float, float, float],
    source_right: tuple[float, float, float],
    live_object: dict[str, float],
    live_rotation: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Transfer source wrist contacts through the object's rigid transform."""
    live_angles = tuple(live_rotation[name] for name in ("Roll", "Pitch", "Yaw"))
    contacts = []
    for source_wrist in (source_left, source_right):
        source_offset = tuple(source_wrist[i] - source_object[i] for i in range(3))
        object_local = _inverse_rotate_ue_vector(source_offset, source_rotation)
        live_offset = _rotate_ue_vector(object_local, live_angles)
        contacts.append({
            axis: live_object[axis] + live_offset[i]
            for i, axis in enumerate("XYZ")
        })
    return contacts[0], contacts[1]


def _measured_contact_to_live_object_local(
    point_source_local: tuple[float, float, float],
    normal_source_local: tuple[float, float, float],
    source_rotation: tuple[float, float, float],
    live_rotation: tuple[float, float, float],
    source_center_local: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *, transform_smplx_local_basis: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Transfer one measured surface anchor into the live prop's local frame.

    The source anchor is expressed relative to the tracked object pivot. The
    runtime prop can be centered and yaw-compensated, so map through world space
    once at grasp acquisition. The returned local anchor and normal then remain
    fixed for the whole carry.
    """
    centered = tuple(
        float(point_source_local[i]) - float(source_center_local[i])
        for i in range(3)
    )
    source_normal = tuple(float(value) for value in normal_source_local)
    if transform_smplx_local_basis:
        # Match the same handedness-changing basis used for optimized SMPL-X
        # world positions.  Applying only a yaw cannot do this reflection and
        # turns an authored left/right grasp into front/back contact targets.
        centered = (-centered[1], -centered[0], centered[2])
        source_normal = (-source_normal[1], -source_normal[0], source_normal[2])
    point_live_local = _inverse_rotate_ue_vector(
        _rotate_ue_vector(centered, source_rotation), live_rotation,
    )
    normal_live_local = _inverse_rotate_ue_vector(
        _rotate_ue_vector(source_normal, source_rotation), live_rotation,
    )
    length = math.sqrt(sum(value * value for value in normal_live_local))
    if length <= 1e-8:
        raise ValueError("measured contact surface normal must be nonzero")
    return point_live_local, tuple(value / length for value in normal_live_local)


def _framewise_wrist_contact_anchors(
    plan: Any,
    interaction: Any,
    frame: int,
    live_rotation: tuple[float, float, float],
    object_yaw_offset_degrees: float = 0.0,
) -> dict[str, dict[str, tuple[float, float, float]]] | None:
    """Map the accepted per-frame SMPL-X wrist anchors into a live prop.

    These anchors describe the fitted wrist relative to the tracked object on
    every frame. They remain authoritative when arm IK is disabled: in that
    mode the authored wrists drive the prop instead of the prop driving the
    wrists. Keeping this conversion independent of IK prevents lift, carry,
    and place from silently freezing the first contact frame.
    """
    if getattr(plan, "contact_target_source", "") != (
        "original_smplx_wrist_ik_framewise_object_relative"
    ):
        return None
    left_points = getattr(plan, "left_contact_points_local_cm", ())
    right_points = getattr(plan, "right_contact_points_local_cm", ())
    left_normals = getattr(plan, "left_contact_normals_local", ())
    right_normals = getattr(plan, "right_contact_normals_local", ())
    if not all(frame < len(values) for values in (
        left_points, right_points, left_normals, right_normals,
    )):
        return None
    source_rotation_value = plan.object_rotations_degrees[frame]
    source_rotation = (
        float(source_rotation_value[0]),
        float(source_rotation_value[1]),
        float(source_rotation_value[2]) + float(object_yaw_offset_degrees),
    )
    center_local = tuple(
        float(value) for value in interaction.original_object_local_center_cm
    )
    anchors = {}
    for side, point, normal in (
        ("left", left_points[frame], left_normals[frame]),
        ("right", right_points[frame], right_normals[frame]),
    ):
        if interaction.transform_offline_contact_local_basis:
            # These accepted wrist anchors are already object-local. Convert
            # their handedness once, then compensate the proxy mesh's fixed yaw
            # in local space. Mapping them through source and live world
            # rotations a second time rotates the left/right pair by 90 degrees
            # relative to the evaluated UE wrists.
            centered = tuple(
                float(point[i]) - center_local[i] for i in range(3)
            )
            basis_point = (-centered[1], -centered[0], centered[2])
            basis_normal = (
                -float(normal[1]), -float(normal[0]), float(normal[2]),
            )
            proxy_yaw_inverse = (
                0.0, 0.0, -float(object_yaw_offset_degrees),
            )
            point_local = _rotate_ue_vector(
                basis_point, proxy_yaw_inverse,
            )
            normal_local = _rotate_ue_vector(
                basis_normal, proxy_yaw_inverse,
            )
            length = math.sqrt(sum(value * value for value in normal_local))
            if length <= 1e-8:
                raise ValueError("measured contact surface normal must be nonzero")
            normal_local = tuple(value / length for value in normal_local)
        else:
            point_local, normal_local = _measured_contact_to_live_object_local(
                tuple(point), tuple(normal), source_rotation, live_rotation,
                center_local,
            )
        anchors[side] = {
            "point_local": point_local,
            "normal_local": normal_local,
            "palm_contact_local": point_local,
        }
    return anchors


def _interaction_status_from_spear(value: dict[str, Any]) -> InteractionStatus:
    raw_state = _field(value, "state", "Idle")
    state_names = [
        "Idle", "Approaching", "Active", "Stopping", "Stopped", "Failed", "Settling"
    ]
    if isinstance(raw_state, int) and 0 <= raw_state < len(state_names):
        state = state_names[raw_state]
    else:
        state = str(raw_state).split("::")[-1]
    raw_mode = _field(value, "mode", "Animation")
    mode_names = ["animation", "physical"]
    if isinstance(raw_mode, int) and 0 <= raw_mode < len(mode_names):
        mode = mode_names[raw_mode]
    else:
        mode = str(raw_mode).split("::")[-1].lower()
    use_destination = bool(_field(value, "b_use_destination", False))
    button_contact = _field(value, "button_hand_contact_world", None)
    return InteractionStatus(
        state=state,
        kind=str(_field(value, "kind", "")),
        phase=str(_field(value, "phase", "")),
        mode=mode,
        target_name=str(_field(value, "target_name", "")),
        error=str(_field(value, "error", "")),
        left_hand_error_cm=float(_field(value, "left_hand_error_cm", 0.0)),
        right_hand_error_cm=float(_field(value, "right_hand_error_cm", 0.0)),
        left_elbow_interior_angle_degrees=float(
            _field(value, "left_elbow_interior_angle_degrees", 0.0)
        ),
        right_elbow_interior_angle_degrees=float(
            _field(value, "right_elbow_interior_angle_degrees", 0.0)
        ),
        left_shoulder_ik_swing_degrees=float(
            _field(value, "left_shoulder_ik_swing_degrees", 0.0)
        ),
        right_shoulder_ik_swing_degrees=float(
            _field(value, "right_shoulder_ik_swing_degrees", 0.0)
        ),
        left_elbow_ik_swing_degrees=float(
            _field(value, "left_elbow_ik_swing_degrees", 0.0)
        ),
        right_elbow_ik_swing_degrees=float(
            _field(value, "right_elbow_ik_swing_degrees", 0.0)
        ),        left_elbow_ik_twist_degrees=float(
            _field(value, "left_elbow_ik_twist_degrees", 0.0)
        ),
        right_elbow_ik_twist_degrees=float(
            _field(value, "right_elbow_ik_twist_degrees", 0.0)
        ),
        left_wrist_ik_swing_degrees=float(
            _field(value, "left_wrist_ik_swing_degrees", 0.0)
        ),
        right_wrist_ik_swing_degrees=float(
            _field(value, "right_wrist_ik_swing_degrees", 0.0)
        ),
        left_wrist_ik_twist_degrees=float(
            _field(value, "left_wrist_ik_twist_degrees", 0.0)
        ),
        right_wrist_ik_twist_degrees=float(
            _field(value, "right_wrist_ik_twist_degrees", 0.0)
        ),
        left_arm_joint_limit_active=bool(
            _field(value, "b_left_arm_joint_limit_active", False)
        ),
        right_arm_joint_limit_active=bool(
            _field(value, "b_right_arm_joint_limit_active", False)
        ),
        door_handle_press_alpha=float(
            _field(value, "door_handle_press_alpha", 0.0)
        ),
        door_open_angle_degrees=float(
            _field(value, "door_open_angle_degrees", 0.0)
        ),
        kick_foot_error_cm=float(_field(value, "kick_foot_error_cm", 0.0)),
        kick_foot_target_world=_vector(
            _field(value, "kick_foot_target_world", {})
        ),
        kick_target_displacement_cm=float(
            _field(value, "kick_target_displacement_cm", 0.0)
        ),
        kick_actor_drift_cm=float(_field(value, "kick_actor_drift_cm", 0.0)),
        kick_impulse_applied=bool(_field(value, "b_kick_impulse_applied", False)),
        action_hand_target_world=_vector(
            _field(value, "action_hand_target_world", {})
        ),
        action_contact_point_world=_vector(
            _field(value, "action_contact_point_world", {})
        ),
        action_target_displacement_cm=float(
            _field(value, "action_target_displacement_cm", 0.0)
        ),
        button_hand_contact_world=_vector(button_contact) if button_contact is not None else None,
        button_press_alpha=float(_field(value, "button_press_alpha", 0.0)),
        action_triggered=bool(_field(value, "b_action_triggered", False)),
        left_hand_surface_clearance_cm=float(
            _field(value, "left_hand_surface_clearance_cm", 0.0)
        ),
        right_hand_surface_clearance_cm=float(
            _field(value, "right_hand_surface_clearance_cm", 0.0)
        ),
        left_hand_forward_extent_cm=float(
            _field(value, "left_hand_forward_extent_cm", 0.0)
        ),
        right_hand_forward_extent_cm=float(
            _field(value, "right_hand_forward_extent_cm", 0.0)
        ),
        using_skinned_hand_surface=bool(
            _field(value, "b_using_skinned_hand_surface", False)
        ),
        left_hand_surface_vertex_count=int(
            _field(value, "left_hand_surface_vertex_count", 0)
        ),
        right_hand_surface_vertex_count=int(
            _field(value, "right_hand_surface_vertex_count", 0)
        ),
        left_palm_angle_error_degrees=float(
            _field(value, "left_palm_angle_error_degrees", 180.0)
        ),
        right_palm_angle_error_degrees=float(
            _field(value, "right_palm_angle_error_degrees", 180.0)
        ),
        left_finger_up_angle_error_degrees=float(
            _field(value, "left_finger_up_angle_error_degrees", 180.0)
        ),
        right_finger_up_angle_error_degrees=float(
            _field(value, "right_finger_up_angle_error_degrees", 180.0)
        ),
        requested_contact_height_cm=float(
            _field(value, "requested_contact_height_cm", -1.0)
        ),
        left_contact_height_cm=float(
            _field(value, "left_contact_height_cm", 0.0)
        ),
        right_contact_height_cm=float(
            _field(value, "right_contact_height_cm", 0.0)
        ),
        left_grip_curl_alpha=float(
            _field(value, "left_grip_curl_alpha", 0.0)
        ),
        right_grip_curl_alpha=float(
            _field(value, "right_grip_curl_alpha", 0.0)
        ),
        carry_posture_alpha=float(
            _field(value, "carry_posture_alpha", 0.0)
        ),
        carry_wrist_height_cm=float(
            _field(value, "carry_wrist_height_cm", 0.0)
        ),
        carry_target_bottom_z_cm=float(
            _field(value, "carry_target_bottom_z_cm", 0.0)
        ),
        left_palm_contact_world=_vector(
            _field(value, "left_palm_contact_world", {})
        ),
        right_palm_contact_world=_vector(
            _field(value, "right_palm_contact_world", {})
        ),
        carry_contact_depth_offset_cm=float(
            _field(value, "carry_contact_depth_offset_cm", 0.0)
        ),
        carry_posture_height_resolved=bool(
            _field(value, "b_carry_posture_height_resolved", False)
        ),
        carry_object_clearance_blocked_this_frame=bool(
            _field(value, "b_carry_object_clearance_blocked_this_frame", False)
        ),
        carry_object_clearance_block_count=int(
            _field(value, "carry_object_clearance_block_count", 0)
        ),
        carry_object_clearance_blocking_actor=str(
            _field(value, "carry_object_clearance_blocking_actor", "")
        ),
        carry_object_clearance_rejected_location_cm=_vector(
            _field(value, "carry_object_clearance_rejected_location_cm", {})
        ),
        carry_object_clearance_last_safe_location_cm=_vector(
            _field(value, "carry_object_clearance_last_safe_location_cm", {})
        ),
        target_attached=bool(_field(value, "b_target_attached", False)),
        target_simulating_physics=bool(
            _field(value, "b_target_simulating_physics", False)
        ),
        physical_grip_active=bool(
            _field(value, "b_physical_grip_active", False)
        ),
        physical_grip_broken=bool(
            _field(value, "b_physical_grip_broken", False)
        ),
        physical_grip_force_newtons=float(
            _field(value, "physical_grip_force_newtons", 0.0)
        ),
        physical_grip_guide_error_cm=float(
            _field(value, "physical_grip_guide_error_cm", 0.0)
        ),
        target_speed_cm_per_second=float(
            _field(value, "target_speed_cm_per_second", 0.0)
        ),
        humanoid_speed_cm_per_second=float(
            _field(value, "humanoid_speed_cm_per_second", 0.0)
        ),
        animation_reference_speed_cm_per_second=float(
            _field(value, "animation_reference_speed_cm_per_second", 0.0)
        ),
        root_motion_scale=float(_field(value, "root_motion_scale", 0.0)),
        animation_play_rate=float(_field(value, "animation_play_rate", 1.0)),
        animation_time_seconds=float(
            _field(value, "animation_time_seconds", 0.0)
        ),
        animation_phase=float(_field(value, "animation_phase", 0.0)),
        authored_phase_speed_cm_per_second=float(
            _field(value, "authored_phase_speed_cm_per_second", 0.0)
        ),
        requested_profile_speed_cm_per_second=float(
            _field(value, "requested_profile_speed_cm_per_second", 0.0)
        ),
        requested_travel_cm=float(_field(value, "requested_travel_cm", 0.0)),
        actual_travel_cm=float(_field(value, "actual_travel_cm", 0.0)),
        movement_blocked=bool(_field(value, "b_movement_blocked", False)),
        animation_finished=bool(_field(value, "b_animation_finished", False)),
        use_destination=use_destination,
        destination=(
            _vector(_field(value, "destination", {})) if use_destination else None
        ),
        destination_remaining_distance_cm=float(
            _field(value, "destination_remaining_distance_cm", 0.0)
        ),
        destination_reached=bool(
            _field(value, "b_destination_reached", False)
        ),
    )


@dataclass
class _PendingLinearInteraction:
    interaction: Interaction
    target: InteractionTarget
    approach_location: dict[str, float]
    push_direction: tuple[float, float, float]
    route_points: tuple[dict[str, float], ...]
    navmesh_samples: tuple[dict[str, float], ...]


def _approaching_status(
    pending: _PendingLinearInteraction, navigation: Any
) -> InteractionStatus:
    destination = getattr(pending.interaction, "destination", None)
    return InteractionStatus(
        state="Approaching",
        kind=pending.interaction.kind,
        mode=pending.interaction.normalized_mode.value,
        target_name=pending.target.name,
        navigation_state=navigation.state,
        approach_location=pending.approach_location,
        push_direction=pending.push_direction,
        navigation_remaining_distance_cm=navigation.remaining_distance,
        route_points=pending.route_points,
        navmesh_samples=pending.navmesh_samples,
        use_destination=destination is not None,
        destination=(
            {axis: float(value) for axis, value in zip("XYZ", destination)}
            if destination is not None else None
        ),
    )


class SpearInteractionMixin:

    def _measure_carry_box_clearance(self, humanoid, task, center, rotation, *, faces=None,
                                     placement_direction=(0.0, 0.0, 0.0), find_body_exits=False):
        vector = lambda values: dict(zip("XYZ", values))
        zero = (0.0, 0.0, 0.0)
        left, right = faces if faces is not None else (zero, zero)
        return self._get_navigation_library().MeasureCarryBoxClearance(
            Humanoid=self._get_humanoid_handle(humanoid), BoxCenter=vector(center),
            BoxRotation=dict(zip(("Roll", "Pitch", "Yaw"), rotation)),
            BoxHalfExtent=vector(task["authored_box_support"]["half_size"]),
            LeftHandFace=vector(left), RightHandFace=vector(right),
            PlacementDirection=vector(placement_direction), AllowedHandPenetrationCm=0.70,
            bFindBodyExits=find_body_exits, as_dict=True,
        )

    def _carry_box_away_from_body(self, task, center):
        pelvis = _vector(task["humanoid_mesh"].GetSocketLocation(
            InSocketName=task["interaction"].pelvis_bone))
        dx, dy = (c - pelvis[axis] for c, axis in zip(center, "XY"))
        length = math.hypot(dx, dy)
        return (dx / length, dy / length, 0.0) if length > 1e-6 else (0.0, 0.0, 0.0)

    def _clear_carry_box_from_legs(self, humanoid, task, center, rotation, direction, *, reserved=0.0):
        measurement = self._measure_carry_box_clearance(
            humanoid, task, center, rotation, placement_direction=direction)
        regions = _field(measurement, "PenetrationCm", {})
        overlaps = max(regions.get("left_leg", 0.0), regions.get("right_leg", 0.0)) > 0.02
        advance = max(reserved, _field(measurement, "LowerBodyAdvanceCm", 0.0) if overlaps else 0.0)
        body_depth = regions.get("body", 0.0)
        resolved = tuple(c + advance * d for c, d in zip(center, direction))
        for _ in range(4):
            if body_depth <= 0.02 or not any(direction):
                break
            step = 2.0 * body_depth + 0.25
            advance += step
            resolved = tuple(c + step * d for c, d in zip(resolved, direction))
            regions = _field(self._measure_carry_box_clearance(humanoid, task, resolved, rotation),
                             "PenetrationCm", {})
            body_depth = regions.get("body", 0.0)
        return resolved, advance

    def _clear_carried_box_in_reach(self, humanoid, task, center, rotation, direction,
                                   shoulders, reaches, wrist_offsets, continued_center):
        measurement = self._measure_carry_box_clearance(humanoid, task, center, rotation)
        depths = _field(measurement, "PenetrationCm", {})
        if max(depths.get(region, 0.0) for region in ("body", "left_leg", "right_leg")) <= 0.02:
            return center
        measurement = self._measure_carry_box_clearance(humanoid, task, center, rotation, find_body_exits=True)
        candidates = [tuple(_vector(point).values()) for point in _field(measurement, "BodyExitOffsetsCm", ())]
        if not candidates:
            return self._clear_carry_box_from_legs(humanoid, task, center, rotation, direction)[0]

        def cost(shift):
            candidate = tuple(c + d for c, d in zip(center, shift))
            overreach = max(
                max(0.0, math.dist(shoulder, tuple(c + off for c, off in zip(candidate, offset))) - reach * 0.99)
                for shoulder, reach, offset in zip(shoulders, reaches, wrist_offsets)
            )
            motion = math.hypot(shift[0], shift[1], 0.65 * max(shift[2], 0.0))
            motion += math.dist(candidate, continued_center)
            return overreach, motion + max(-shift[2], 0.0)

        best = min(candidates, key=cost)
        if cost(best)[0] <= 0.01:
            return tuple(c + d for c, d in zip(center, best))

        # Every direct mesh exit exceeds an arm's reach. Test the reachable
        # portion of each exit so a small overlap cannot break a fixed grip.
        workspace = [
            (tuple(s - o for s, o in zip(shoulder, offset)), reach * 0.99)
            for shoulder, offset, reach in zip(shoulders, wrist_offsets, reaches)
        ]

        def reachable(center_candidate):
            for _ in range(20):
                previous = center_candidate
                for origin, reach in workspace:
                    delta = tuple(c - s for c, s in zip(center_candidate, origin))
                    weight = min(1.0, reach / max(math.hypot(*delta), 1e-8))
                    center_candidate = tuple(s + weight * d for s, d in zip(origin, delta))
                if math.dist(center_candidate, previous) < 0.001:
                    break
            return center_candidate

        def measured_cost(candidate):
            result = self._measure_carry_box_clearance(humanoid, task, candidate, rotation)
            depths = _field(result, "PenetrationCm", {})
            overlap = max(depths.get(part, 0.0) for part in ("body", "left_leg", "right_leg"))
            shift = tuple(c - o for c, o in zip(candidate, center))
            overreach, movement = cost(shift)
            violation = max(overreach - 0.01, overlap - 0.02, 0.0)
            return violation > 0.0, violation + 0.04 * movement

        seeds = (continued_center, *(tuple(c + d for c, d in zip(center, shift)) for shift in candidates))
        positions = (reachable(seed) for seed in seeds)
        return min(positions, key=measured_cost)

    def _fit_carry_wrist_to_box(self, humanoid, task, side, local_palm, anchor, normal, rotation,
                               *, max_correction_degrees=0.0, grasp_time=None):
        return self._get_navigation_library().FitCarryHandToBox(
            Humanoid=self._get_humanoid_handle(humanoid),
            WristBone=getattr(task["interaction"], f"{side}_wrist_bone"),
            bLeft=(side == "left"), PalmInWrist=dict(zip("XYZ", local_palm)),
            PalmOnBox=dict(zip("XYZ", anchor)), OutwardNormal=dict(zip("XYZ", normal)),
            BoxHalfExtent=dict(zip("XYZ", task["authored_box_support"]["half_size"])),
            WristRotationLocal=dict(zip(("Roll", "Pitch", "Yaw"), rotation)),
            # Preserve the retargeted grasp as the orientation reference.
            bKeepPalmAnchor=False, MaxWristCorrectionDegrees=max_correction_degrees,
            GraspAnimation=task["interaction"].original_animation_asset if grasp_time is not None else "",
            GraspTimeSeconds=0.0 if grasp_time is None else grasp_time, as_dict=True,
        )

    def _carry_support_height(self, humanoid, task, origin):
        response = self._get_navigation_library().FindCarrySupport(
            Humanoid=self._get_humanoid_handle(humanoid), Target=task["target_actor"],
            SearchOrigin=dict(zip("XYZ", origin)), as_dict=True,
        )
        if isinstance(response, dict) and response.get("ReturnValue"):
            return float(response["SurfaceZ"])
        return None

    def _init_supported_pickup(self, humanoid, task):
        interaction, plan = task["interaction"], task["plan"]
        bounds = task["target"].local_bounds_size_cm
        if (bounds is None or not task.get("navigation_hand_contact_ik")
                or interaction.offline_contact_object_replay != "fragmented"
                or plan.contact_target_source == "original_smplx_wrist_ik_framewise_object_relative"):
            return
        half = tuple(size * 0.5 for size in bounds)
        centers = tuple(_source_proxy_center(plan, frame, interaction.original_object_local_center_cm)
                        for frame in range(plan.frame_count))
        rotations = tuple((r, p, y + task["object_yaw_offset_degrees"])
                          for r, p, y in plan.object_rotations_degrees)
        bottoms = tuple(center[2] - _box_vertical_extent(half, rotation)
                        for center, rotation in zip(centers, rotations))
        initial = tuple(task["anchor"][axis] + coord for axis, coord in zip("XYZ", centers[0]))
        support = self._carry_support_height(humanoid, task, (*initial[:2], initial[2] + 10.0))
        if support is None:
            return
        lift_end = min(task["grip_frame"], len(bottoms) - 1)
        takeoff = next((i for i in range(1, lift_end)
                        if min(bottoms[i:i + 2]) > bottoms[0] + 0.8), lift_end)
        actor = self._get_humanoid_handle(humanoid)
        actor_floor = self._carry_support_height(
            humanoid, task, tuple(_vector(actor.K2_GetActorLocation()).values()))
        task["authored_box_support"] = dict(
            half_size=half, centers=centers, rotations=rotations, bottoms=bottoms,
            source_takeoff=takeoff, pickup_floor=support,
            pickup_actor_floor=actor_floor,
            pickup_initial_xy=initial[:2],
            pickup_reach_seconds=interaction.resolved_transition_seconds(humanoid.config.anim_transition),
        )
        resting = (*initial[:2], support + _box_vertical_extent(half, rotations[0]))
        direction = self._carry_box_away_from_body(task, resting)
        clear, advance = self._clear_carry_box_from_legs(humanoid, task, resting, rotations[0], direction)
        if advance > 0.0:
            floor = self._carry_support_height(humanoid, task, (*clear[:2], initial[2] + 10.0))
            if floor is not None:
                task["authored_box_support"].update(pickup_initial_xy=clear[:2], pickup_floor=floor)

    def _capture_pickup_box_grip(self, humanoid, task):
        mesh, interaction, plan = task["humanoid_mesh"], task["interaction"], task["plan"]
        support = task["authored_box_support"]
        takeoff = support["source_takeoff"]
        carry_frame = min(task["grip_frame"], plan.frame_count - 1)
        actor = self._get_humanoid_handle(humanoid)
        library = self._get_navigation_library()

        def sample_grip(time_seconds):
            result = library.SampleCarryGripPose(
                Humanoid=actor, AnimationAsset=interaction.original_animation_asset,
                TimeSeconds=time_seconds, PelvisBone=interaction.pelvis_bone,
                LeftWrist=interaction.left_wrist_bone, RightWrist=interaction.right_wrist_bone,
                LeftPalmBones=interaction.left_palm_bones, RightPalmBones=interaction.right_palm_bones,
                as_dict=True,
            )
            return _field(result, "ReturnValue", result)

        sampled = sample_grip(task["carry_start_seconds"])
        source_center = support["centers"][takeoff]
        rotation = support["rotations"][takeoff]
        source_palms = [
            (contacts or wrists)[takeoff] for contacts, wrists in (
                (plan.left_contact_locations_cm, plan.left_hand_locations_cm),
                (plan.right_contact_locations_cm, plan.right_hand_locations_cm),
            )
        ]
        if sampled and plan.source_facing_yaws_degrees:
            yaw = plan.source_facing_yaws_degrees[carry_frame]
            center = support["centers"][carry_frame]
            pelvis = plan.pelvis_locations_cm[carry_frame]
            source_center = _inverse_rotate_ue_vector(tuple(c - p for c, p in zip(center, pelvis)), (0., 0., yaw))
            roll, pitch, box_yaw = support["rotations"][carry_frame]
            rotation = roll, pitch, box_yaw - yaw
            source_palms = [tuple(_vector(_field(sampled, f"{side}_palm")).values())
                            for side in ("left", "right")]
        else:
            sampled = None
        size = task["target"].local_bounds_size_cm
        surface = _captured_carry_box_surfaces(
            plan, interaction, carry_frame, min(round(task["carry_end_seconds"] * plan.fps), plan.frame_count),
            support["rotations"], size,
        )
        if surface is None:
            surface = _box_hand_contact_surfaces(
                dict(zip("XYZ", source_palms[0])), dict(zip("XYZ", source_palms[1])),
                dict(zip("XYZ", source_center)), rotation, size,
            )
        axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        box_axes = tuple(_rotate_ue_vector(axis, rotation) for axis in axes)
        takeoff_sample = sample_grip(takeoff / plan.fps) if sampled else None
        takeoff_box_axes = box_axes
        if takeoff_sample and plan.source_facing_yaws_degrees:
            roll, pitch, yaw = support["rotations"][takeoff]
            takeoff_box_axes = tuple(_rotate_ue_vector(
                axis, (roll, pitch, yaw - plan.source_facing_yaws_degrees[takeoff])) for axis in axes)
        grip = {}
        for side in ("left", "right"):
            wrist_bone = getattr(interaction, f"{side}_wrist_bone")
            wrist = _vector(mesh.GetSocketLocation(InSocketName=wrist_bone))
            rotation_value = mesh.GetSocketRotation(InSocketName=wrist_bone)
            wrist_rotation = tuple(float(_field(rotation_value, axis, 0.0))
                                   for axis in ("Roll", "Pitch", "Yaw"))
            palm_bones = getattr(interaction, f"{side}_palm_bones")
            inferred = None
            if any(bone.casefold() != wrist_bone.casefold() for bone in palm_bones):
                samples = [_vector(mesh.GetSocketLocation(InSocketName=bone)) for bone in palm_bones]
                palm = tuple(sum(p[axis] for p in samples) / len(samples) for axis in "XYZ")
            else:
                palm = tuple(_vector(self._get_navigation_library().MeasureCarryPalmCenter(
                    Humanoid=self._get_humanoid_handle(humanoid),
                    WristBone=wrist_bone, bLeft=(side == "left"),
                )).values())
                inferred = _inverse_rotate_ue_vector(
                    tuple(value - wrist[axis] for value, axis in zip(palm, "XYZ")), wrist_rotation)
            local_palm = _inverse_rotate_ue_vector(
                tuple(value - wrist[axis] for value, axis in zip(palm, "XYZ")), wrist_rotation)
            reference = takeoff_sample or sampled
            if reference:
                wrist_rotation = tuple(_vector(_field(reference, f"{side}_rotation")).values())
            relative_rotation = _object_rotation_from_grip(
                _object_axes_in_grip(wrist_rotation, takeoff_box_axes), axes)
            face = surface[side]
            palm_anchor = tuple(point + interaction.contact_surface_clearance_cm * normal
                                for point, normal in zip(face["point_local"], face["normal_local"]))
            normal = tuple(math.copysign(1.0, palm_anchor[i]) if i == face["axis_index"]
                           else 0.0 for i in range(3))
            fit = self._fit_carry_wrist_to_box(
                humanoid, task, side, local_palm, palm_anchor, normal, relative_rotation,
                max_correction_degrees=120.0, grasp_time=task["carry_start_seconds"])
            fit = _field(fit, "ReturnValue", fit)
            fitted_span = _vector(_field(fit, "fitted_palm_span"))
            if fitted_span["X"] < 0.15 or fitted_span["Y"] < 3:
                # Raw clip sampling can differ from the evaluated mesh, for
                # example when playback corrects bone lengths or scale.
                evaluated = self._fit_carry_wrist_to_box(
                    humanoid, task, side, local_palm, palm_anchor, normal, relative_rotation,
                    max_correction_degrees=120.0)
                evaluated = _field(evaluated, "ReturnValue", evaluated)
                evaluated_span = _vector(_field(evaluated, "fitted_palm_span"))
                if evaluated_span["Y"] >= 3 and evaluated_span["X"] > fitted_span["X"]:
                    fit = evaluated
            if fit:
                palm_anchor = tuple(_vector(_field(fit, "palm")).values())
                relative_rotation = tuple(_vector(_field(fit, "rotation")).values())
            wrist_from_palm = _rotate_ue_vector(tuple(-value for value in local_palm), relative_rotation)
            grip[side] = {
                "wrist_on_box": tuple(p + w for p, w in zip(palm_anchor, wrist_from_palm)),
                "wrist_rotation": dict(zip(("Roll", "Pitch", "Yaw"), relative_rotation)),
                "wrist_from_palm": wrist_from_palm,
                "face_axis": face["axis_index"],
                "face_normal": normal,
                "source_face_locked": face.get("source_face_locked", False),
                "skin_fitted": bool(fit),
                "fitted_palm_span": _field(fit, "fitted_palm_span") if fit else None,
                "palm_offset_in_wrist_cm": inferred,
                "authored_palm_in_wrist_cm": local_palm,
                "authored_palm_height_cm": (
                    _vector(_field(sampled, f"{side}_palm"))["Z"] if sampled is not None else None
                ),
                "active_palm_anchor": palm_anchor,
            }
        return grip

    def _refine_supported_palm_grip(self, humanoid, task, support, time_seconds, blend_start, end):
        """Blend a live mesh refinement into the reach before locking the grip."""
        grip = support["pickup_grip"]
        if "pickup_palm_refinement" not in support:
            actor = self._get_humanoid_handle(humanoid)
            box = task["target_actor"]
            mesh = task["humanoid_mesh"]
            library = self._get_navigation_library()
            # Evaluate the actual full-strength grip before assessing the
            # mesh. A partially blended reach has a different wrist and hand
            # shape than the contact that will hold the box. The regular
            # approach pose is evaluated again before displaying this frame.
            targets = {}
            for side, hand in grip.items():
                targets[side] = dict(zip("XYZ", (
                    p + d for p, d in zip(hand["active_palm_anchor"], hand["wrist_from_palm"])
                )))
            library.SetAuthoredBoxHandGrip(
                Humanoid=actor, Target=box, LeftWristLocal=targets["left"], RightWristLocal=targets["right"],
                Alpha=1.0, LeftWristRotationLocal=grip["left"]["wrist_rotation"],
                RightWristRotationLocal=grip["right"]["wrist_rotation"], bAlignWrist=True,
                bAdaptBodyToPickup=True,
            )
            axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
            box_pose = box.K2_GetActorRotation()
            box_rotation = tuple(float(_field(box_pose, axis, 0.0)) for axis in ("Roll", "Pitch", "Yaw"))
            box_axes = tuple(_rotate_ue_vector(axis, box_rotation) for axis in axes)
            refinements = {}
            for side, hand in grip.items():
                before_rotation = tuple(hand["wrist_rotation"][axis] for axis in ("Roll", "Pitch", "Yaw"))
                before_contact = hand["active_palm_anchor"]
                wrist = getattr(task["interaction"], f"{side}_wrist_bone")
                live = mesh.GetSocketRotation(InSocketName=wrist)
                live_angles = tuple(float(_field(live, axis, 0.0)) for axis in ("Roll", "Pitch", "Yaw"))
                evaluated_rotation = _object_rotation_from_grip(
                    _object_axes_in_grip(live_angles, box_axes), axes)
                probe = self._fit_carry_wrist_to_box(
                    humanoid, task, side, hand["authored_palm_in_wrist_cm"], before_contact,
                    hand["face_normal"], evaluated_rotation, max_correction_degrees=40.0,
                )
                probe = _field(probe, "ReturnValue", probe)
                observed = _vector(_field(probe, "observed_palm_span"))
                fitted = _vector(_field(probe, "fitted_palm_span"))
                if ((observed["X"] >= 0.15 and observed["Y"] >= 3) or
                        fitted["Y"] < 3 or fitted["X"] <= observed["X"]):
                    continue
                from scipy.spatial.transform import Rotation, Slerp

                after_rotation = tuple(_vector(_field(probe, "rotation")).values())
                to_xyz = lambda value: (-value[0], -value[1], value[2])
                rotations = Rotation.from_euler("xyz", [to_xyz(before_rotation), to_xyz(after_rotation)],
                                                degrees=True)
                refinements[side] = (
                    before_contact, tuple(_vector(_field(probe, "palm")).values()),
                    Slerp((0.0, 1.0), rotations), _field(probe, "fitted_palm_span"),
                )
            support["pickup_palm_refinement"] = refinements
        alpha = _carry_box_entry_blend(time_seconds - blend_start, end - blend_start)
        for side, (before, after, rotation_blend, fitted) in support["pickup_palm_refinement"].items():
            hand = grip[side]
            hand["active_palm_anchor"] = tuple(a + alpha * (b - a) for a, b in zip(before, after))
            axes = tuple(map(tuple, rotation_blend(alpha).as_matrix().T))
            rotation = _object_rotation_from_grip(axes, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
            hand["wrist_rotation"] = dict(zip(("Roll", "Pitch", "Yaw"), rotation))
            hand["wrist_from_palm"] = _rotate_ue_vector(
                tuple(-value for value in hand["authored_palm_in_wrist_cm"]), rotation)
            hand["fitted_palm_span"] = fitted

    def _avoid_box_during_grasp(self, humanoid, task, grip, center, rotation, *, lock_grip,
                               adapt_body_to_pickup=False):
        """Keep the exposed hand meshes outside the box during pickup and release."""
        mesh, interaction = task["humanoid_mesh"], task["interaction"]
        actor = self._get_humanoid_handle(humanoid)
        library = self._get_navigation_library()
        faces = [hand["face_normal"] for hand in grip.values()]
        bones = {side: getattr(interaction, f"{side}_wrist_bone") for side in grip}
        axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
        box_axes = tuple(_rotate_ue_vector(axis, rotation) for axis in axes)
        wrist_rotations = {}
        moved = set()
        for _ in range(4):
            clearance = self._measure_carry_box_clearance(
                humanoid, task, center, rotation, faces=faces)
            retreat = _field(clearance, "HandRetreatCm", ())
            if not retreat or max(retreat) <= 0.0:
                break
            targets = {}
            for side, normal, distance in zip(grip, faces, retreat):
                bone = bones[side]
                if side not in wrist_rotations:
                    # Keep the wrist frame produced by the authored grasp blend.
                    # The clearance solve owns a position adjustment only.
                    value = mesh.GetSocketRotation(InSocketName=bone)
                    angles = tuple(float(_field(value, key, 0.0)) for key in ("Roll", "Pitch", "Yaw"))
                    relative = _object_rotation_from_grip(_object_axes_in_grip(angles, box_axes), axes)
                    wrist_rotations[side] = dict(zip(("Roll", "Pitch", "Yaw"), relative))
                wrist = tuple(_vector(mesh.GetSocketLocation(InSocketName=bone)).values())
                local = _inverse_rotate_ue_vector(tuple(w - c for w, c in zip(wrist, center)), rotation)
                targets[side] = dict(zip("XYZ", (w + distance * n for w, n in zip(local, normal))))
                if distance > 0.0:
                    moved.add(side)
            if not library.SetAuthoredBoxHandGrip(
                    Humanoid=actor, Target=task["target_actor"], LeftWristLocal=targets["left"],
                    RightWristLocal=targets["right"], Alpha=1.0,
                    LeftWristRotationLocal=wrist_rotations["left"],
                    RightWristRotationLocal=wrist_rotations["right"], bAlignWrist=True,
                    bAdaptBodyToPickup=adapt_body_to_pickup):
                break
        if lock_grip:
            for side in moved:
                hand = grip[side]
                bone = bones[side]
                wrist = tuple(_vector(mesh.GetSocketLocation(InSocketName=bone)).values())
                angles = mesh.GetSocketRotation(InSocketName=bone)
                palm_offset = _rotate_ue_vector(hand["authored_palm_in_wrist_cm"],
                                               tuple(float(_field(angles, k, 0.0)) for k in ("Roll", "Pitch", "Yaw")))
                hand["active_palm_anchor"] = _inverse_rotate_ue_vector(
                    tuple(w + p - c for w, p, c in zip(wrist, palm_offset, center)), rotation)

    def _apply_authored_box_grip(self, humanoid, task, grip, alpha, center, rotation, floor, frame,
                                *, acquire=False, support_airborne=False, clear_approach=False,
                                pickup_motion_limit=None, adapt_stance_reach=False):
        box = task["target_actor"]
        box.K2_SetActorRotation(NewRotation=dict(zip(("Roll", "Pitch", "Yaw"), rotation)),
                                bTeleportPhysics=True)
        configured = None
        adapt_body = pickup_motion_limit is not None or adapt_stance_reach
        if grip is not None:
            mesh, interaction = task["humanoid_mesh"], task["interaction"]
            align = all(hand["skin_fitted"] for hand in grip.values())
            predict_rotation = align
            if support_airborne:
                outward = self._carry_box_away_from_body(task, center)
            for attempt in range(6 if support_airborne else 1):
                wrist_targets = {}
                for side in ("left", "right"):
                    hand = grip[side]
                    wrist_bone = getattr(interaction, f"{side}_wrist_bone")
                    value = mesh.GetSocketRotation(InSocketName=wrist_bone)
                    angles = tuple(float(_field(value, axis, 0.0)) for axis in ("Roll", "Pitch", "Yaw"))
                    palm_world_offset = _rotate_ue_vector(hand["authored_palm_in_wrist_cm"], angles)
                    palm_box_offset = _inverse_rotate_ue_vector(palm_world_offset, rotation)
                    if predict_rotation:
                        palm_box_offset = tuple(-d for d in hand["wrist_from_palm"])
                    wrist_targets[side] = dict(zip("XYZ", (
                        point - offset for point, offset in zip(
                            hand["active_palm_anchor"], palm_box_offset)
                    )))
                if acquire and attempt == 0:
                    actor = self._get_humanoid_handle(humanoid)
                    origin = tuple(_vector(actor.K2_GetActorLocation()).values())
                    axis = tuple(p - o for p, o in zip(center, origin))
                    body = self._get_navigation_library().MeasureCarryKinematics(
                        Humanoid=actor, GripDirection=dict(zip("XYZ", axis)), bWorldGripDirection=True,
                        as_dict=True,
                    )
                    if _field(body, "bValid", False):
                        half = task["authored_box_support"]["half_size"]
                        shoulders = [tuple(_vector(point).values()) for point in _field(body, "Shoulders")]
                        reaches = _field(body, "ArmReachCm")
                        for (side, target), shoulder, reach in zip(wrist_targets.items(), shoulders, reaches):
                            hand = grip[side]
                            wrist = tuple(target.values())
                            local_shoulder = _inverse_rotate_ue_vector(
                                tuple(p - c for p, c in zip(shoulder, center)), rotation)
                            if math.dist(wrist, local_shoulder) <= 0.98 * reach:
                                continue
                            wrist_offset = tuple(w - p for w, p in zip(wrist, hand["active_palm_anchor"]))
                            adjusted = fit_reachable_wrist_on_box_face(
                                wrist, local_shoulder, wrist_offset, hand["face_axis"], half, reach,
                            )
                            if adjusted is not None:
                                wrist_targets[side] = dict(zip("XYZ", adjusted))
                                if support_airborne:
                                    hand["active_palm_anchor"] = tuple(
                                        p + a - w for p, a, w in zip(hand["active_palm_anchor"], adjusted, wrist))
                if support_airborne:
                    center, _ = self._clear_carry_box_from_legs(humanoid, task, center, rotation, outward)
                    if pickup_motion_limit is not None:
                        expected, max_correction = pickup_motion_limit
                        correction = tuple(c - p for c, p in zip(center, expected))
                        scale = min(1.0, max_correction / max(math.hypot(*correction), 1e-8))
                        center = tuple(p + scale * d for p, d in zip(expected, correction))
                    center = (*center[:2], max(center[2], floor + _box_vertical_extent(
                        task["authored_box_support"]["half_size"], rotation)))
                box.K2_SetActorLocation(NewLocation=dict(zip("XYZ", center)), bSweep=False, bTeleport=True)
                configured = self._get_navigation_library().SetAuthoredBoxHandGrip(
                    Humanoid=self._get_humanoid_handle(humanoid), Target=box,
                    LeftWristLocal=wrist_targets["left"], RightWristLocal=wrist_targets["right"],
                    Alpha=alpha, bAlignWrist=align,
                    LeftWristRotationLocal=grip["left"]["wrist_rotation"],
                    RightWristRotationLocal=grip["right"]["wrist_rotation"],
                    bAdaptBodyToPickup=adapt_body,
                )
                if not support_airborne or attempt == 5 or not configured:
                    break
                predict_rotation = False
                # A wrist constrained by the arm solver can pull the box closer.
                # Translating the whole box preserves both material contact points.
                residuals = []
                for side, hand in grip.items():
                    bone = getattr(interaction, f"{side}_wrist_bone")
                    wrist = tuple(_vector(mesh.GetSocketLocation(InSocketName=bone)).values())
                    value = mesh.GetSocketRotation(InSocketName=bone)
                    angles = tuple(float(_field(value, axis, 0.0)) for axis in ("Roll", "Pitch", "Yaw"))
                    offset = _rotate_ue_vector(hand["authored_palm_in_wrist_cm"], angles)
                    anchor = _rotate_ue_vector(hand["active_palm_anchor"], rotation)
                    residuals.append(tuple(w + d - c - a for w, d, c, a in
                                           zip(wrist, offset, center, anchor)))
                residual = max(residuals, key=lambda value: math.hypot(*value))
                if math.hypot(*residual) <= 0.1:
                    break
                center = tuple(c + d for c, d in zip(center, residual))
        else:
            box.K2_SetActorLocation(NewLocation=dict(zip("XYZ", center)), bSweep=False, bTeleport=True)
        if clear_approach and configured:
            self._avoid_box_during_grasp(
                humanoid, task, grip, center, rotation, lock_grip=acquire and support_airborne,
                adapt_body_to_pickup=adapt_body,
            )
        task["authored_box_contact"] = {
            "alpha": alpha, "support_z_cm": floor, "configured": configured,
            "bottom_gap_cm": center[2] - _box_vertical_extent(
                task["authored_box_support"]["half_size"], rotation) - floor,
        }
        task["last_frame"] = frame
        return center

    def _set_supported_pickup_frame(self, humanoid, task, frame, time_seconds):
        support = task["authored_box_support"]
        plan = task["plan"]
        last_ground_time = support.get("last_ground_time", time_seconds - 1.0 / plan.fps)
        if support["pickup_actor_floor"] is not None and time_seconds > last_ground_time:
            self._get_navigation_library().GroundCarryLift(
                Humanoid=self._get_humanoid_handle(humanoid), SurfaceZ=support["pickup_actor_floor"],
                MaxAdjustmentCm=90.0 * (time_seconds - last_ground_time),
            )
            support["last_ground_time"] = time_seconds
        takeoff = support["source_takeoff"]
        ground_z = support["pickup_floor"]
        position = time_seconds * plan.fps
        start, end, t = _sample_indices(position, len(support["bottoms"]))
        a, b = support["bottoms"][start], support["bottoms"][end]
        height = max(0.0, a + t * (b - a) - support["bottoms"][0]) if position >= takeoff - 1 else 0.0
        if position < takeoff - 1:
            source, rotation = support["centers"][0], support["rotations"][0]
        else:
            source = tuple(a + t * (b - a) for a, b in
                           zip(support["centers"][start], support["centers"][end]))
            rotation = tuple(a + t * ((b - a + 180.0) % 360.0 - 180.0) for a, b in
                             zip(support["rotations"][start], support["rotations"][end]))
        xy = tuple(initial + current - start for initial, current, start in zip(
            support["pickup_initial_xy"], source, support["centers"][0]))
        bottom_center = ground_z + _box_vertical_extent(support["half_size"], rotation)
        # The supported start fixes the box to the floor. By lift completion
        # it must reach the same pelvis-relative height that navigation uses.
        # Otherwise targets calibrated around a low box land above the hands
        # once the box moves up to the actual carry height.
        center_z = bottom_center + height
        if position > takeoff:
            source_pelvis_z = (
                (1.0 - t) * plan.pelvis_locations_cm[start][2] +
                t * plan.pelvis_locations_cm[end][2]
            )
            pelvis = _vector(task["humanoid_mesh"].GetSocketLocation(
                InSocketName=task["interaction"].pelvis_bone))
            body_offset = self._get_navigation_library().GetAuthoredCarryBodyOffset(
                Humanoid=self._get_humanoid_handle(humanoid))
            # Base the box trajectory on the authored pelvis. Using the
            # lowered pelvis feeds the reach correction back into the box
            # height and makes the character stay crouched while carrying.
            reference_z = pelvis["Z"] - _vector(body_offset)["Z"] + source[2] - source_pelvis_z
            if (grip := support.get("pickup_grip")) is not None:
                carry_frame = min(task["grip_frame"], plan.frame_count - 1)
                carry_z = support["centers"][carry_frame][2] - plan.pelvis_locations_cm[carry_frame][2]
                reference_z += _carry_box_height_from_palms(grip, support["rotations"][carry_frame], carry_z) - carry_z
            lift_blend = _carry_box_entry_blend(position - takeoff, max(task["grip_frame"] - takeoff, 1.0))
            center_z = max(bottom_center, center_z + lift_blend * (reference_z - center_z))
        center = (*xy, center_z)
        # The prop can clear the floor within the interpolation interval
        # before the detected takeoff frame. Finish acquiring on the floor.
        end = max(0, takeoff - 1) / plan.fps
        reach = min(max(support["pickup_reach_seconds"], 1.0 / plan.fps), end)
        airborne = center_z > bottom_center + 1e-6
        alpha = (1.0 if airborne else
                 _carry_box_entry_blend(time_seconds - (end - reach), reach))
        if time_seconds >= end - 2.0 * reach and "pickup_grip" not in support:
            support["pickup_grip"] = self._capture_pickup_box_grip(humanoid, task)
        acquire = not support.get("airborne_grip_locked") and (airborne or alpha >= 0.85)
        refine_start = end - 0.60 * reach
        if not support.get("airborne_grip_locked") and time_seconds >= refine_start:
            self._refine_supported_palm_grip(humanoid, task, support, time_seconds, refine_start, end)
        previous_time, previous_source, previous_actual = support.get(
            "pickup_motion", (time_seconds, center, center))
        # Follow the incoming source displacement. Bound only the extra motion
        # requested by the reach and mesh clearance solvers, across all iterations.
        expected = tuple(actual + c - previous for actual, c, previous in
                         zip(previous_actual, center, previous_source))
        max_correction = 60.0 * max(0.0, time_seconds - previous_time)
        solved = self._apply_authored_box_grip(
            humanoid, task, support.get("pickup_grip"), alpha, center, rotation, ground_z, frame,
            acquire=acquire, support_airborne=airborne, clear_approach=not support.get("airborne_grip_locked"),
            pickup_motion_limit=(expected, max_correction),
        )
        if acquire and airborne:
            # Capture the fully evaluated finger shape at takeoff. The
            # simulation has not presented this pose yet. Close any residual
            # palm gap before committing the material contact for the lift.
            grip = support["pickup_grip"]
            needs_refresh = False
            for side, hand in grip.items():
                fit = self._fit_carry_wrist_to_box(
                    humanoid, task, side, hand["authored_palm_in_wrist_cm"],
                    hand["active_palm_anchor"], hand["face_normal"],
                    tuple(hand["wrist_rotation"][key] for key in ("Roll", "Pitch", "Yaw")),
                )
                fit = _field(fit, "ReturnValue", fit)
                observed = _vector(_field(fit, "observed_palm_span"))
                fitted = _vector(_field(fit, "fitted_palm_span"))
                point = tuple(_vector(_field(fit, "palm")).values())
                grasp_displacement = math.dist(point, hand["active_palm_anchor"])
                hand["takeoff_contact_readback"] = {
                    "observed": observed, "fitted": fitted, "adjustment_cm": grasp_displacement,
                }
                if observed["Y"] >= 3 or fitted["Y"] < 3 or fitted["X"] < 0.15:
                    continue
                max_grasp_displacement = 0.5 * min(support["half_size"])
                if grasp_displacement > max_grasp_displacement:
                    continue
                hand["active_palm_anchor"] = point
                hand["fitted_palm_span"] = _field(fit, "fitted_palm_span")
                needs_refresh = True
            if needs_refresh:
                solved = self._apply_authored_box_grip(
                    humanoid, task, grip, alpha, solved, rotation, ground_z, frame,
                    support_airborne=True, clear_approach=True, pickup_motion_limit=(expected, max_correction),
                )
        support["pickup_motion"] = time_seconds, center, solved
        if airborne:
            support["airborne_grip_locked"] = True

    def _init_supported_placement(self, humanoid, task, start_frame, center, rotation, actor_yaw):
        support = task.get("authored_box_support")
        grip = task.get("rigid_carry_grip")
        if support is None or grip is None:
            return
        centers, bottoms = support["centers"], support["bottoms"]
        end = next((i for i in range(start_frame + 1, len(bottoms))
                    if bottoms[i] <= bottoms[-1] + 0.8), len(bottoms) - 1)
        facing = task["source_facing_yaws_degrees"]
        yaw_delta = actor_yaw - (facing[start_frame] if facing else 0.0)
        delta = tuple(b - a for a, b in zip(centers[start_frame], centers[end]))
        end_offset = _rotate_ue_vector(delta, (0.0, 0.0, yaw_delta))
        destination = tuple(value + offset for value, offset in zip(center, end_offset))
        floor = self._carry_support_height(humanoid, task, (*destination[:2], center[2] + 10.0))
        if floor is None:
            return
        wrists = {}
        for side in ("left", "right"):
            hand = grip[side]
            wrist = task[f"{side}_contact_local"]
            wrists[side] = {
                **hand,
                "wrist_on_box": wrist,
                "active_palm_anchor": hand["active_palm_anchor"],
            }
        # Reserve the landing footprint before the descent. A position picked
        # from the changing pose during descent can overshoot the supported pose.
        direction = self._carry_box_away_from_body(task, center)
        advance = 0.0
        if any(direction):
            landing = (*destination[:2], floor + support["half_size"][2])
            probe = self._measure_carry_box_clearance(
                humanoid, task, landing, (0.0, 0.0, rotation[2]), placement_direction=direction)
            required_advance = max(0.0, _field(probe, "LowerBodyAdvanceCm", 0.0))
            if required_advance > 0.0:
                candidate = tuple(c + required_advance * d for c, d in zip(destination, direction))
                candidate_floor = self._carry_support_height(humanoid, task, (*candidate[:2], center[2] + 10.0))
                if candidate_floor is not None and abs(candidate_floor - floor) <= 0.1:
                    destination, advance = candidate, required_advance
        support["place"] = dict(
            start_frame=start_frame, end_frame=end, start_center=center, start_rotation=rotation,
            start_bottom=center[2] - _box_vertical_extent(support["half_size"], rotation),
            destination=destination, floor=floor, grip=wrists, advance_cm=advance,
        )

    @staticmethod
    def _place_leg_length(mesh, pelvis_bone, ankle_bones):
        lengths = []
        for ankle in ankle_bones:
            length = 0.0
            bone = ankle
            point = tuple(_vector(mesh.GetSocketLocation(InSocketName=bone)).values())
            for _ in range(16):
                parent = str(mesh.GetParentBone(BoneName=bone))
                if parent.casefold() == pelvis_bone.casefold():
                    lengths.append(length)
                    break
                if not parent or parent.casefold() == "none" or parent == bone:
                    break
                location = tuple(_vector(mesh.GetSocketLocation(InSocketName=parent)).values())
                length += math.dist(location, point)
                bone, point = parent, location
        return sum(lengths) / 2.0 if len(lengths) == 2 else 0.0

    def _plan_supported_place_steps(self, humanoid, task, place, foot_anchors, yaw_radians):
        plan, mesh, interaction = task["plan"], task["humanoid_mesh"], task["interaction"]
        end = place["end_frame"]
        source_feet = getattr(plan, "source_foot_locations_cm", ())
        source_leg = getattr(plan, "source_leg_length_cm", None)
        facing = task["source_facing_yaws_degrees"]
        if len(source_feet) != 2 or not source_leg or not facing or end <= place["start_frame"] + 1:
            return
        clearance = getattr(mesh.GetAnimInstance(), "GetFlatFloorSoleClearancesCm", None)
        gaps = tuple(clearance()) if callable(clearance) else ()
        if len(gaps) != 2 or not all(math.isfinite(gap) for gap in gaps) or min(gaps) > 2.0:
            return
        ankle_bones = interaction.left_ankle_bone, interaction.right_ankle_bone
        leg = self._place_leg_length(mesh, interaction.pelvis_bone, ankle_bones)
        if leg <= 0.0:
            return
        scale = leg / source_leg
        feet = tuple(tuple(foot_anchors[side][axis] for axis in "XYZ") for side in ("left", "right"))
        source_box = task["authored_box_support"]["centers"][end]
        rotation = 0.0, 0.0, math.degrees(yaw_radians) - facing[end]
        x0, y0 = place["destination"][:2]
        targets = []
        grounded = min(range(2), key=lambda side: (round(gaps[side], 1), feet[side][2] - gaps[side]))
        support = feet[grounded]
        floor = self._carry_support_height(humanoid, task, (*support[:2], support[2] + 10.0))
        if floor is None:
            return
        # Keep the authored footprint relative to the box at set-down. The
        # route's last stance supplies the start of each swing, not its endpoint.
        for side in range(2):
            offset = tuple((a - b) * scale for a, b in zip(source_feet[side][end], source_box))
            dx, dy, _ = _rotate_ue_vector(offset, rotation)
            x, y = x0 + dx, y0 + dy
            landing = self._carry_support_height(humanoid, task, (x, y, feet[side][2] + 10.0))
            if landing is None or abs(landing - floor) > 1.0:
                return
            targets.append((x, y, support[2] - gaps[grounded] + landing - floor))
        if max(math.dist(foot, target) for foot, target in zip(feet, targets)) <= 2.0:
            return
        place["foot_step"] = feet, targets, 1 - grounded
        source_stance = tuple(0.5 * (a + b) for a, b in zip(source_feet[0][end], source_feet[1][end]))
        target_stance = tuple(0.5 * (a + b) for a, b in zip(*targets))
        match_height = abs(place["floor"] - floor) <= 0.04 * leg
        place["stance_pelvis"] = source_stance, target_stance, scale, rotation, match_height
        place["adapt_stance_reach"] = True

    def _update_supported_place_step(self, humanoid, task, place, position):
        feet, targets, first = place["foot_step"]
        span = place["end_frame"] - place["start_frame"]
        time = 2.0 * (position - place["start_frame"]) / (0.88 * span)
        anchors = []
        for side, (foot, target) in enumerate(zip(feet, targets)):
            swing = min(1.0, max(0.0, time - (side != first)))
            along = _carry_box_entry_blend(swing, 1.0)
            arc = min(8.0, 0.22 * math.dist(foot[:2], target[:2])) * math.sin(math.pi * swing) ** 2
            x, y, z = (a + along * (b - a) for a, b in zip(foot, target))
            anchors.append(dict(X=x, Y=y, Z=z + arc))
        source_stance, target_stance, scale, rotation, match_height = place["stance_pelvis"]
        pelvis = task["plan"].pelvis_locations_cm
        a, b, blend = _sample_indices(position, len(pelvis))
        delta = tuple(scale * (v + blend * (w - v) - origin)
                      for v, w, origin in zip(pelvis[a], pelvis[b], source_stance))
        offset = _rotate_ue_vector(delta, rotation)
        pelvis_target = tuple(a + b for a, b in zip(target_stance, offset))
        self._get_animation_library().ConfigureGroundedFootLock(
            Humanoid=self._get_humanoid_handle(humanoid), bEnable=True,
            LeftAnchorWorld=anchors[0], RightAnchorWorld=anchors[1],
            PelvisTargetWorld=dict(zip("XYZ", pelvis_target)),
            PelvisTargetAlpha=_carry_box_entry_blend(time, 2.0),
            bMatchPelvisHeight=match_height, as_dict=True,
        )

    def _set_supported_place_frame(self, humanoid, task, frame, time_seconds):
        support = task["authored_box_support"]
        place = support["place"]
        start, end = place["start_frame"], place["end_frame"]
        frame = max(start, min(frame, task["plan"].frame_count - 1))
        bottom0, bottom1 = support["bottoms"][start], support["bottoms"][end]
        span = bottom0 - bottom1
        position = max(start, time_seconds * task["plan"].fps)
        if "foot_step" in place:
            self._update_supported_place_step(humanoid, task, place, position)
        a, b, t = _sample_indices(position, len(support["bottoms"]))
        bottom = support["bottoms"][a] + t * (support["bottoms"][b] - support["bottoms"][a])
        progress = ((bottom0 - bottom) / span if span > 1e-4
                    else (position - start) / max(end - start, 1))
        progress = 1.0 if position >= end else min(1.0, max(place.get("progress", 0.0), progress))
        place["progress"] = progress
        roll, pitch, yaw = place["start_rotation"]
        rotation = (roll * (1.0 - progress), pitch * (1.0 - progress), yaw)
        floor = place["floor"]
        bottom = place["start_bottom"] + progress * (floor - place["start_bottom"])
        blend_seconds = min(task["place_transition_seconds"], 0.18)
        entry = _carry_box_entry_blend(time_seconds - task["place_start_seconds"], blend_seconds) if blend_seconds > 0 else 1.0
        # Blend toward the same horizontal endpoint all the way through support
        # contact and release. The authored descent still drives height.
        horizontal_progress = _carry_box_entry_blend(progress, 1.0)
        x, y = (a + horizontal_progress * (b - a)
                for a, b in zip(place["start_center"][:2], place["destination"][:2]))
        center = x, y, max(bottom, floor) + _box_vertical_extent(support["half_size"], rotation)
        # The entry snapshot already contains the grasp. Fade the placement
        # solver in from that pose before its full-strength clearance passes.
        alpha = entry * (1.0 - _carry_box_entry_blend(time_seconds - end / task["plan"].fps, 0.18))
        grips = place["grip"]
        grounded_grips = support.get("pickup_grip")
        if grounded_grips is not None:
            # The low carry grasp is selected for the standing pose. Use the
            # supported reach again as the box descends, while both hands
            # continue to follow the surface during the transition.
            blend = _carry_box_entry_blend(progress, 1.0)
            grips = {
                side: {
                    **hand,
                    "active_palm_anchor": _slide_box_grasp(
                        hand["active_palm_anchor"], grounded_grips[side]["active_palm_anchor"],
                        support["half_size"], blend,
                    ),
                } for side, hand in grips.items()
            }
            place["active_grip"] = grips
        self._apply_authored_box_grip(
            humanoid, task, grips, alpha, center, rotation, floor, frame,
            # Full-strength wrist clearance belongs to the held grasp. During
            # release it would restore hand IK after the authored fade.
            clear_approach=entry >= 1.0 and time_seconds <= end / task["plan"].fps,
            adapt_stance_reach=place.get("adapt_stance_reach", False),
        )

    def _set_offline_contact_object_frame(
        self, humanoid: Humanoid, task: dict[str, Any], frame: int,
    ) -> bool:
        """Replay the contact solver's object/pelvis track on the live actor."""
        plan = task["plan"]
        if not getattr(plan, "offline_contact_solved", False):
            return False
        replay = task["interaction"].offline_contact_object_replay
        if replay == "pelvis_track":
            return False
        frame = max(0, min(int(frame), plan.frame_count - 1))
        grip_frame = task.get("grip_frame")
        if grip_frame is not None and frame < int(grip_frame):
            return False
        interaction = task["interaction"]
        mesh = task["humanoid_mesh"]
        wrist_anchor_targets = (
            getattr(plan, "contact_target_source", "")
            == "original_smplx_wrist_ik_framewise_object_relative"
        )
        object_source = _source_proxy_center(
            plan, frame, interaction.original_object_local_center_cm,
        )
        left_source = (
            plan.left_hand_locations_cm[frame] if wrist_anchor_targets
            else plan.left_contact_locations_cm[frame]
        )
        right_source = (
            plan.right_hand_locations_cm[frame] if wrist_anchor_targets
            else plan.right_contact_locations_cm[frame]
        )

        def live_palm(bones: tuple[str, ...]) -> tuple[float, float, float]:
            samples = [
                _vector(mesh.GetSocketLocation(InSocketName=bone)) for bone in bones
            ]
            return tuple(
                sum(sample[axis] for sample in samples) / len(samples)
                for axis in "XYZ"
            )

        if wrist_anchor_targets:
            left_value = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.left_wrist_bone,
            ))
            right_value = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.right_wrist_bone,
            ))
            left_live = tuple(left_value[axis] for axis in "XYZ")
            right_live = tuple(right_value[axis] for axis in "XYZ")
        else:
            left_live = live_palm(tuple(interaction.left_palm_bones))
            right_live = live_palm(tuple(interaction.right_palm_bones))
        body_origin_track = getattr(
            plan, "body_frame_origin_locations_cm", (),
        )
        pelvis_source = (
            body_origin_track[frame]
            if body_origin_track else plan.pelvis_locations_cm[frame]
        )
        body_origin_bones = tuple(interaction.body_frame_origin_bones)
        if body_origin_bones:
            origin_samples = [
                _vector(mesh.GetSocketLocation(InSocketName=bone))
                for bone in body_origin_bones
            ]
            pelvis_live = tuple(
                sum(sample[axis] for sample in origin_samples)
                / len(origin_samples)
                for axis in "XYZ"
            )
        else:
            pelvis_value = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.pelvis_bone,
            ))
            pelvis_live = tuple(pelvis_value[axis] for axis in "XYZ")
        desired, live_basis = _map_object_through_body_grip(
            object_source, pelvis_source, left_source, right_source,
            pelvis_live, left_live, right_live,
        )
        source_basis = _body_grip_basis(
            pelvis_source, left_source, right_source,
        )
        source_rotation = plan.object_rotations_degrees[frame]
        source_rotation = (
            source_rotation[0], source_rotation[1],
            source_rotation[2] + float(task.get("object_yaw_offset_degrees", 0.0)),
        )
        roll, pitch, yaw = _object_rotation_from_grip(
            _object_axes_in_grip(source_rotation, source_basis), live_basis,
        )
        if wrist_anchor_targets:
            anchors = _framewise_wrist_contact_anchors(
                plan, interaction, frame, (roll, pitch, yaw),
                float(task.get("object_yaw_offset_degrees", 0.0)),
            )
            if anchors is not None:
                roll, pitch, yaw = _align_object_rotation_to_contact_pair(
                    (roll, pitch, yaw),
                    anchors["left"]["point_local"],
                    anchors["right"]["point_local"],
                    left_live, right_live,
                )
                desired = _object_location_from_fixed_contacts(
                    anchors["left"]["point_local"],
                    anchors["right"]["point_local"],
                    left_live, right_live, (roll, pitch, yaw),
                )
                task["navigation_runtime_contact_local"] = anchors
        task["target_actor"].K2_SetActorLocation(
            NewLocation=dict(zip("XYZ", desired)), bSweep=False, bTeleport=True,
        )
        task["target_actor"].K2_SetActorRotation(
            NewRotation={"Roll": roll, "Pitch": pitch, "Yaw": yaw},
            bTeleportPhysics=True,
        )
        task["last_frame"] = frame
        return True

    def _set_original_object_frame(
        self, humanoid: Humanoid, task: dict[str, Any], frame: int,
        *, allow_offline_contact: bool = True,
    ) -> None:
        if (allow_offline_contact
                and self._set_offline_contact_object_frame(humanoid, task, frame)):
            return
        plan = task["plan"]
        frame = max(0, min(int(frame), plan.frame_count - 1))
        relative = _source_proxy_center(
            plan, frame,
            task["interaction"].original_object_local_center_cm,
        )
        roll, pitch, yaw = plan.object_rotations_degrees[frame]
        yaw += float(task.get("object_yaw_offset_degrees", 0.0))
        target_actor = task["target_actor"]
        replay = task["interaction"].offline_contact_object_replay
        phase_anchor = task.get("fragmented_authored_phase_anchor")
        if phase_anchor is not None:
            source_pelvis0 = phase_anchor["source_pelvis"]
            live_pelvis0 = phase_anchor["live_pelvis"]
            yaw_delta = float(phase_anchor["yaw_delta_degrees"])
            delta = tuple(
                relative[index] - source_pelvis0[index]
                for index in range(3)
            )
            rotated = _rotate_ue_vector(delta, (0.0, 0.0, yaw_delta))
            location = tuple(
                live_pelvis0[index] + rotated[index]
                for index in range(3)
            )
            yaw += yaw_delta
        else:
            anchor = task["anchor"]
            location = (
                anchor["X"] + relative[0],
                anchor["Y"] + relative[1],
                anchor["Z"] + relative[2],
            )
        # At the first stable carry frame, the source object is rigidly held by
        # both wrists.  Retargeting can move the live wrists relative to the
        # pelvis by tens of centimetres; carrying that pelvis-space error into
        # navigation makes correct IK targets appear to float around the prop.
        # Reconstruct the prop from the source object-to-wrist relationship at
        # contact acquisition so every skeleton starts navigation calibrated to
        # its evaluated hands.  Earlier approach frames remain pelvis-authored,
        # so the prop does not follow hands before it is grasped.
        grip_frame = task.get("grip_frame")
        mesh = task.get("humanoid_mesh")
        if (grip_frame is not None and mesh is not None
                and frame >= int(grip_frame)
                and replay not in {"pelvis_track", "fragmented"}):
            interaction = task["interaction"]
            left_wrist = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.left_wrist_bone))
            right_wrist = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.right_wrist_bone))
            left_source = plan.left_hand_locations_cm[frame]
            right_source = plan.right_hand_locations_cm[frame]
            location, _ = _two_hand_object_location(
                relative,
                left_source,
                right_source,
                tuple(left_wrist[axis] for axis in "XYZ"),
                tuple(right_wrist[axis] for axis in "XYZ"),
            )
            roll, pitch, yaw = _map_object_rotation_between_grips(
                (roll, pitch, yaw), left_source, right_source,
                tuple(left_wrist[axis] for axis in "XYZ"),
                tuple(right_wrist[axis] for axis in "XYZ"),
            )
        target_actor.K2_SetActorLocation(
            NewLocation=dict(zip("XYZ", location)),
            bSweep=False, bTeleport=True,
        )
        target_actor.K2_SetActorRotation(
            NewRotation={"Roll": roll, "Pitch": pitch, "Yaw": yaw},
            bTeleportPhysics=True,
        )
        task["last_frame"] = frame

    def _start_hoi_nav_original(
        self, humanoid: Humanoid, interaction: HoiNavInteraction,
        target: InteractionTarget,
    ) -> InteractionStatus:
        plan = interaction.original_motion()
        interaction.validate_original_asset(plan)
        configured = self._get_animation_library().ConfigureAnimationAssets(
            Humanoid=self._get_humanoid_handle(humanoid),
            AnimationAssets={
                **getattr(humanoid.config, "animation_assets", {}),
                interaction.original_action_name: interaction.original_animation_asset,
            },
            as_dict=True,
        )
        if str(_field(configured, "state", "Success")).lower() == "failed":
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="original",
                target_name=target.name,
                error=str(_field(configured, "error", "Could not configure original clip")),
            )
        actor = self._get_humanoid_handle(humanoid)
        mesh = self.game.unreal_service.get_component_by_class(
            actor=actor, uclass="USkeletalMeshComponent"
        )
        # Object locations are authored relative to the source pelvis at frame
        # zero. Capture its world anchor before replacing the current animation.
        # AnimAction applies a static SMPL-X root-pose compensation while the
        # new clip starts; sampling pelvis during that transition used the
        # uncompensated height and left the prop roughly 30--35 cm above the
        # hands for the rest of the action.
        anchor = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.pelvis_bone))
        self.schedule_animations(humanoid, (AnimationRequest(
            action=interaction.original_action_name,
            count=1,
            start_position_seconds=(
                0.0 if interaction.strict_animsequence_replay else None
            ),
            # A completed queue item immediately restores the previous AnimBP.
            # Strict diagnostics must keep the final optimized pose observable
            # instead of recording one terminal idle/reference-pose frame.
            pause_after_seconds=(
                max(plan.duration_seconds - 0.5 / plan.fps, 1.0 / plan.fps)
                if interaction.strict_animsequence_replay else None
            ),
            root_motion_mode="force_origin",
        ),))
        task = {
            "interaction": interaction, "target": target,
            "phase": "original", "plan": plan, "anchor": anchor,
            "target_actor": self._get_interaction_target_handle(target),
            "humanoid_mesh": mesh,
            "anchor_initialized": True,
            "authored_actor_yaw_degrees": float(
                _field(actor.K2_GetActorRotation(), "yaw", 0.0)
            ),
            "last_frame": 0,
        }
        self._set_original_object_frame(humanoid, task, 0)
        self._task_interactions[humanoid] = task
        self._hoi_nav_interactions[humanoid] = interaction
        return InteractionStatus(
            state="Active", kind=interaction.kind, phase="original",
            target_name=target.name, animation_time_seconds=0.0,
            animation_phase=0.0,
        )

    def _hoi_nav_original_status(
        self, humanoid: Humanoid, task: dict[str, Any]
    ) -> InteractionStatus:
        interaction, target, plan = task["interaction"], task["target"], task["plan"]
        animation = self.animation_status(humanoid)
        if animation.state == "Failed":
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="original",
                target_name=target.name, error=animation.error,
            )
        position = max(0.0, float(animation.playback_position_seconds))
        frame = min(int(round(position * plan.fps)), plan.frame_count - 1)
        if not task.get("anchor_initialized"):
            pelvis = _vector(task["humanoid_mesh"].GetSocketLocation(
                InSocketName=interaction.pelvis_bone))
            authored = plan.pelvis_locations_cm[frame]
            task["anchor"] = {
                "X": pelvis["X"] - authored[0],
                "Y": pelvis["Y"] - authored[1],
                "Z": pelvis["Z"] - authored[2],
            }
            task["anchor_initialized"] = True
        terminal = animation.state in {"Paused", "Completed", "Idle", "Stopped"}
        if terminal and task.get("last_frame", 0) >= plan.frame_count - 2:
            frame = plan.frame_count - 1
        self._set_original_object_frame(humanoid, task, frame)
        if terminal and frame == plan.frame_count - 1:
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            state = "Stopped"
        else:
            state = "Active"
        return InteractionStatus(
            state=state, kind=interaction.kind, phase="original",
            target_name=target.name,
            animation_time_seconds=position,
            animation_phase=frame / max(plan.frame_count - 1, 1),
            animation_finished=state == "Stopped",
        )

    def _solve_hoi_nav_box_transport(self, humanoid, task, live_palms, live_wrists):
        grip = task.get("navigation_anatomical_grip")
        if grip is None:
            return None
        offset, authored_rotation = grip
        body = self._get_navigation_library().MeasureCarryKinematics(
            Humanoid=self._get_humanoid_handle(humanoid),
            GripDirection=dict(zip("XYZ", offset)), bWorldGripDirection=False, as_dict=True,
        )
        task["navigation_carry_kinematics_valid"] = bool(_field(body, "bValid", False))
        if not task["navigation_carry_kinematics_valid"]:
            return None
        pelvis = tuple(_vector(_field(body, "Pelvis")).values())
        normal = tuple(_vector(_field(body, "TorsoClearanceAxis")).values())
        forward = _vector(_field(body, "Forward"))
        yaw = math.degrees(math.atan2(forward["Y"], forward["X"]))
        rotation = (authored_rotation[0], authored_rotation[1], authored_rotation[2] + yaw)
        world_offset = _rotate_ue_vector(offset, (0.0, 0.0, yaw))
        preferred = tuple(pelvis[i] + world_offset[i] for i in range(3))
        axes = tuple(_rotate_ue_vector(axis, rotation)
                     for axis in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
        surfaces = task.get("navigation_contact_surface") or {}
        wrist_offsets = []
        for side in ("left", "right"):
            palm_local = surfaces.get(side, {}).get("palm_contact_local")
            if palm_local is None:
                wrist_offsets = []
                break
            palm = _rotate_ue_vector(tuple(palm_local), rotation)
            wrist_offsets.append(tuple(
                palm[i] + live_wrists[side][axis] - live_palms[side][i]
                for i, axis in enumerate("XYZ")
            ))
        center, overreach, clearance = solve_box_center(
            preferred, pelvis, normal, _field(body, "TorsoSupportCm"),
            tuple(size * 0.5 for size in task["target"].local_bounds_size_cm),
            axes, [tuple(_vector(point).values()) for point in _field(body, "Shoulders")],
            _field(body, "ArmReachCm"), wrist_offsets,
        )
        task["navigation_carry_overreach_cm"] = overreach
        task["navigation_carry_torso_clearance_cm"] = clearance
        task["navigation_carry_torso_support_cm"] = _field(body, "TorsoSupportCm")
        return center, dict(zip(("Roll", "Pitch", "Yaw"), rotation))

    def _set_rigid_carry_box_frame(self, humanoid, task, frame):
        actor = self._get_humanoid_handle(humanoid)
        box = task["target_actor"]
        grip = task["rigid_carry_grip"]
        actor_position = tuple(_vector(actor.K2_GetActorLocation()).values())
        actor_heading = float(_field(actor.K2_GetActorRotation(), "Yaw", 0.0))
        now = float(actor.GetGameTimeSinceCreation())
        blend = _carry_box_entry_blend(now - grip["start_time"], grip["duration"])
        task["navigation_carry_entry_blend"] = blend

        def mix(start, end):
            return tuple(a + blend * (b - a) for a, b in zip(start, end))

        wrist_local = {}
        wrist_rotations = {}
        fixed_palm_anchors = grip.get("fixed_palm_anchors", False)
        half_extent = tuple(size * 0.5 for size in task["target"].local_bounds_size_cm)
        body = self._get_navigation_library().MeasureCarryKinematics(
            Humanoid=actor,
            GripDirection=dict(zip("XYZ", grip["carry_offset"])),
            bWorldGripDirection=False, as_dict=True,
        )
        valid = bool(_field(body, "bValid", False))
        task["navigation_carry_kinematics_valid"] = valid
        forward = tuple(_vector(_field(body, "Forward")).values()) if valid else (0., 0., 0.)
        heading = carried_box_heading(actor_heading, forward, blend)
        pelvis = tuple(_vector(_field(body, "Pelvis")).values()) if valid else None
        reach = _field(body, "ArmReachCm", ()) if valid else ()
        shoulders = [tuple(_vector(point).values()) for point in _field(body, "Shoulders")] if valid else ()
        elapsed = max(0.0, now - grip.get("body_clearance_time", now))
        settling_time, correction_budget = carry_correction_limits(reach, half_extent, elapsed) if valid else (0.18, 0.0)
        if fixed_palm_anchors and valid:
            heading = stabilize_carry_heading(
                grip.get("displayed_box_heading"), forward, shoulders, actor_heading, blend, grip["carry_offset"],
                reach, half_extent, elapsed, task.get("navigation_carry_turning", False))
            grip["displayed_box_heading"] = heading
        for side in ("left", "right"):
            hand = grip[side]
            wrist_rotations[side] = hand["wrist_rotation"]
            if fixed_palm_anchors:
                palm_offset = _rotate_ue_vector(
                    hand["authored_palm_in_wrist_cm"], tuple(wrist_rotations[side].values()),
                )
                wrist_local[side] = tuple(p - v for p, v in zip(hand["active_palm_anchor"], palm_offset))
                continue
            wrist_local[side] = mix(hand["wrist_at_pickup"], hand["wrist_on_box"])
            if (adjustment := hand.get("reachable_grip")) is not None:
                start_time, start, end = adjustment
                alpha = _carry_box_entry_blend(now - start_time, grip["duration"])
                wrist_local[side] = tuple(a + alpha * (b - a) for a, b in zip(start, end))
            hand["active_palm_anchor"] = tuple(
                w - offset for w, offset in zip(wrist_local[side], hand["wrist_from_palm"]))

        seed_rotation = grip["entry_rotation"]
        target_rotation = grip["carry_rotation"]
        trajectory = grip.get("authored_residuals")
        residual = (0.0,) * 8
        if trajectory:
            fps = task["plan"].fps
            overlay_time = task.get("navigation_overlay_position_seconds", frame / fps)
            residual = _sample_carry_overlay(
                trajectory, (overlay_time - task["carry_start_seconds"]) * fps,
                (task["carry_end_seconds"] - task["carry_start_seconds"]) * fps,
                task["overlay_loop_blend_seconds"] * fps,
            )
        lateral, angular = residual[1], residual[3:6]
        if valid and fixed_palm_anchors and trajectory:
            lateral, angular = limit_carry_sway(lateral, angular, reach, wrist_local.values(), half_extent)
        rotation = tuple(
            angle + blend * ((target - angle + 180.0) % 360.0 - 180.0 + delta)
            for angle, target, delta in zip(seed_rotation, target_rotation, angular)
        )
        rotation = rotation[0], rotation[1], rotation[2] + heading
        heading_rotation = (0.0, 0.0, heading)
        initial = _rotate_ue_vector(grip["entry_offset"], heading_rotation)
        # Retain an acquired grip through the gait cycle. Reproject only the
        # movement that the current torso or arm geometry actually requires.
        held_offset = _rotate_ue_vector(grip.get("held_offset", grip["carry_offset"]), heading_rotation)
        entry = tuple(root + offset for root, offset in zip(actor_position, initial))
        if fixed_palm_anchors:
            entry = mix(grip["entry_center"], entry)
        pelvis_rise = (pelvis[2] - actor_position[2] - grip["reference_pelvis_height"]
                       if pelvis is not None and "reference_pelvis_height" in grip else 0.0)
        vertical = pelvis_rise
        if trajectory:
            if blend < 1.0 or "entry_pelvis_rise" not in grip:
                grip["entry_pelvis_rise"] = pelvis_rise
            entry_rise = grip["entry_pelvis_rise"]
            # The source box already includes the source pelvis bob. Map the
            # residual difference from the live gait within that source range.
            amplitude = grip["authored_pelvis_height_range"]
            mismatch = pelvis_rise - entry_rise - residual[6]
            correction = max(-amplitude, min(amplitude, mismatch)) * 0.5
            vertical = residual[7] + entry_rise + correction
        motion_offset = (residual[0], lateral, vertical)
        if pelvis is not None:
            live_pelvis = _inverse_rotate_ue_vector(
                tuple(p - r for p, r in zip(pelvis, actor_position)), heading_rotation)
            neutral_pelvis = grip["reference_pelvis_offset"]
            motion_offset = (motion_offset[0] + live_pelvis[0] - neutral_pelvis[0],
                             motion_offset[1] + live_pelvis[1] - neutral_pelvis[1], vertical)
        motion_offset = _rotate_ue_vector(motion_offset, heading_rotation)
        origin = actor_position
        preferred = tuple(root + held + motion for root, held, motion in
                          zip(origin, held_offset, motion_offset))
        task["navigation_carry_authored_height_cm"] = residual[7]
        task["navigation_carry_pelvis_rise_cm"] = pelvis_rise
        reference_center = mix(entry, preferred)
        previous_shift = _rotate_ue_vector(
            grip.get("displayed_box_correction", (0., 0., 0.)), heading_rotation)
        continued = tuple(c + d for c, d in zip(reference_center, previous_shift))
        decay = math.exp(-elapsed / settling_time)
        # Preserve the source motion and damp only the required geometry correction.
        center = tuple(c + decay * d for c, d in zip(reference_center, previous_shift))
        if valid:
            axis = tuple(_vector(_field(body, "TorsoClearanceAxis")).values())
            support = float(_field(body, "TorsoSupportCm"))
            axes = tuple(_rotate_ue_vector(axis, rotation)
                         for axis in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
            offsets = [_rotate_ue_vector(wrist_local[side], rotation) for side in ("left", "right")]
            solved, overreach, _ = solve_box_center(
                center if fixed_palm_anchors else preferred, pelvis, axis, support, half_extent, axes,
                shoulders, reach, offsets, keep_grasp=fixed_palm_anchors,
                torso_clearance_blend=blend if fixed_palm_anchors else 1.0,
            )
            center = solved if fixed_palm_anchors else mix(entry, solved)
            if blend == 1.0 and overreach <= 0.05 and not fixed_palm_anchors:
                held = _inverse_rotate_ue_vector(
                    tuple(value - root - motion for value, root, motion in
                          zip(center, origin, motion_offset)), heading_rotation)
                grip["held_offset"] = (*held[:2], grip["carry_offset"][2])
            task["navigation_carry_torso_support_cm"] = support
            if blend == 1.0 and not fixed_palm_anchors:
                for side, shoulder, length in zip(("left", "right"), shoulders, reach):
                    hand = grip[side]
                    if "reachable_grip" in hand:
                        continue
                    shoulder_local = _inverse_rotate_ue_vector(
                        tuple(s - c for s, c in zip(shoulder, center)), rotation)
                    wrist = wrist_local[side]
                    if math.dist(shoulder_local, wrist) <= float(length) + 1.0:
                        continue
                    # Keep the acquired face. Move the grasp along that face
                    # once, with some flexion reserve for the next gait phase.
                    adjusted = fit_reachable_wrist_on_box_face(
                        wrist, shoulder_local, hand["wrist_from_palm"],
                        hand["face_axis"], half_extent, float(length))
                    if adjusted is not None:
                        hand["reachable_grip"] = now, wrist, adjusted
        if fixed_palm_anchors and valid:
            center = self._clear_carried_box_in_reach(
                humanoid, task, center, rotation, axis, shoulders, reach, offsets, continued)
            if "displayed_box_correction" in grip and elapsed > 0.0:
                # Continue the achieved correction in the moving body frame.
                # The authored box bob and the route still advance at full speed.
                distance = math.dist(continued, center)
                if distance > 0.1:
                    limit = min(1.0, correction_budget / distance)
                    for alpha in (min(1.0 - decay, limit), limit):
                        candidate = tuple(a + alpha * (b - a) for a, b in zip(continued, center))
                        if any(math.dist(s, tuple(c + d for c, d in zip(candidate, offset))) > length + 0.05
                               for s, offset, length in zip(shoulders, offsets, reach, strict=True)):
                            continue
                        depths = _field(self._measure_carry_box_clearance(
                            humanoid, task, candidate, rotation), "PenetrationCm", {})
                        if max(depths.get(part, 0.0) for part in ("body", "left_leg", "right_leg")) <= 0.08:
                            center = candidate
                            break
        box.K2_SetActorRotation(
            NewRotation=dict(zip(("Roll", "Pitch", "Yaw"), rotation)), bTeleportPhysics=True)
        configured = False
        wrist_feedback_origin = center
        for attempt in range(4 if fixed_palm_anchors else 1):
            box.K2_SetActorLocation(NewLocation=dict(zip("XYZ", center)), bSweep=False, bTeleport=True)
            configured = self._get_navigation_library().SetNavigationRigidHandGrip(
                Humanoid=actor, Target=box,
                LeftWristLocal=dict(zip("XYZ", wrist_local["left"])),
                RightWristLocal=dict(zip("XYZ", wrist_local["right"])),
                LeftWristRotationLocal=wrist_rotations["left"],
                RightWristRotationLocal=wrist_rotations["right"],
                BoxHalfExtentCm=dict(zip("XYZ", half_extent)) if fixed_palm_anchors else dict.fromkeys("XYZ", 0.0),
                as_dict=True,
            )
            if isinstance(configured, dict):
                configured = configured.get("ReturnValue", False)
            if not fixed_palm_anchors or not configured:
                break
            measured = self._measure_carry_box_clearance(humanoid, task, center, rotation)
            depths = _field(measured, "PenetrationCm", {})
            if attempt == 3:
                break
            if valid and max(depths.get(region, 0.0) for region in ("body", "left_leg", "right_leg")) > 0.02:
                current_offsets = [_rotate_ue_vector(wrist_local[side], rotation) for side in ("left", "right")]
                resolved = self._clear_carried_box_in_reach(
                    humanoid, task, center, rotation, axis, shoulders, reach, current_offsets, continued)
                if math.dist(center, resolved) > 0.01:
                    center = resolved
                    wrist_feedback_origin = center
                    continue
            mesh, interaction = task["humanoid_mesh"], task["interaction"]
            wrist_residuals = []
            for side, local in wrist_local.items():
                bone = getattr(interaction, f"{side}_wrist_bone")
                actual = tuple(_vector(mesh.GetSocketLocation(InSocketName=bone)).values())
                offset = _rotate_ue_vector(local, rotation)
                wrist_residuals.append(tuple(w - c - d for w, c, d in zip(actual, center, offset)))
            # The box has one translation shared by both fixed palm anchors.
            # Chasing the worse wrist can move the other wrist in the wrong
            # direction, then repeat with opposite signs in the same frame.
            residual = tuple(0.5 * (left + right) for left, right in zip(*wrist_residuals))
            length = math.hypot(*residual)
            if length <= 0.1:
                break
            feedback_room = max(0.0, correction_budget - math.dist(center, wrist_feedback_origin))
            if feedback_room <= 0.01:
                break
            delta = tuple(value * min(0.5, feedback_room / length) for value in residual)
            candidate = tuple(value + shift for value, shift in zip(center, delta))
            if valid:
                current_offsets = [_rotate_ue_vector(wrist_local[side], rotation) for side in ("left", "right")]
                candidate = self._clear_carried_box_in_reach(
                    humanoid, task, candidate, rotation, axis, shoulders, reach, current_offsets, continued)
                if math.dist(candidate, wrist_feedback_origin) > correction_budget + 0.01:
                    break
            center = candidate
        if fixed_palm_anchors and valid:
            grip["displayed_box_correction"] = _inverse_rotate_ue_vector(
                tuple(c - p for c, p in zip(center, reference_center)), heading_rotation)
            grip["body_clearance_time"] = now
        if fixed_palm_anchors and configured:
            hand_depth = max(depths.get("left_hand", 0.0), depths.get("right_hand", 0.0))
            if hand_depth > 0.80:
                library = self._get_navigation_library()
                zero = dict.fromkeys("XYZ", 0.0)
                # Articulated digits can still cross the surface under a
                # collision-safe wrist. Move the digit chains only.
                library.SetBoxHandGrip(
                    Humanoid=actor, Target=box, BoxCenterLocal=zero,
                    BoxHalfExtentCm=dict(zip("XYZ", task["authored_box_support"]["half_size"])),
                    Alpha=1.0, LeftPreferredSurfaceNormalLocal=zero,
                    RightPreferredSurfaceNormalLocal=zero, bAlignWrist=False,
                )
        if valid:
            task["navigation_carry_torso_clearance_cm"] = (
                math.fsum((x - p) * a for x, p, a in zip(center, pelvis, axis)) - support
                - math.fsum(h * abs(math.fsum(x * a for x, a in zip(local_axis, axis)))
                            for h, local_axis in zip(half_extent, axes))
            )
            task["navigation_carry_overreach_cm"] = max(
                max(0.0, math.dist(shoulder, tuple(x + o for x, o in zip(center, offset))) - float(length))
                for shoulder, offset, length in zip(shoulders, offsets, reach)
            )
        task["last_frame"] = frame
        task["left_contact_local"] = wrist_local["left"]
        task["right_contact_local"] = wrist_local["right"]
        return bool(configured)

    def _set_hoi_nav_navigation_object_frame(
        self, humanoid: Humanoid, task: dict[str, Any], frame: int,
    ) -> bool | None:
        """Reconstruct the prop from the calibrated live hand anchors."""
        if task.get("rigid_carry_grip") is not None:
            return self._set_rigid_carry_box_frame(humanoid, task, frame)
        if (task.get("navigation_object_actor_offset_local") is None
                and not task.get("navigation_grasp_calibrated")
                and self._set_offline_contact_object_frame(humanoid, task, frame)):
            return
        plan = task["plan"]
        frame = max(0, min(int(frame), plan.frame_count - 1))
        object_source = _source_proxy_center(
            plan, frame,
            task["interaction"].original_object_local_center_cm,
        )
        left_source = plan.left_hand_locations_cm[frame]
        right_source = plan.right_hand_locations_cm[frame]
        actor = self._get_humanoid_handle(humanoid)
        yaw_degrees = float(_field(actor.K2_GetActorRotation(), "yaw", 0.0))
        mesh = task["humanoid_mesh"]
        interaction = task["interaction"]
        left_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.left_wrist_bone))
        right_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.right_wrist_bone))
        desired, live_basis = _two_hand_object_location(
            object_source, left_source, right_source,
            tuple(left_wrist[axis] for axis in "XYZ"),
            tuple(right_wrist[axis] for axis in "XYZ"),
            task.get("navigation_grip_residual_local", (0.0, 0.0, 0.0)),
        )
        target_actor = task["target_actor"]
        source_rotation = plan.object_rotations_degrees[frame]
        calibrated_rotation = task.get("navigation_object_rotation")
        source_rotation0 = task.get("navigation_source_object_rotation")
        axes_in_grip = task.get("navigation_object_axes_in_grip")
        if axes_in_grip is not None:
            roll, pitch, yaw = _object_rotation_from_grip(
                axes_in_grip, live_basis,
            )
            rotation = {"Roll": roll, "Pitch": pitch, "Yaw": yaw}
        elif calibrated_rotation is not None and source_rotation0 is not None:
            rotation = {}
            for axis, source_value, source_value0 in zip(
                ("Roll", "Pitch", "Yaw"), source_rotation, source_rotation0,
            ):
                delta = (source_value - source_value0 + 180.0) % 360.0 - 180.0
                # A carried rigid object should stay near its calibrated grip
                # orientation. Large source-space rotation deltas are commonly
                # coordinate/retarget artefacts and can swing a fixed contact
                # behind the torso. Preserve subtle authored tilt while keeping
                # the object in the humanoid's reachable front workspace.
                limit = 12.0 if axis == "Yaw" else 8.0
                delta = max(-limit, min(limit, delta))
                rotation[axis] = calibrated_rotation[axis] + delta
            if (task.get("navigation_hand_contact_ik", False)
                    and not interaction.lock_navigation_object_rotation):
                grip_yaw = math.degrees(math.atan2(
                    right_wrist["Y"] - left_wrist["Y"],
                    right_wrist["X"] - left_wrist["X"],
                ))
                grip_yaw0 = float(task["navigation_grip_yaw0"])
                grip_delta = (grip_yaw - grip_yaw0 + 180.0) % 360.0 - 180.0
                # Legacy mode fits carry yaw to the live wrist pair. In locked
                # mode, actor yaw is the stable turn signal; the wrist span can
                # briefly collapse or cross during an animation transition.
                rotation["Yaw"] = calibrated_rotation["Yaw"] + grip_delta
            else:
                actor_yaw0 = float(task.get("navigation_actor_yaw", yaw_degrees))
                rotation["Yaw"] += (
                    yaw_degrees - actor_yaw0 + 180.0) % 360.0 - 180.0
        else:
            roll, pitch, source_yaw = source_rotation
            rotation = {
                "Roll": roll, "Pitch": pitch, "Yaw": source_yaw + yaw_degrees,
            }
        # During navigation the prop must follow the character root through
        # turns. Rebuilding its translation from the live pelvis/palm triangle
        # each frame is unstable: locomotion overlays can rotate or collapse
        # that triangle, teleporting the box while the actor moves smoothly.
        # Capture one actor-local rigid grasp at the hand-off and carry that
        # transform with the actor; the fixed object-local palm anchors then
        # drive the hands through the surface IK below.
        actor_relative_offset = task.get("navigation_object_actor_offset_local")
        if (actor_relative_offset is not None
                and task.get("navigation_hand_contact_ik", False)):
            actor_location = _vector(actor.K2_GetActorLocation())
            actor_rotation_value = actor.K2_GetActorRotation()
            actor_yaw = float(_field(actor_rotation_value, "yaw", 0.0))
            rotated_offset = _rotate_ue_vector(
                tuple(actor_relative_offset), (0.0, 0.0, actor_yaw),
            )
            desired = tuple(
                actor_location[axis] + rotated_offset[index]
                for index, axis in enumerate("XYZ")
            )
            base_rotation = task["navigation_object_actor_rotation_offset"]
            rotation = {
                "Roll": base_rotation["Roll"],
                "Pitch": base_rotation["Pitch"],
                "Yaw": actor_yaw + base_rotation["Yaw"],
            }
        live_palms = {}
        for side, wrist in (("left", left_wrist), ("right", right_wrist)):
            palm_bones = (interaction.left_palm_bones if side == "left"
                          else interaction.right_palm_bones)
            palm_samples = [
                _vector(mesh.GetSocketLocation(InSocketName=bone))
                for bone in palm_bones
            ]
            live_palms[side] = (
                tuple(wrist[axis] for axis in "XYZ") if not palm_samples else
                tuple(sum(point[axis] for point in palm_samples)
                      / len(palm_samples) for axis in "XYZ")
            )
        if not task.get("navigation_hand_contact_ik", False):
            # The offline solve owns the arms, so the prop must inherit their
            # full rigid orientation as well as their midpoint.  A yaw-only
            # actor attachment keeps translation stable but visibly leaves the
            # box behind when the authored palms tilt.  Two wrists alone do not
            # define roll about their connecting line and become singular when
            # they approach/cross; pelvis + two evaluated palm pads form a
            # stable 3-D body-grip frame instead.
            body_origin_bones = tuple(interaction.body_frame_origin_bones)
            if body_origin_bones:
                origin_samples = [
                    _vector(mesh.GetSocketLocation(InSocketName=bone))
                    for bone in body_origin_bones
                ]
                live_pelvis = tuple(
                    sum(sample[axis] for sample in origin_samples)
                    / len(origin_samples)
                    for axis in "XYZ"
                )
            else:
                pelvis_value = _vector(mesh.GetSocketLocation(
                    InSocketName=interaction.pelvis_bone,
                ))
                live_pelvis = tuple(pelvis_value[axis] for axis in "XYZ")
            live_body_basis = _body_grip_basis(
                live_pelvis, live_palms["left"], live_palms["right"],
            )
            object_axes_in_body_grip = task.get(
                "navigation_object_axes_in_body_grip",
            )
            if object_axes_in_body_grip is None:
                # Compatibility fallback for tasks created before the travel
                # hand-off calibration was introduced.
                object_axes_in_body_grip = _object_axes_in_grip(
                    tuple(rotation[axis] for axis in ("Roll", "Pitch", "Yaw")),
                    live_body_basis,
                )
            rotation = dict(zip(
                ("Roll", "Pitch", "Yaw"),
                _object_rotation_from_grip(
                    object_axes_in_body_grip, live_body_basis,
                ),
            ))
        contact_surfaces = task.get("navigation_contact_surface")
        left_contact_local = task.get("left_contact_local")
        right_contact_local = task.get("right_contact_local")
        if task.get("navigation_framewise_wrist_anchors", False):
            # The accepted offline patch does not define one nearest-surface
            # point.  It stores the original fitted wrist IK position relative
            # to the object for every source frame.  Freezing only the first
            # element made stage 5 use a different (often vertically shifted)
            # target than stages 2--4.  Re-express the matching frame in the
            # live proxy basis before fitting the prop and applying residual IK.
            live_rotation = tuple(
                rotation[axis] for axis in ("Roll", "Pitch", "Yaw")
            )
            framewise_anchors = _framewise_wrist_contact_anchors(
                plan, interaction, frame, live_rotation,
                float(task.get("object_yaw_offset_degrees", 0.0)),
            )
            if framewise_anchors is not None:
                for side in ("left", "right"):
                    if contact_surfaces is not None:
                        contact_surfaces[side].update(framewise_anchors[side])
                left_contact_local = framewise_anchors["left"]["point_local"]
                right_contact_local = framewise_anchors["right"]["point_local"]
                task["navigation_runtime_contact_local"] = framewise_anchors
                if interaction.transform_offline_contact_local_basis:
                    aligned = _align_object_rotation_to_contact_pair(
                        tuple(rotation[axis] for axis in (
                            "Roll", "Pitch", "Yaw",
                        )),
                        tuple(left_contact_local), tuple(right_contact_local),
                        tuple(left_wrist[axis] for axis in "XYZ"),
                        tuple(right_wrist[axis] for axis in "XYZ"),
                    )
                    rotation = dict(zip(("Roll", "Pitch", "Yaw"), aligned))
        if (task.get("navigation_has_measured_surface_anchors", False)
                and actor_relative_offset is None):
            body_origin_track = getattr(
                plan, "body_frame_origin_locations_cm", (),
            )
            source_pelvis = (
                body_origin_track[frame] if body_origin_track
                else plan.pelvis_locations_cm[frame]
            )
            body_origin_bones = tuple(interaction.body_frame_origin_bones)
            if body_origin_bones:
                origin_samples = [
                    _vector(mesh.GetSocketLocation(InSocketName=bone))
                    for bone in body_origin_bones
                ]
                live_pelvis = tuple(
                    sum(sample[axis] for sample in origin_samples)
                    / len(origin_samples) for axis in "XYZ"
                )
            else:
                pelvis_value = _vector(mesh.GetSocketLocation(
                    InSocketName=interaction.pelvis_bone,
                ))
                live_pelvis = tuple(pelvis_value[axis] for axis in "XYZ")
            desired, _ = _map_object_through_body_grip(
                object_source, tuple(source_pelvis),
                tuple(left_source), tuple(right_source),
                live_pelvis, live_palms["left"], live_palms["right"],
            )
        if (left_contact_local is not None
                and right_contact_local is not None
                and (actor_relative_offset is None or task.get(
                    "navigation_has_measured_surface_anchors", False))):
            # Translation follows the midpoint of the frozen object-local
            # contacts, including measured anchors. Rotation remains governed
            # by the locked authored policy above, so this closes overlay drift
            # without reconstructing a spin-prone wrist frame.
            desired = _object_location_from_fixed_contacts(
                tuple(left_contact_local), tuple(right_contact_local),
                tuple(left_wrist[axis] for axis in "XYZ"),
                tuple(right_wrist[axis] for axis in "XYZ"),
                tuple(rotation[axis] for axis in ("Roll", "Pitch", "Yaw")),
            )
        bounds = task["target"].local_bounds_size_cm
        coupled_pose = self._solve_hoi_nav_box_transport(
            humanoid, task, live_palms, {"left": left_wrist, "right": right_wrist})
        if coupled_pose is not None:
            desired, rotation = coupled_pose
        elif (contact_surfaces is not None and bounds is not None
                and not task.get(
                    "navigation_has_measured_surface_anchors", False)):
            # Use the currently nearest finite faces to translate the box into
            # reach.  These projection faces are deliberately not installed as
            # IK faces: switching IK normals at a box edge destabilizes the arm.
            projection_surfaces = contact_surfaces
            desired = _project_object_to_reachable_hand_surfaces(
                tuple(desired),
                tuple(rotation[axis] for axis in ("Roll", "Pitch", "Yaw")),
                tuple(left_wrist[axis] for axis in "XYZ"),
                tuple(right_wrist[axis] for axis in "XYZ"),
                projection_surfaces,
                float(task["interaction"].contact_surface_clearance_cm),
            )
        target_actor.K2_SetActorLocation(
            NewLocation=dict(zip("XYZ", desired)),
            bSweep=False, bTeleport=True,
        )
        target_actor.K2_SetActorRotation(
            NewRotation=rotation,
            bTeleportPhysics=True,
        )
        if (task.get("navigation_hand_contact_ik", False)
                and contact_surfaces is not None
                and all(
                    "palm_contact_local" in contact_surfaces.get(side, {})
                    for side in ("left", "right")
                )):
            # Refresh the surface constraint after the final object transform.
            # Reusing only the old local face makes the arm solve one frame
            # behind the teleported object and produces visible contact pops.
            if bounds is not None:
                final_world = dict(zip("XYZ", desired))
                final_rotation = tuple(
                    rotation[axis] for axis in ("Roll", "Pitch", "Yaw")
                )
                def contact_world(local_contact: tuple[float, float, float]):
                    offset = _rotate_ue_vector(local_contact, final_rotation)
                    return {
                        axis: final_world[axis] + offset[index]
                        for index, axis in enumerate("XYZ")
                    }

                def surface_world(side: str, key: str):
                    local_key = "point_local" if key == "point" else "normal_local"
                    value = _rotate_ue_vector(
                        tuple(contact_surfaces[side][local_key]), final_rotation,
                    )
                    if key == "normal":
                        return dict(zip("XYZ", value))
                    return {
                        axis: final_world[axis] + value[index]
                        for index, axis in enumerate("XYZ")
                    }

                def install_contact_ik() -> bool:
                    def wrist_target(side: str, wrist: dict[str, float]):
                        palm_target = contact_world(tuple(
                            contact_surfaces[side]["palm_contact_local"]
                        ))
                        return {
                            axis: palm_target[axis] + wrist[axis]
                            - live_palms[side][index]
                            for index, axis in enumerate("XYZ")
                        }

                    if task.get("navigation_framewise_wrist_anchors", False):
                        return self.set_navigation_hand_contact_ik(
                            humanoid, target_actor,
                            contact_world(tuple(
                                contact_surfaces["left"]["point_local"])),
                            contact_world(tuple(
                                contact_surfaces["right"]["point_local"])),
                            alpha=1.0,
                        )
                    return self.set_navigation_hand_surface_contact_ik(
                        humanoid, target_actor,
                        wrist_target("left", left_wrist),
                        wrist_target("right", right_wrist),
                        surface_world("left", "point"),
                        surface_world("left", "normal"),
                        surface_world("right", "point"),
                        surface_world("right", "normal"),
                        surface_clearance_cm=float(
                            task["interaction"].contact_surface_clearance_cm
                        ),
                        alpha=1.0,
                    )

                if install_contact_ik() and coupled_pose is None and not task.get(
                        "navigation_has_measured_surface_anchors", False):
                    # The forced refresh above can move a reach-limited wrist.
                    # One bounded projection iteration against that evaluated
                    # pose removes the residual without stretching the arm.
                    left_evaluated = _vector(mesh.GetSocketLocation(
                        InSocketName=interaction.left_wrist_bone))
                    right_evaluated = _vector(mesh.GetSocketLocation(
                        InSocketName=interaction.right_wrist_bone))
                    refined = _project_object_to_reachable_hand_surfaces(
                        tuple(final_world[axis] for axis in "XYZ"),
                        final_rotation,
                        tuple(left_evaluated[axis] for axis in "XYZ"),
                        tuple(right_evaluated[axis] for axis in "XYZ"),
                        contact_surfaces,
                        float(task["interaction"].contact_surface_clearance_cm),
                    )
                    if any(
                        abs(refined[index] - final_world[axis]) > 1e-4
                        for index, axis in enumerate("XYZ")
                    ):
                        final_world.update(dict(zip("XYZ", refined)))
                        desired = refined
                        target_actor.K2_SetActorLocation(
                            NewLocation=final_world,
                            bSweep=False, bTeleport=True,
                        )
                        install_contact_ik()
            else:
                # The object remains driven by the authored rigid trajectory.
                self.set_navigation_hand_contact_ik_alpha(humanoid, 1.0)
        task["last_frame"] = frame

    def _set_hoi_nav_place_object_frame(
        self, humanoid: Humanoid, task: dict[str, Any], frame: int,
        animation_time_seconds: float,
    ) -> None:
        """Reconstruct the authored box offset in the live two-hand grip frame."""
        if "place" in task.get("authored_box_support", {}):
            self._set_supported_place_frame(humanoid, task, frame, animation_time_seconds)
            return
        plan = task["plan"]
        replay = task["interaction"].offline_contact_object_replay
        if (replay != "fragmented"
                and self._set_offline_contact_object_frame(humanoid, task, frame)):
            return
        if replay == "fragmented":
            if not task["interaction"].extend_place_contact_until_support:
                # Without contact extension the fitted offline trajectory is
                # still the requested place driver.
                if not self._set_offline_contact_object_frame(
                        humanoid, task, frame):
                    self._set_original_object_frame(
                        humanoid, task, frame, allow_offline_contact=False,
                    )
                return

            # HiPHI's measured contact labels can end a few frames before the
            # prop actually reaches its support surface.  Replaying that gap
            # verbatim makes the box visibly descend on its own while the hands
            # are still performing the put-down.  Keep the calibrated navigation
            # contacts rigid until the source prop has reached its terminal
            # support height, then leave the prop at that supported transform
            # while the authored hands withdraw.  Do not replay the offline
            # object transform before this solve: doing so overwrites the
            # calibrated carry rotation on every place frame.  The subsequent
            # fixed-contact solve would then interpret the same local grasp in
            # a suddenly rotated object frame, producing the observed 81-degree
            # rotation and 27-cm translation jump at the hand-off.
            support_frame = int(task.get("place_support_frame", frame))
            supported = task.get("place_supported_object_transform")
            target_actor = task["target_actor"]
            if frame > support_frame and supported is not None:
                target_actor.K2_SetActorLocation(
                    NewLocation=supported["location"],
                    bSweep=False, bTeleport=True,
                )
                target_actor.K2_SetActorRotation(
                    NewRotation=supported["rotation"],
                    bTeleportPhysics=True,
                )
                task["last_frame"] = frame
                return

            left_contact_local = task.get("left_contact_local")
            right_contact_local = task.get("right_contact_local")
            if (left_contact_local is not None
                    and right_contact_local is not None
                    and frame <= support_frame):
                mesh = task["humanoid_mesh"]
                interaction = task["interaction"]
                left_wrist = _vector(mesh.GetSocketLocation(
                    InSocketName=interaction.left_wrist_bone))
                right_wrist = _vector(mesh.GetSocketLocation(
                    InSocketName=interaction.right_wrist_bone))
                live_contact_drivers = {}
                for side, wrist, palm_bones in (
                    ("left", left_wrist, interaction.left_palm_bones),
                    ("right", right_wrist, interaction.right_palm_bones),
                ):
                    samples = [
                        _vector(mesh.GetSocketLocation(InSocketName=bone))
                        for bone in palm_bones
                    ]
                    live_contact_drivers[side] = (
                        tuple(wrist[axis] for axis in "XYZ")
                        if not samples else
                        tuple(sum(sample[axis] for sample in samples)
                              / len(samples) for axis in "XYZ")
                    )
                axes_in_grip = task.get("place_object_axes_in_grip")
                if axes_in_grip is not None:
                    _, live_basis, _ = _grip_basis(
                        tuple(left_wrist[axis] for axis in "XYZ"),
                        tuple(right_wrist[axis] for axis in "XYZ"),
                    )
                    rotation_tuple = _object_rotation_from_grip(
                        axes_in_grip, live_basis,
                    )
                    target_actor.K2_SetActorRotation(
                        NewRotation=dict(zip(
                            ("Roll", "Pitch", "Yaw"), rotation_tuple,
                        )),
                        bTeleportPhysics=True,
                    )
                else:
                    rotation_value = target_actor.K2_GetActorRotation()
                    rotation_tuple = tuple(
                        float(_field(rotation_value, axis, 0.0))
                        for axis in ("Roll", "Pitch", "Yaw")
                    )
                # The place hand-off calibrated these two points in the live
                # object's local frame. Keep them rigid until support. Replacing
                # them every frame with source wrist offsets makes the contact
                # points crawl across the box and, after an upper-body frame
                # calibration, can swap a correct two-hand grasp for a large
                # one-sided offset. The authored wrists still drive the object;
                # only their attachment points remain material coordinates.
                desired = _object_location_from_fixed_contacts(
                    tuple(left_contact_local), tuple(right_contact_local),
                    live_contact_drivers["left"],
                    live_contact_drivers["right"],
                    rotation_tuple,
                )
                if task.get("navigation_anatomical_grip") is not None:
                    handoff = task.get("place_box_handoff")
                    if handoff is None:
                        current = _vector(target_actor.K2_GetActorLocation())
                        residual = tuple(current[axis] - desired[i]
                                         for i, axis in enumerate("XYZ"))
                        duration = min(task["place_transition_seconds"],
                                       support_frame / plan.fps - animation_time_seconds)
                        handoff = task["place_box_handoff"] = (
                            residual, animation_time_seconds, duration)
                    residual, start, duration = handoff
                    elapsed = animation_time_seconds - start
                    alpha = min(1.0, max(0.0, elapsed / duration)) if duration > 0.0 else 1.0
                    blend = alpha * alpha * (3.0 - 2.0 * alpha)
                    desired = tuple(value + (1.0 - blend) * delta
                                    for value, delta in zip(desired, residual))
                target_actor.K2_SetActorLocation(
                    NewLocation=dict(zip("XYZ", desired)),
                    bSweep=False, bTeleport=True,
                )
                if frame >= support_frame:
                    task["place_supported_object_transform"] = {
                        "location": dict(zip("XYZ", desired)),
                        "rotation": {
                            axis: rotation_tuple[index]
                            for index, axis in enumerate(("Roll", "Pitch", "Yaw"))
                        },
                    }
                task["last_frame"] = frame
            return
        plan = task["plan"]
        frame = max(0, min(int(frame), plan.frame_count - 1))
        object_source = _source_proxy_center(
            plan, frame,
            task["interaction"].original_object_local_center_cm,
        )
        left_source = plan.left_hand_locations_cm[frame]
        right_source = plan.right_hand_locations_cm[frame]
        mesh = task["humanoid_mesh"]
        interaction = task["interaction"]
        left_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.left_wrist_bone))
        right_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.right_wrist_bone))
        desired, live_basis = _two_hand_object_location(
            object_source, left_source, right_source,
            tuple(left_wrist[axis] for axis in "XYZ"),
            tuple(right_wrist[axis] for axis in "XYZ"),
            task.get("place_grip_residual_local", (0.0, 0.0, 0.0)),
        )
        # A contact-stage offline solve already defines the target skeleton's
        # grasp. For the HiPHI pipeline this is the optimized SMPL-X motion.
        # Reconstructing the place suffix from the source SMPL-X hands can move
        # the prop tens of centimetres at the animation-owner hand-off.  Keep
        # the calibrated target-skeleton contacts rigid through the place
        # suffix; this uses the same invariant as the navigation phase and
        # leaves the offline animation, rather than runtime IK, in control.
        if not task.get("navigation_hand_contact_ik", False):
            axes_in_grip = task.get("navigation_object_axes_in_grip")
            left_contact_local = task.get("left_contact_local")
            right_contact_local = task.get("right_contact_local")
            if (axes_in_grip is not None
                    and left_contact_local is not None
                    and right_contact_local is not None):
                target_actor = task["target_actor"]
                live_rotation = target_actor.K2_GetActorRotation()
                roll, pitch, yaw = (
                    float(_field(live_rotation, axis, 0.0))
                    for axis in ("Roll", "Pitch", "Yaw")
                )
                rotation = {"Roll": roll, "Pitch": pitch, "Yaw": yaw}
                desired = _object_location_from_fixed_contacts(
                    tuple(left_contact_local), tuple(right_contact_local),
                    tuple(left_wrist[axis] for axis in "XYZ"),
                    tuple(right_wrist[axis] for axis in "XYZ"),
                    (roll, pitch, yaw),
                )
                target_actor.K2_SetActorLocation(
                    NewLocation=dict(zip("XYZ", desired)),
                    bSweep=False, bTeleport=True,
                )
                target_actor.K2_SetActorRotation(
                    NewRotation=rotation, bTeleportPhysics=True,
                )
                task["last_frame"] = frame
                return
        actor = self._get_humanoid_handle(humanoid)
        yaw_degrees = float(_field(actor.K2_GetActorRotation(), "yaw", 0.0))
        location = dict(zip("XYZ", desired))
        target_actor = task["target_actor"]
        target_actor.K2_SetActorLocation(
            NewLocation=location, bSweep=False, bTeleport=True,
        )
        source_rotation = plan.object_rotations_degrees[frame]
        source_rotation0 = task["place_source_object_rotation"]
        start_rotation = task["place_object_rotation_start"]
        rotation = {}
        for axis, target_value, source_value0 in zip(
            ("Roll", "Pitch", "Yaw"), source_rotation, source_rotation0,
        ):
            start_value = start_rotation[axis]
            delta = (target_value - source_value0 + 180.0) % 360.0 - 180.0
            rotation[axis] = start_value + delta
        actor_yaw0 = float(task["place_actor_yaw"])
        rotation["Yaw"] += (yaw_degrees - actor_yaw0 + 180.0) % 360.0 - 180.0
        target_actor.K2_SetActorRotation(
            NewRotation=rotation, bTeleportPhysics=True,
        )
        task["last_frame"] = frame

    def _start_hoi_nav_navigation(
        self, humanoid: Humanoid, interaction: HoiNavInteraction,
        target: InteractionTarget,
    ) -> InteractionStatus:
        plan = interaction.original_motion()
        source_facing = plan.source_facing_yaws_degrees
        motion = interaction.split_motion()
        interaction.validate_original_asset(plan)
        carry_start, carry_end = interaction.navigation_phase_times(plan, motion)
        configured = self._get_animation_library().ConfigureAnimationAssets(
            Humanoid=self._get_humanoid_handle(humanoid),
            AnimationAssets={
                **getattr(humanoid.config, "animation_assets", {}),
                interaction.original_action_name: interaction.original_animation_asset,
            },
            as_dict=True,
        )
        if str(_field(configured, "state", "Success")).lower() == "failed":
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="lift",
                target_name=target.name,
                error=str(_field(configured, "error", "Could not configure HoiNav clip")),
            )
        actor = self._get_humanoid_handle(humanoid)
        mesh = self.game.unreal_service.get_component_by_class(
            actor=actor, uclass="USkeletalMeshComponent"
        )
        support_bones = (
            interaction.left_ankle_bone, interaction.right_ankle_bone,
        )
        missing_support_bones = tuple(
            bone for bone in support_bones
            if int(mesh.GetBoneIndex(BoneName=bone)) == -1
        )
        if missing_support_bones:
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="lift",
                target_name=target.name,
                error=("HoiNav initial-pose grounding bones are missing: "
                       + ", ".join(missing_support_bones)),
            )
        # The scene/spawn path has already established a correct support
        # height. Preserve that height across the pose-owner swap instead of
        # letting the authored pelvis compensation leave the first pose in the
        # air. The camera has not started yet, so this setup correction is not
        # part of the visible timeline.
        support_z_before = min(
            _vector(mesh.GetSocketLocation(InSocketName=bone))["Z"]
            for bone in support_bones
        )
        pelvis_height_cm = 0.0
        if int(mesh.GetBoneIndex(BoneName=interaction.pelvis_bone)) != -1:
            pelvis_z = _vector(mesh.GetSocketLocation(InSocketName=interaction.pelvis_bone))["Z"]
            pelvis_height_cm = max(0.0, pelvis_z - support_z_before)
        animation_library = self._get_animation_library()
        restore_transition = interaction.resolved_transition_seconds(
            humanoid.config.anim_transition)
        transition_status = animation_library.ConfigureAnimationTransition(
            Humanoid=actor, TransitionSeconds=0.0, as_dict=True,
        )
        if str(_field(transition_status, "state", "Success")).lower() == "failed":
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="lift",
                target_name=target.name,
                error=str(_field(
                    transition_status, "error",
                    "Could not disable the HoiNav entry transition",
                )),
            )
        try:
            animation = self.schedule_animations(humanoid, (AnimationRequest(
                action=interaction.original_action_name,
                count=1,
                # All HoiNav playback modes begin at the authored lift frame.
                # Negative values used to mean "default start" in the old
                # AnimAction path, but AnimationRequest now validates this as
                # a finite non-negative time and rejects -1 before the UE
                # surface-contact solve can be configured.
                start_position_seconds=0.0,
                # Stop on the authored lift/carry boundary without letting
                # AnimAction restore its saved AnimBP. NavigateTo snapshots
                # this held HiPHI pose and replaces the animation owner in the
                # same status update.
                pause_after_seconds=carry_start,
                root_motion_mode="force_origin",
                anatomical_facing_yaw_degrees=source_facing[0] if source_facing else None,
            ),))
        finally:
            restored = animation_library.ConfigureAnimationTransition(
                Humanoid=actor,
                TransitionSeconds=restore_transition,
                as_dict=True,
            )
        if animation.state == "Failed":
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="lift",
                target_name=target.name, error=animation.error,
            )
        if str(_field(restored, "state", "Success")).lower() == "failed":
            self.stop_animation(humanoid)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="lift",
                target_name=target.name,
                error=str(_field(
                    restored, "error",
                    "Could not restore the humanoid animation transition",
                )),
            )
        support_z_authored = min(
            _vector(mesh.GetSocketLocation(InSocketName=bone))["Z"]
            for bone in support_bones
        )
        grounding_correction_cm = support_z_before - support_z_authored
        # An imported clip can use the pelvis as its origin. Bound that change
        # by the actual entry pose's pelvis-to-support distance.
        grounding_limit_cm = max(
            float(interaction.max_initial_grounding_correction_cm),
            pelvis_height_cm,
        )
        if abs(grounding_correction_cm) > grounding_limit_cm:
            self.stop_animation(humanoid)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="lift",
                target_name=target.name,
                error=("HoiNav authored frame-zero grounding requires an "
                       f"implausible {grounding_correction_cm:.1f} cm correction "
                       f"(limit {grounding_limit_cm:.1f} cm)"),
            )
        mesh_location = _vector(mesh.K2_GetComponentLocation())
        mesh_location["Z"] += grounding_correction_cm
        mesh.K2_SetWorldLocation(
            NewLocation=mesh_location, bSweep=False, bTeleport=True,
        )
        # Capture the object anchor only after frame zero is evaluated and its
        # support height is corrected. This makes the returned interaction
        # state capture-ready: the humanoid pose and prop share one final live
        # pelvis frame before any camera begins recording.
        anchor = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.pelvis_bone))
        task = {
            "interaction": interaction, "target": target,
            "phase": "lift", "plan": plan, "motion": motion,
            "carry_start_seconds": carry_start,
            "carry_end_seconds": carry_end,
            "target_actor": self._get_interaction_target_handle(target),
            "humanoid_mesh": mesh,
            "anchor_initialized": True,
            "initial_support_z_cm": support_z_before,
            "initial_grounding_correction_cm": grounding_correction_cm,
            "grip_frame": motion.loop.start - plan.start,
            "source_facing_yaws_degrees": source_facing,
            "last_frame": 0,
            "object_yaw_offset_degrees": _box_proxy_yaw_offset(
                plan, motion.loop.start - plan.start,
                target.local_bounds_size_cm,
                interaction.original_object_local_center_cm,
            ),
        }
        # An offline contact solve seeds the grasp. Once navigation changes
        # the body trajectory, keep the baked fingers and solve the wrists
        # against the new rigid box pose for actors with known box bounds.
        (task["use_rigid_body_grip_solver"],
         task["navigation_hand_contact_ik"],
         task["runtime_finger_grip"]) = (
            interaction.resolved_runtime_contact_policy(plan)
        )
        if source_facing and target.local_bounds_size_cm is not None:
            task["navigation_hand_contact_ik"] = interaction.navigation_hand_contact_ik
        task["anchor"] = anchor
        self._set_original_object_frame(humanoid, task, 0)
        self._init_supported_pickup(humanoid, task)
        if "authored_box_support" in task:
            self._set_supported_pickup_frame(humanoid, task, 0, 0.0)
        self._task_interactions[humanoid] = task
        self._hoi_nav_interactions[humanoid] = interaction
        return InteractionStatus(
            state="Active", kind=interaction.kind, phase="lift",
            target_name=target.name, animation_time_seconds=0.0,
        )

    def _begin_hoi_nav_travel(
        self, humanoid: Humanoid, task: dict[str, Any],
    ) -> InteractionStatus:
        interaction, target, motion = (
            task["interaction"], task["target"], task["motion"]
        )
        actor = self._get_humanoid_handle(humanoid)
        mesh = task["humanoid_mesh"]
        target_actor = task["target_actor"]
        actor_yaw = float(_field(actor.K2_GetActorRotation(), "yaw", 0.0))
        left_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.left_wrist_bone))
        right_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.right_wrist_bone))
        object_world = _vector(target_actor.K2_GetActorLocation())
        object_rotation_value = target_actor.K2_GetActorRotation()
        object_rotation = {
            axis: float(_field(object_rotation_value, axis, 0.0))
            for axis in ("Roll", "Pitch", "Yaw")
        }
        source_frame0 = motion.loop.start - task["plan"].start
        plan = task["plan"]
        source_facing = task.get("source_facing_yaws_degrees", ())
        if (source_facing and target.local_bounds_size_cm is not None
                and task.get("navigation_hand_contact_ik", False)):
            yaw = source_facing[source_frame0]
            center = _source_proxy_center(
                plan, source_frame0, interaction.original_object_local_center_cm)
            offset = tuple(center[i] - plan.pelvis_locations_cm[source_frame0][i] for i in range(3))
            roll, pitch, object_yaw = plan.object_rotations_degrees[source_frame0]
            task["navigation_anatomical_grip"] = (
                _inverse_rotate_ue_vector(offset, (0.0, 0.0, yaw)),
                (roll, pitch, object_yaw + float(task["object_yaw_offset_degrees"]) - yaw),
            )
        # Lift and carry are contiguous ranges of the same optimized clip.
        # Preserve the exact terminal lift object transform across the owner
        # hand-off. Reconstructing it from the newly evaluated navigation
        # wrists/pelvis shifts a correct prop into the torso before IK runs.
        _, live_basis, _ = _grip_basis(
            tuple(left_wrist[axis] for axis in "XYZ"),
            tuple(right_wrist[axis] for axis in "XYZ"),
        )
        task["navigation_grip_residual_local"] = (0.0, 0.0, 0.0)
        task["navigation_object_rotation"] = {
            axis: object_rotation[axis]
            for axis in ("Roll", "Pitch", "Yaw")
        }
        # Calibrate the rigid prop-to-body-grip transform once at the stable
        # lift -> navigation hand-off. From here on the evaluated pelvis and
        # palms drive this same transform. Re-deriving it from every source
        # frame leaks source contact drift into the UE prop and makes a box
        # visibly wobble even though the hands retain one grasp.
        live_palm_centers = {}
        for side, wrist, palm_bones in (
            ("left", left_wrist, interaction.left_palm_bones),
            ("right", right_wrist, interaction.right_palm_bones),
        ):
            palm_samples = [
                _vector(mesh.GetSocketLocation(InSocketName=bone))
                for bone in palm_bones
            ]
            live_palm_centers[side] = (
                tuple(wrist[axis] for axis in "XYZ") if not palm_samples else
                tuple(sum(sample[axis] for sample in palm_samples)
                      / len(palm_samples) for axis in "XYZ")
            )
        body_origin_bones = tuple(interaction.body_frame_origin_bones)
        if body_origin_bones:
            body_origin_samples = [
                _vector(mesh.GetSocketLocation(InSocketName=bone))
                for bone in body_origin_bones
            ]
            live_body_origin = tuple(
                sum(sample[axis] for sample in body_origin_samples)
                / len(body_origin_samples)
                for axis in "XYZ"
            )
        else:
            pelvis_value = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.pelvis_bone,
            ))
            live_body_origin = tuple(pelvis_value[axis] for axis in "XYZ")
        task["navigation_object_axes_in_body_grip"] = _object_axes_in_grip(
            tuple(object_rotation[axis] for axis in ("Roll", "Pitch", "Yaw")),
            _body_grip_basis(
                live_body_origin,
                live_palm_centers["left"], live_palm_centers["right"],
            ),
        )
        # Keep the calibrated prop orientation as the navigation reference.
        # Rebuilding all three rotation axes from the live wrist pair every
        # tick is ill-conditioned when the wrists nearly align or cross during
        # locomotion; it caused the box to spin by >100 degrees in a single
        # frame. The fixed local hand anchors still make translation
        # hand-driven, while the established yaw/tilt limits preserve the
        # stable carry behavior.
        if interaction.lock_navigation_object_rotation:
            task.pop("navigation_object_axes_in_grip", None)
        else:
            task["navigation_object_axes_in_grip"] = _object_axes_in_grip(
                tuple(task["navigation_object_rotation"][axis]
                      for axis in ("Roll", "Pitch", "Yaw")),
                live_basis,
            )
        task["navigation_source_object_rotation"] = (
            task["plan"].object_rotations_degrees[source_frame0]
        )
        task["navigation_actor_yaw"] = actor_yaw
        actor_location = _vector(actor.K2_GetActorLocation())
        task["navigation_object_actor_offset_local"] = _inverse_rotate_ue_vector(
            tuple(object_world[axis] - actor_location[axis] for axis in "XYZ"),
            (0.0, 0.0, actor_yaw),
        )
        task["navigation_object_actor_rotation_offset"] = {
            "Roll": object_rotation["Roll"],
            "Pitch": object_rotation["Pitch"],
            "Yaw": (
                object_rotation["Yaw"] - actor_yaw + 180.0
            ) % 360.0 - 180.0,
        }
        if (task.get("navigation_anatomical_grip") is not None
                and plan.contact_target_source != "original_smplx_wrist_ik_framewise_object_relative"):
            rotation = tuple(object_rotation[axis] for axis in ("Roll", "Pitch", "Yaw"))
            box_axes = tuple(_rotate_ue_vector(axis, rotation)
                             for axis in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
            pickup = task.get("authored_box_support", {}).get("pickup_grip")
            wrists = {"left": left_wrist, "right": right_wrist}
            offset, carry_rotation = task["navigation_anatomical_grip"]
            if pickup is not None:
                offset = (*offset[:2], _carry_box_height_from_palms(pickup, carry_rotation, offset[2]))
            if pickup is None:
                carry_wrists = {
                    side: _vector(mesh.GetSocketLocation(InSocketName=getattr(interaction, f"{side}_wrist_bone")))
                    for side in wrists
                }
                hands = {}
                for side, wrist in carry_wrists.items():
                    wrist_bone = getattr(interaction, f"{side}_wrist_bone")
                    wrist_world = mesh.GetSocketRotation(InSocketName=wrist_bone)
                    wrist_angles = tuple(float(_field(wrist_world, key, 0.0))
                                         for key in ("Roll", "Pitch", "Yaw"))
                    palm_bones = getattr(interaction, f"{side}_palm_bones")
                    inferred_palm = None
                    if any(bone.casefold() != wrist_bone.casefold() for bone in palm_bones):
                        samples = [_vector(mesh.GetSocketLocation(InSocketName=bone)) for bone in palm_bones]
                        live_palm_centers[side] = tuple(
                            sum(sample[axis] for sample in samples) / len(samples) for axis in "XYZ"
                        )
                    else:
                        palm_world = self._get_navigation_library().MeasureCarryPalmCenter(
                            Humanoid=actor, WristBone=wrist_bone, bLeft=(side == "left"),
                        )
                        live_palm_centers[side] = tuple(_vector(palm_world).values())
                        inferred_palm = _inverse_rotate_ue_vector(
                            tuple(value - wrist[axis]
                                  for axis, value in zip("XYZ", live_palm_centers[side])),
                            wrist_angles,
                        )
                    hands[side] = wrist_angles, inferred_palm
                surfaces = _box_hand_contact_surfaces(
                    *(dict(zip("XYZ", live_palm_centers[side])) for side in ("left", "right")),
                    object_world, rotation, target.local_bounds_size_cm,
                )
            root_to_pelvis = _inverse_rotate_ue_vector(
                tuple(value - actor_location[axis] for value, axis in zip(live_body_origin, "XYZ")),
                (0.0, 0.0, actor_yaw),
            )
            rigid_grip = {
                "start_time": float(actor.GetGameTimeSinceCreation()),
                "duration": interaction.resolved_transition_seconds(humanoid.config.anim_transition),
                "entry_offset": task["navigation_object_actor_offset_local"],
                "entry_rotation": (rotation[0], rotation[1], rotation[2] - actor_yaw),
                "carry_offset": tuple(root + grip for root, grip in zip(root_to_pelvis, offset)),
                "carry_rotation": carry_rotation,
                "reference_pelvis_offset": root_to_pelvis,
                "reference_pelvis_height": root_to_pelvis[2],
            }
            source_rows = []
            for source_frame in range(source_frame0, min(motion.loop.end - plan.start, plan.frame_count)):
                forward = source_facing[source_frame]
                center = _source_proxy_center(plan, source_frame, interaction.original_object_local_center_cm)
                pelvis = plan.pelvis_locations_cm[source_frame]
                local = _inverse_rotate_ue_vector(tuple(c - p for c, p in zip(center, pelvis)),
                                                  (0.0, 0.0, forward))
                roll, pitch, yaw = plan.object_rotations_degrees[source_frame]
                source_rows.append((*local, roll, pitch, yaw - forward, pelvis[2], center[2]))
            if source_rows:
                residuals = periodic_carry_residuals(source_rows)
                rigid_grip["authored_residuals"] = residuals
                pelvis_heights = [row[6] for row in residuals]
                rigid_grip["authored_pelvis_height_range"] = max(pelvis_heights) - min(pelvis_heights)
            if pickup is not None:
                rigid_grip["fixed_palm_anchors"] = True
                rigid_grip["entry_center"] = tuple(object_world[axis] for axis in "XYZ")
                for side, hand in pickup.items():
                    # Carry the acquired palmar pose through navigation in the
                    # same object basis used to fit it while reaching down.
                    rigid_grip[side] = dict(hand)
            else:
                for side, wrist in carry_wrists.items():
                    wrist_angles, inferred_palm = hands[side]
                    wrist_rotation = _object_rotation_from_grip(
                        _object_axes_in_grip(wrist_angles, box_axes),
                        ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),
                    )
                    item = surfaces[side]
                    palm_anchor = tuple(
                        point + float(interaction.contact_surface_clearance_cm) * normal
                        for point, normal in zip(item["point_local"], item["normal_local"])
                    )
                    palm_offset_world = tuple(value - wrist[axis]
                                              for value, axis in zip(live_palm_centers[side], "XYZ"))
                    wrist_from_palm = _inverse_rotate_ue_vector(
                        tuple(-offset for offset in palm_offset_world), rotation,
                    )
                    rigid_grip[side] = {
                        "wrist_at_pickup": _inverse_rotate_ue_vector(
                            tuple(wrists[side][axis] - object_world[axis] for axis in "XYZ"), rotation),
                        "wrist_on_box": tuple(p + w for p, w in zip(palm_anchor, wrist_from_palm)),
                        "wrist_rotation": dict(zip(("Roll", "Pitch", "Yaw"), wrist_rotation)),
                        "face_axis": item["axis_index"],
                        "wrist_from_palm": wrist_from_palm,
                        "palm_offset_in_wrist_cm": inferred_palm,
                        "authored_palm_in_wrist_cm": _inverse_rotate_ue_vector(palm_offset_world, wrist_angles),
                    }
            task["rigid_carry_grip"] = rigid_grip
        destination = {
            axis: float(value) for axis, value in zip("XYZ", interaction.destination)
        }
        direction = motion.travel_direction
        walk_options = {}
        if direction in {"left", "right"}:
            walk_options["walk_action"] = f"walk_{direction}"
        if interaction.walk_animation_asset:
            walk_options["walk_animation_asset"] = interaction.walk_animation_asset
        navigation = self.navigate_to(
            humanoid, destination,
            speed=interaction.navigation_speed,
            acceptance_radius=interaction.navigation_acceptance_radius,
            move_backward=motion.move_backward,
            **walk_options,
        )
        if navigation.state in {"Failed", "Cancelled"}:
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="navigate",
                target_name=target.name, error=navigation.error,
                navigation_state=navigation.state,
            )
        play_rate = max(
            interaction.navigation_min_upper_body_play_rate,
            min(interaction.navigation_max_upper_body_play_rate,
                interaction.navigation_speed / motion.reference_speed_cm_per_second),
        )
        overlay_span = task["carry_end_seconds"] - task["carry_start_seconds"]
        loop_blend = min(
            interaction.resolved_transition_seconds(humanoid.config.anim_transition),
            overlay_span * 0.5,
        )
        task["overlay_loop_blend_seconds"] = loop_blend
        fixed_grasp = task.get("rigid_carry_grip", {}).get("fixed_palm_anchors", False)
        overlay_ok = self.set_navigation_upper_body_overlay(
            humanoid,
            interaction.original_animation_asset,
            start_time_seconds=task["carry_start_seconds"],
            end_time_seconds=task["carry_end_seconds"],
            play_rate=play_rate,
            # Fixed contacts own the hands through the transition, so the
            # shoulder pose can fade in with the rest of the gait.
            blend_in_seconds=loop_blend if fixed_grasp else 0.0,
            loop_blend_seconds=loop_blend,
            upper_body_root=interaction.navigation_upper_body_root,
        )
        if not overlay_ok:
            self.cancel_navigation(humanoid)
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="navigate",
                target_name=target.name,
                error="Could not configure navigation upper-body overlay",
            )
        task["phase"] = "navigate"
        task["initial_remaining_distance_cm"] = navigation.remaining_distance
        task["travelled_distance_cm"] = 0.0
        task["overlay_play_rate"] = play_rate
        task["travel_direction"] = motion.travel_direction
        if task.get("rigid_carry_grip") is not None:
            if not self._set_rigid_carry_box_frame(humanoid, task, source_frame0):
                self.cancel_navigation(humanoid)
                self._task_interactions.pop(humanoid, None)
                self._hoi_nav_interactions.pop(humanoid, None)
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, phase="navigate",
                    target_name=target.name, error="Could not configure rigid carry grasp",
                )
            return InteractionStatus(
                state="Active", kind=interaction.kind, phase="navigate",
                target_name=target.name, navigation_state=navigation.state,
                navigation_remaining_distance_cm=navigation.remaining_distance,
                route_points=navigation.route_points, navmesh_samples=navigation.navmesh_samples,
            )
        if task.get("navigation_hand_contact_ik", False):
            # Surface IK needs its target installed immediately.  A pure
            # authored-upper-body carry must wait until the overlay has been
            # evaluated once: reconstructing from the still-visible terminal
            # lift wrists here moves the prop to a false carry pose, then moves
            # it back on the following tick.
            self._set_hoi_nav_navigation_object_frame(
                humanoid, task, motion.loop.start - task["plan"].start,
            )
        # Calibrate the contacts in the already aligned live entry pose.  The
        # HiPHI object's local axes are not the UE proxy box's local axes, so a
        # source-local point cannot be copied directly.  The reflected API
        # stores these world wrist positions in the UE object's local frame;
        # from this point onward they are rigid contacts on that object.
        left_contact = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.left_wrist_bone))
        right_contact = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.right_wrist_bone))
        live_object = _vector(target_actor.K2_GetActorLocation())
        live_rotation_value = target_actor.K2_GetActorRotation()
        live_rotation = tuple(
            float(_field(live_rotation_value, axis, 0.0))
            for axis in ("Roll", "Pitch", "Yaw")
        )
        task["left_contact_local"] = _inverse_rotate_ue_vector(
            tuple(left_contact[axis] - live_object[axis] for axis in "XYZ"),
            live_rotation,
        )
        task["right_contact_local"] = _inverse_rotate_ue_vector(
            tuple(right_contact[axis] - live_object[axis] for axis in "XYZ"),
            live_rotation,
        )
        surface = None
        wrist_anchor_targets = False
        bounds = target.local_bounds_size_cm
        plan = task["plan"]
        left_points = getattr(plan, "left_contact_points_local_cm", ())
        right_points = getattr(plan, "right_contact_points_local_cm", ())
        left_normals = getattr(plan, "left_contact_normals_local", ())
        right_normals = getattr(plan, "right_contact_normals_local", ())
        has_measured_anchors = all(
            source_frame0 < len(values)
            for values in (left_points, right_points, left_normals, right_normals)
        )
        if has_measured_anchors:
            task["navigation_has_measured_surface_anchors"] = True
            source_rotation = plan.object_rotations_degrees[source_frame0]
            source_rotation = (
                source_rotation[0], source_rotation[1],
                source_rotation[2]
                + float(task.get("object_yaw_offset_degrees", 0.0)),
            )
            center_local = tuple(
                float(value)
                for value in interaction.original_object_local_center_cm
            )
            fitted_surfaces = None
            if (task.get("navigation_anatomical_grip") is not None
                    and plan.contact_target_source == "embedded_measured_surface"
                    and source_frame0 < min(len(plan.left_contact_locations_cm),
                                            len(plan.right_contact_locations_cm))):
                # The fitted palm positions and proxy pose share a world
                # basis. Project that fitted grasp onto the proxy before
                # moving it with the new anatomical heading.
                source_center = _source_proxy_center(plan, source_frame0, center_local)
                fitted_surfaces = _box_hand_contact_surfaces(
                    dict(zip("XYZ", plan.left_contact_locations_cm[source_frame0])),
                    dict(zip("XYZ", plan.right_contact_locations_cm[source_frame0])),
                    dict(zip("XYZ", source_center)), source_rotation, bounds,
                )
            surface = {"source": plan.contact_target_source}
            for side, source_point, source_normal in (
                ("left", left_points[source_frame0], left_normals[source_frame0]),
                ("right", right_points[source_frame0], right_normals[source_frame0]),
            ):
                # The centered UE proxy and imported HiPHI object may have
                # different pivots/orientations. Convert once, then freeze.
                if fitted_surfaces is None:
                    point_local, normal_local = _measured_contact_to_live_object_local(
                        tuple(source_point), tuple(source_normal),
                        tuple(source_rotation), tuple(live_rotation), center_local,
                        transform_smplx_local_basis=(
                            interaction.transform_offline_contact_local_basis
                        ),
                    )
                else:
                    fitted = fitted_surfaces[side]
                    point_local, normal_local = fitted["point_local"], fitted["normal_local"]
                point_offset = _rotate_ue_vector(point_local, live_rotation)
                normal_world = _rotate_ue_vector(normal_local, live_rotation)
                axis_index = max(range(3), key=lambda i: abs(normal_local[i]))
                surface[side] = {
                    "axis_index": axis_index,
                    "axis": "XYZ"[axis_index],
                    "sign": -1.0 if normal_local[axis_index] < 0.0 else 1.0,
                    "point_local": point_local,
                    "normal_local": normal_local,
                    "point_world": {
                        axis: live_object[axis] + point_offset[i]
                        for i, axis in enumerate("XYZ")
                    },
                    "normal_world": dict(zip("XYZ", normal_world)),
                }
            def palm_center(bones: tuple[str, ...], fallback):
                if not bones:
                    return tuple(fallback[axis] for axis in "XYZ")
                samples = [
                    _vector(mesh.GetSocketLocation(InSocketName=bone))
                    for bone in bones
                ]
                return tuple(
                    sum(sample[axis] for sample in samples) / len(samples)
                    for axis in "XYZ"
                )

            live_palms = {
                "left": palm_center(interaction.left_palm_bones, left_contact),
                "right": palm_center(interaction.right_palm_bones, right_contact),
            }
            wrist_offsets_local = {
                "left": _inverse_rotate_ue_vector(
                    tuple(left_contact[axis] - live_palms["left"][i]
                          for i, axis in enumerate("XYZ")),
                    live_rotation,
                ),
                "right": _inverse_rotate_ue_vector(
                    tuple(right_contact[axis] - live_palms["right"][i]
                          for i, axis in enumerate("XYZ")),
                    live_rotation,
                ),
            }
            clearance = float(interaction.contact_surface_clearance_cm)
            wrist_anchor_targets = (
                plan.contact_target_source
                == "original_smplx_wrist_ik_framewise_object_relative"
            )
            for side in ("left", "right"):
                item = surface[side]
                item["wrist_offset_local"] = wrist_offsets_local[side]
                item["palm_contact_local"] = (
                    tuple(
                        item["point_local"][i] - wrist_offsets_local[side][i]
                        for i in range(3)
                    )
                    if wrist_anchor_targets else
                    tuple(
                        item["point_local"][i]
                        + clearance * item["normal_local"][i]
                        for i in range(3)
                    )
                )
                item["wrist_clearance_cm"] = clearance + sum(
                    wrist_offsets_local[side][i] * item["normal_local"][i]
                    for i in range(3)
                )
            # The offline contact solve already supplies the authoritative
            # object centre relative to the optimized SMPL-X pelvis/body frame.
            # Do not fit the proxy centre to the currently evaluated UE palms:
            # doing so makes a retarget error redefine the prop pose and can
            # shift the box 20--30 cm into one side of the torso.  Keep the
            # mapped offline object transform fixed and let surface IK move the
            # hands to its invariant measured anchors.
            for side in ("left", "right"):
                item = surface[side]
                point_offset = _rotate_ue_vector(
                    tuple(item["point_local"]), live_rotation,
                )
                normal_world = _rotate_ue_vector(
                    tuple(item["normal_local"]), live_rotation,
                )
                item["point_world"] = {
                    axis: live_object[axis] + point_offset[i]
                    for i, axis in enumerate("XYZ")
                }
                item["normal_world"] = dict(zip("XYZ", normal_world))
        if bounds is not None:
            half_extent = tuple(float(value) * 0.5 for value in bounds)
            if surface is None:
                preferred_normals = None
                palm_normals = getattr(
                    plan, "left_palm_surface_normals_local", (),
                )
                right_palm_normals = getattr(
                    plan, "right_palm_surface_normals_local", (),
                )
                if (source_frame0 < len(palm_normals)
                        and source_frame0 < len(right_palm_normals)):
                    preferred_normals = {
                        "left": tuple(palm_normals[source_frame0]),
                        "right": tuple(right_palm_normals[source_frame0]),
                    }
                surface = _box_hand_contact_surfaces(
                    left_contact, right_contact, live_object, live_rotation, bounds,
                    preferred_normal_local=preferred_normals,
                )
            if task.get("navigation_hand_contact_ik", False):
                def wrist_target(side: str) -> dict[str, float]:
                    if wrist_anchor_targets:
                        return dict(surface[side]["point_world"])
                    normal = surface[side]["normal_world"]
                    point = surface[side]["point_world"]
                    wrist_offset = _rotate_ue_vector(
                        tuple(surface[side].get(
                            "wrist_offset_local", (0.0, 0.0, 0.0),
                        )), live_rotation,
                    )
                    clearance = float(interaction.contact_surface_clearance_cm)
                    return {
                        axis: (point[axis] + clearance * normal[axis]
                               + wrist_offset[i])
                        for i, axis in enumerate("XYZ")
                    }

                if wrist_anchor_targets:
                    # These targets are already the fitted SMPL-X wrist joints,
                    # expressed frame-by-frame in object space.  Surface IK
                    # additionally aligns the wrist rotation to a proxy-box
                    # normal, overwriting the authored forearm/hand twist and
                    # producing the visible corkscrew arms.  Apply positional
                    # residual IK only; the optimized clip owns all rotations.
                    configured = self.set_navigation_hand_contact_ik(
                        humanoid, target_actor,
                        wrist_target("left"), wrist_target("right"), alpha=1.0,
                    )
                else:
                    configured = self.set_navigation_hand_surface_contact_ik(
                        humanoid, target_actor,
                        wrist_target("left"),
                        wrist_target("right"),
                        surface["left"]["point_world"],
                        surface["left"]["normal_world"],
                        surface["right"]["point_world"],
                        surface["right"]["normal_world"],
                        surface_clearance_cm=interaction.contact_surface_clearance_cm,
                        alpha=1.0,
                    )
            else:
                configured = True
        elif task.get("navigation_hand_contact_ik", False):
            configured = self.set_navigation_hand_contact_ik(
                humanoid, target_actor, left_contact, right_contact, alpha=1.0,
            )
        else:
            configured = True
        if not configured:
            self.cancel_navigation(humanoid)
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="navigate",
                target_name=target.name,
                error="Could not configure hand-contact IK",
            )
        # Surface IK above relocates the wrists onto the nearest box contacts
        # and refreshes the evaluated pose. Capture the rigid hand anchors only
        # after that solve, so subsequent object motion is driven by the
        # corrected grasp rather than the pre-correction authored wrists.
        left_contact = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.left_wrist_bone))
        right_contact = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.right_wrist_bone))
        live_object = _vector(target_actor.K2_GetActorLocation())
        live_rotation_value = target_actor.K2_GetActorRotation()
        live_rotation = tuple(
            float(_field(live_rotation_value, axis, 0.0))
            for axis in ("Roll", "Pitch", "Yaw")
        )
        if has_measured_anchors and surface is not None:
            clearance = float(interaction.contact_surface_clearance_cm)
            for side in ("left", "right"):
                task[f"{side}_contact_local"] = (
                    tuple(surface[side]["point_local"])
                    if wrist_anchor_targets else
                    tuple(
                        surface[side]["point_local"][i]
                        + clearance * surface[side]["normal_local"][i]
                        + surface[side].get(
                            "wrist_offset_local", (0.0, 0.0, 0.0),
                        )[i]
                        for i in range(3)
                    )
                )
        else:
            task["left_contact_local"] = _inverse_rotate_ue_vector(
                tuple(left_contact[axis] - live_object[axis] for axis in "XYZ"),
                live_rotation,
            )
            task["right_contact_local"] = _inverse_rotate_ue_vector(
                tuple(right_contact[axis] - live_object[axis] for axis in "XYZ"),
                live_rotation,
            )
        # Do not recalibrate full prop orientation from the post-IK wrist
        # baseline. It is translation-locked by the acquired contacts, while
        # rotation follows the smooth calibrated/source-delta policy above.
        if interaction.lock_navigation_object_rotation:
            task.pop("navigation_object_axes_in_grip", None)
        else:
            object_rotation = task.get("navigation_object_rotation") or {}
            task["navigation_object_axes_in_grip"] = _object_axes_in_grip(
                tuple(object_rotation.get(axis, live_rotation[index])
                      for index, axis in enumerate(("Roll", "Pitch", "Yaw"))),
                live_basis,
            )
        task["navigation_grip_yaw0"] = math.degrees(math.atan2(
            right_contact["Y"] - left_contact["Y"],
            right_contact["X"] - left_contact["X"],
        ))
        task["navigation_framewise_wrist_anchors"] = bool(
            wrist_anchor_targets)
        if surface is not None:
            task["navigation_contact_surface"] = surface
        if bounds is not None:
            # The runtime proxy is centered at its actor origin. The source
            # object's pivot-to-bounds offset has already been applied when
            # placing that proxy and must not be applied again to contact data.
            center_local = (0.0, 0.0, 0.0)
            grip_normals = {
                "left": tuple(surface["left"]["normal_local"]),
                "right": tuple(surface["right"]["normal_local"]),
            }
            finger_bones = tuple(
                f"{side}_{finger}{joint}"
                for side in ("left", "right")
                for finger in ("thumb", "index", "middle", "ring", "pinky")
                for joint in (2, 3)
            )
            finger_grip_supported = all(
                int(mesh.GetBoneIndex(BoneName=bone)) != -1
                for bone in finger_bones
            )
            # The accepted original-wrist package already owns the complete
            # arm and palm contact. Preserve that result and run a strictly
            # distal polish: SetBoxHandGrip may move only finger1/2/3 on each
            # digit, with wrist alignment explicitly disabled. Other contact
            # sources retain the historical palm-alignment behavior.
            if (task.get("runtime_finger_grip", False)
                    and finger_grip_supported
                    and (task.get("navigation_hand_contact_ik", False)
                         or wrist_anchor_targets)):
                if not self.set_box_hand_grip(
                    humanoid, target_actor, center_local, half_extent,
                    grip_normals["left"], grip_normals["right"], alpha=1.0,
                    align_wrist=not wrist_anchor_targets,
                ):
                    self.cancel_navigation(humanoid)
                    self._task_interactions.pop(humanoid, None)
                    self._hoi_nav_interactions.pop(humanoid, None)
                    return InteractionStatus(
                        state="Failed", kind=interaction.kind, phase="navigate",
                        target_name=target.name,
                        error="Could not configure object-surface finger grip",
                    )
            task["navigation_grip_surface_normals_local"] = grip_normals
        actor_location = _vector(actor.K2_GetActorLocation())
        actor_rotation_value = actor.K2_GetActorRotation()
        actor_yaw = float(_field(actor_rotation_value, "yaw", 0.0))
        live_object = _vector(target_actor.K2_GetActorLocation())
        object_rotation_value = target_actor.K2_GetActorRotation()
        object_rotation = {
            axis: float(_field(object_rotation_value, axis, 0.0))
            for axis in ("Roll", "Pitch", "Yaw")
        }
        task["navigation_object_actor_offset_local"] = _inverse_rotate_ue_vector(
            tuple(live_object[axis] - actor_location[axis] for axis in "XYZ"),
            (0.0, 0.0, actor_yaw),
        )
        task["navigation_object_actor_rotation_offset"] = {
            "Roll": object_rotation["Roll"],
            "Pitch": object_rotation["Pitch"],
            "Yaw": (object_rotation["Yaw"] - actor_yaw + 180.0) % 360.0 - 180.0,
        }
        task["navigation_grip_yaw0"] = math.degrees(math.atan2(
            right_contact["Y"] - left_contact["Y"],
            right_contact["X"] - left_contact["X"],
        ))
        task["navigation_grasp_calibrated"] = True
        return InteractionStatus(
            state="Active", kind=interaction.kind, phase="navigate",
            target_name=target.name, navigation_state=navigation.state,
            navigation_remaining_distance_cm=navigation.remaining_distance,
            route_points=navigation.route_points,
            navmesh_samples=navigation.navmesh_samples,
        )

    def _begin_hoi_nav_place(
        self, humanoid: Humanoid, task: dict[str, Any],
    ) -> InteractionStatus:
        interaction, target, plan = task["interaction"], task["target"], task["plan"]
        transition = interaction.resolved_transition_seconds(
            humanoid.config.anim_transition)
        actor = self._get_humanoid_handle(humanoid)
        mesh = task["humanoid_mesh"]
        target_actor = task["target_actor"]
        actor_yaw_degrees = float(_field(actor.K2_GetActorRotation(), "yaw", 0.0))
        actor_yaw = math.radians(actor_yaw_degrees)
        left_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.left_wrist_bone))
        right_wrist = _vector(mesh.GetSocketLocation(
            InSocketName=interaction.right_wrist_bone))
        # Capture support points before CancelNavigation replaces the grounded
        # locomotion owner. The place player locks these positions but preserves
        # authored ankle rotations, so turns pivot at the ankle.
        place_foot_anchors = {
            "left": _vector(mesh.GetSocketLocation(
                InSocketName=interaction.left_ankle_bone)),
            "right": _vector(mesh.GetSocketLocation(
                InSocketName=interaction.right_ankle_bone)),
        }
        object_world = _vector(target_actor.K2_GetActorLocation())
        object_rotation = target_actor.K2_GetActorRotation()
        task["place_object_rotation_start"] = {
            axis: float(_field(object_rotation, axis, 0.0))
            for axis in ("Roll", "Pitch", "Yaw")
        }
        place_start = task["carry_end_seconds"]
        place_frame = min(
            int(round(place_start * plan.fps)), plan.frame_count - 1
        )
        self._init_supported_placement(
            humanoid, task, place_frame, tuple(object_world.values()),
            tuple(task["place_object_rotation_start"].values()), actor_yaw_degrees,
        )
        if place := task.get("authored_box_support", {}).get("place"):
            self._plan_supported_place_steps(humanoid, task, place, place_foot_anchors, actor_yaw)
        object_source0 = _source_proxy_center(
            plan, place_frame,
            interaction.original_object_local_center_cm,
        )
        left_source0 = plan.left_hand_locations_cm[place_frame]
        right_source0 = plan.right_hand_locations_cm[place_frame]
        reconstructed, live_basis = _two_hand_object_location(
            object_source0, left_source0, right_source0,
            tuple(left_wrist[axis] for axis in "XYZ"),
            tuple(right_wrist[axis] for axis in "XYZ"),
        )
        residual_world = tuple(
            object_world[axis] - reconstructed[i]
            for i, axis in enumerate("XYZ")
        )
        task["place_grip_residual_local"] = tuple(
            sum(residual_world[i] * basis[i] for i in range(3))
            for basis in live_basis
        )
        task["place_source_object_rotation"] = (
            plan.object_rotations_degrees[place_frame]
        )
        task["place_actor_yaw"] = actor_yaw_degrees
        if interaction.extend_place_contact_until_support:
            terminal_object = _source_proxy_center(
                plan, plan.frame_count - 1,
                interaction.original_object_local_center_cm,
            )
            support_frame = plan.frame_count - 1
            support_height_tolerance_cm = 1.5
            for candidate in range(place_frame, plan.frame_count):
                candidate_object = _source_proxy_center(
                    plan, candidate,
                    interaction.original_object_local_center_cm,
                )
                if abs(candidate_object[2] - terminal_object[2]) <= support_height_tolerance_cm:
                    support_frame = candidate
                    break
            task["place_support_frame"] = support_frame
            task.pop("place_supported_object_transform", None)
        self.clear_navigation_upper_body_overlay(
            humanoid, blend_out_seconds=transition,
        )
        # Keep the fixed-contact pose alive through CancelNavigation so the
        # place player captures it as its entry snapshot. Replacing the
        # navigation AnimInstance destroys the old IK state automatically;
        # clearing first would snap stretched wrists back to the reference pose
        # one frame before the transition blend starts.
        self.cancel_navigation(humanoid)
        task["place_start_seconds"] = place_start
        task["place_transition_seconds"] = transition
        playback = self.schedule_animations(humanoid, (AnimationRequest(
            action=interaction.original_action_name,
            count=1,
            start_position_seconds=place_start,
            # Hold the evaluated terminal pose until the interaction reports
            # completion. Exhausting the AnimAction queue first restores the
            # locomotion AnimBP and its mesh offset one frame too early, which
            # can drop a target mesh below the floor in the final observable
            # frame.
            pause_after_seconds=max(
                plan.duration_seconds - place_start - 0.5 / plan.fps,
                1.0 / plan.fps,
            ),
            root_motion_mode="force_origin",
            anatomical_facing_yaw_degrees=(
                actor_yaw_degrees if task.get("source_facing_yaws_degrees") else None),
            blend_grounded_entry_pose=True,
        ),))
        if playback.state == "Failed":
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="place",
                target_name=target.name, error=playback.error,
            )
        grounded = self._get_animation_library().ConfigureGroundedFootLock(
            Humanoid=actor,
            bEnable=True,
            LeftAnchorWorld=place_foot_anchors["left"],
            RightAnchorWorld=place_foot_anchors["right"],
            PelvisTargetWorld=dict.fromkeys("XYZ", 0.0), PelvisTargetAlpha=0.0,
            bMatchPelvisHeight=False, as_dict=True,
        )
        if str(_field(grounded, "state", "Success")).lower() == "failed":
            self.stop_animation(humanoid)
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase="place",
                target_name=target.name,
                error=str(_field(
                    grounded, "error", "Could not ground HoiNav place feet",
                )),
            )
        task["place_foot_anchors"] = place_foot_anchors
        pelvis = _vector(task["humanoid_mesh"].GetSocketLocation(
            InSocketName=interaction.pelvis_bone))
        authored = plan.pelvis_locations_cm[place_frame]
        task["anchor"] = {
            "X": pelvis["X"] - authored[0],
            "Y": pelvis["Y"] - authored[1],
            "Z": pelvis["Z"] - authored[2],
        }
        task["phase"] = "place"
        task["last_frame"] = place_frame
        # Keep the terminal navigation object transform for the hand-off frame.
        # The place clip is evaluated on the next simulation step; calibrating
        # against its actual first pose avoids mixing navigation wrists with the
        # new animation owner and prevents a one-frame object jump.
        task["place_calibration_pending"] = "place" not in task.get("authored_box_support", {})
        if "place" in task.get("authored_box_support", {}):
            self._set_supported_place_frame(humanoid, task, place_frame, place_start)
        return InteractionStatus(
            state="Active", kind=interaction.kind, phase="place",
            target_name=target.name, navigation_state="Reached",
            animation_time_seconds=place_start,
        )

    def _hoi_nav_navigation_status(
        self, humanoid: Humanoid, task: dict[str, Any],
    ) -> InteractionStatus:
        interaction, target, plan, motion = (
            task["interaction"], task["target"], task["plan"], task["motion"]
        )
        phase = task["phase"]
        if phase == "lift":
            animation = self.animation_status(humanoid)
            if animation.state == "Failed":
                self._task_interactions.pop(humanoid, None)
                self._hoi_nav_interactions.pop(humanoid, None)
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, phase=phase,
                    target_name=target.name, error=animation.error,
                )
            position = max(0.0, float(animation.playback_position_seconds))
            frame = min(int(round(position * plan.fps)), plan.frame_count - 1)
            if not task["anchor_initialized"]:
                pelvis = _vector(task["humanoid_mesh"].GetSocketLocation(
                    InSocketName=interaction.pelvis_bone))
                authored = plan.pelvis_locations_cm[frame]
                task["anchor"] = {
                    "X": pelvis["X"] - authored[0],
                    "Y": pelvis["Y"] - authored[1],
                    "Z": pelvis["Z"] - authored[2],
                }
                task["anchor_initialized"] = True
            if "authored_box_support" in task:
                self._set_supported_pickup_frame(humanoid, task, frame, position)
            else:
                self._set_original_object_frame(humanoid, task, frame)
            terminal = animation.state in {"Paused", "Completed", "Idle", "Stopped"}
            if terminal:
                return self._begin_hoi_nav_travel(humanoid, task)
            return InteractionStatus(
                state="Active", kind=interaction.kind, phase=phase,
                target_name=target.name, animation_time_seconds=position,
                animation_phase=position / max(task["carry_start_seconds"], 1e-6),
            )
        if phase == "navigate":
            navigation = self.navigation_status(humanoid)
            if navigation.state in {"Failed", "Cancelled"}:
                self.clear_navigation_hand_contact_ik(humanoid)
                self._task_interactions.pop(humanoid, None)
                self._hoi_nav_interactions.pop(humanoid, None)
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, phase=phase,
                    target_name=target.name, error=navigation.error,
                    navigation_state=navigation.state,
                    navigation_recovery_count=navigation.recovery_count,
                )
            travelled = max(
                task["travelled_distance_cm"],
                task["initial_remaining_distance_cm"] - navigation.remaining_distance,
            )
            task["travelled_distance_cm"] = travelled
            loop_frames = max(motion.loop.end - motion.loop.start, 1)
            # Keep the object trajectory on the exact same clock as the upper
            # body overlay.  For near-stationary carry clips, speed matching is
            # capped by navigation_max_upper_body_play_rate; indexing the object
            # with the uncapped speed/reference ratio made it loop tens of times
            # faster than the hands and destroyed the calibrated contacts.
            overlay_position = self.navigation_upper_body_overlay_time(humanoid)
            if overlay_position < 0.0:
                overlay_elapsed_seconds = (
                    travelled / max(interaction.navigation_speed, 1e-6)
                    * task["overlay_play_rate"]
                )
                span = task["carry_end_seconds"] - task["carry_start_seconds"]
                overlap = task["overlay_loop_blend_seconds"]
                if overlay_elapsed_seconds >= span:
                    overlay_elapsed_seconds = overlap + (
                        (overlay_elapsed_seconds - span) % (span - overlap)
                    )
                overlay_position = task["carry_start_seconds"] + overlay_elapsed_seconds
            source_frame = plan.start + int(round(overlay_position * plan.fps))
            source_frame = motion.loop.start + (
                source_frame - motion.loop.start
            ) % loop_frames
            relative_frame = source_frame - plan.start
            task["navigation_overlay_position_seconds"] = overlay_position
            task["navigation_carry_turning"] = navigation.turning or navigation.locomotion_action.startswith("turn_")
            grip = task.get("rigid_carry_grip")
            if navigation.state == "Reached" and grip and grip.get("fixed_palm_anchors"):
                # The locomotion owner has reached its terminal pose. Start
                # placement from the last displayed prop and its acquired grip.
                return self._begin_hoi_nav_place(humanoid, task)
            updated = self._set_hoi_nav_navigation_object_frame(
                humanoid, task, relative_frame,
            )
            if updated is False:
                self.cancel_navigation(humanoid)
                self._task_interactions.pop(humanoid, None)
                self._hoi_nav_interactions.pop(humanoid, None)
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, phase=phase,
                    target_name=target.name, error="Lost the rigid carry grasp",
                )
            if navigation.state == "Reached":
                return self._begin_hoi_nav_place(humanoid, task)
            return InteractionStatus(
                state="Active", kind=interaction.kind, phase=phase,
                target_name=target.name, navigation_state=navigation.state,
                navigation_remaining_distance_cm=navigation.remaining_distance,
                navigation_recovery_count=navigation.recovery_count,
                navigation_turning=navigation.turning,
                navigation_locomotion_action=navigation.locomotion_action,
                navigation_turn_progress=navigation.turn_progress,
                navigation_turn_target_angle=navigation.turn_target_angle,
                navigation_turn_count=navigation.turn_count,
                navigation_left_foot_planted=navigation.left_foot_planted,
                navigation_right_foot_planted=navigation.right_foot_planted,
                navigation_left_foot_lock_error_cm=navigation.left_foot_lock_error_cm,
                navigation_right_foot_lock_error_cm=navigation.right_foot_lock_error_cm,
                navigation_max_foot_lock_error_cm=navigation.max_foot_lock_error_cm,
                route_points=navigation.route_points,
                navmesh_samples=navigation.navmesh_samples,
                animation_time_seconds=overlay_position,
                animation_phase=(source_frame - motion.loop.start) / loop_frames,
            )
        animation = self.animation_status(humanoid)
        position = max(0.0, float(animation.playback_position_seconds))
        frame = min(int(round(position * plan.fps)), plan.frame_count - 1)
        if animation.state == "Failed":
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Failed", kind=interaction.kind, phase=phase,
                target_name=target.name, error=animation.error,
            )
        if task.pop("place_calibration_pending", False):
            mesh = task["humanoid_mesh"]
            if interaction.offline_contact_object_replay == "fragmented":
                pelvis = _vector(mesh.GetSocketLocation(
                    InSocketName=interaction.pelvis_bone))
                actor = self._get_humanoid_handle(humanoid)
                actor_yaw = float(_field(
                    actor.K2_GetActorRotation(), "yaw", 0.0,
                ))
                source_facing = task.get("source_facing_yaws_degrees", ())
                task["fragmented_authored_phase_anchor"] = {
                    "source_pelvis": plan.pelvis_locations_cm[frame],
                    "live_pelvis": tuple(pelvis[axis] for axis in "XYZ"),
                    "yaw_delta_degrees": (
                        actor_yaw
                        - (source_facing[frame] if source_facing else
                           float(task.get("authored_actor_yaw_degrees", 0.0)))
                    ),
                }
            left_wrist = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.left_wrist_bone))
            right_wrist = _vector(mesh.GetSocketLocation(
                InSocketName=interaction.right_wrist_bone))
            object_world = _vector(task["target_actor"].K2_GetActorLocation())
            if interaction.offline_contact_object_replay == "fragmented":
                # Navigation contacts were calibrated against the carried
                # overlay pose. The place animation owns a different wrist
                # pose, so carry those contacts across the owner hand-off by
                # re-expressing the currently evaluated wrists in the live
                # object frame. This preserves the object transform on the
                # hand-off frame and makes the prop follow the place hands
                # until the support frame below.
                live_rotation_value = task["target_actor"].K2_GetActorRotation()
                live_rotation = tuple(
                    float(_field(live_rotation_value, axis, 0.0))
                    for axis in ("Roll", "Pitch", "Yaw")
                )
                # Raw retargets have no fitted wrist tracks. Keep the material
                # anchors already calibrated against the live carry grasp.
                if (frame < len(plan.left_contact_locations_cm)
                        and frame < len(plan.right_contact_locations_cm)):
                    # Derive the material anchors from the authoritative optimized
                    # source frame, not from the first blended UE place pose.  The
                    # latter is only a transition sample; freezing it makes the
                    # contact depend on blend timing and moves one palm several
                    # centimetres off its original surface point.
                    source_object = _source_proxy_center(
                        plan, frame,
                        interaction.original_object_local_center_cm,
                    )
                    source_rotation_value = plan.object_rotations_degrees[frame]
                    source_rotation = (
                        float(source_rotation_value[0]),
                        float(source_rotation_value[1]),
                        float(source_rotation_value[2])
                        + float(task.get("object_yaw_offset_degrees", 0.0)),
                    )
                    source_contacts = {
                        "left": plan.left_contact_locations_cm[frame],
                        "right": plan.right_contact_locations_cm[frame],
                    }
                    for side in ("left", "right"):
                        task[f"{side}_contact_local"] = _inverse_rotate_ue_vector(
                            tuple(
                                float(source_contacts[side][index])
                                - float(source_object[index])
                                for index in range(3)
                            ),
                            source_rotation,
                        )
                # Preserve the calibrated object rotation through the place
                # hand-off. Reconstructing it from the live wrist span makes
                # small IK changes appear as large prop rotations.
                if interaction.lock_navigation_object_rotation:
                    task.pop("place_object_axes_in_grip", None)
                else:
                    _, live_basis, _ = _grip_basis(
                        tuple(left_wrist[axis] for axis in "XYZ"),
                        tuple(right_wrist[axis] for axis in "XYZ"),
                    )
                    task["place_object_axes_in_grip"] = _object_axes_in_grip(
                        tuple(live_rotation), live_basis,
                    )
                if (task.get("runtime_finger_grip", False)
                        and task["target"].local_bounds_size_cm is not None):
                    # Reacquire the grasp frame at the place-animation hand-off.
                    # Keep the offline retarget's diagonal corner
                    # normals instead of collapsing them to a cardinal face.
                    source_frame = max(0, min(frame, plan.frame_count - 1))
                    preferred = None
                    left_normals = getattr(plan, "left_palm_surface_normals_local", ())
                    right_normals = getattr(plan, "right_palm_surface_normals_local", ())
                    if source_frame < len(left_normals) and source_frame < len(right_normals):
                        preferred = {
                            "left": tuple(left_normals[source_frame]),
                            "right": tuple(right_normals[source_frame]),
                        }
                    task["place_grip_surface_normals_local"] = _box_hand_contact_surfaces(
                        left_wrist, right_wrist, object_world, live_rotation,
                        task["target"].local_bounds_size_cm,
                        preferred_normal_local=preferred,
                    )
                    task["place_grip_surface_normals_local"] = {
                        side: tuple(task["place_grip_surface_normals_local"][side]["normal_local"])
                        for side in ("left", "right")
                    }
                    # The previous carry animation may have cached a different
                    # set of finger targets for this same prop.
                    self.clear_box_hand_grip(humanoid)
            object_source = _source_proxy_center(
                plan, frame,
                interaction.original_object_local_center_cm,
            )
            left_source = plan.left_hand_locations_cm[frame]
            right_source = plan.right_hand_locations_cm[frame]
            reconstructed, live_basis = _two_hand_object_location(
                object_source, left_source, right_source,
                tuple(left_wrist[axis] for axis in "XYZ"),
                tuple(right_wrist[axis] for axis in "XYZ"),
            )
            residual_world = tuple(
                object_world[axis] - reconstructed[i]
                for i, axis in enumerate("XYZ")
            )
            task["place_grip_residual_local"] = tuple(
                sum(residual_world[i] * basis[i] for i in range(3))
                for basis in live_basis
            )
            task["place_source_object_rotation"] = (
                plan.object_rotations_degrees[frame]
            )
            actor = self._get_humanoid_handle(humanoid)
            task["place_actor_yaw"] = float(
                _field(actor.K2_GetActorRotation(), "yaw", 0.0))
            # Let the place animation contribute its first evaluated hand pose
            # before releasing carry IK. Clearing it earlier exposes the
            # navigation pose during the animation-owner handoff.
            self.clear_navigation_hand_contact_ik(humanoid)
        self._set_hoi_nav_place_object_frame(humanoid, task, frame, position)
        if (task.get("place_grip_surface_normals_local") is not None
                and task["target"].local_bounds_size_cm is not None):
            support_frame = int(task.get("place_support_frame", frame))
            if _place_finger_grip_needs_refresh(
                    task.get("runtime_finger_grip", False), frame, support_frame,
                    task.get("place_grip_frame")):
                center_local = (0.0, 0.0, 0.0)
                half_extent = tuple(
                    float(value) * 0.5
                    for value in task["target"].local_bounds_size_cm
                )
                normals = task["place_grip_surface_normals_local"]
                self.set_box_hand_grip(
                    humanoid, task["target_actor"], center_local, half_extent,
                    normals["left"], normals["right"], alpha=1.0,
                    align_wrist=not bool(
                        task.get("navigation_framewise_wrist_anchors", False)
                    ),
                )
                # HumanoidInteractionAnimInstance stores these finger targets
                # in mesh-component space. The prop moves relative to the mesh
                # throughout the authored place suffix, so a target configured
                # only on the hand-off frame points back to the old prop pose
                # and visibly stretches the digits. Refresh it after placing
                # the prop on every new source frame.
                task["place_grip_frame"] = frame
            elif (task.get("runtime_finger_grip", False)
                    and not task.get("place_grip_cleared", False)):
                if frame > support_frame:
                    self.clear_box_hand_grip(humanoid)
                    task["place_grip_cleared"] = True
        terminal = animation.state in {"Paused", "Completed", "Idle", "Stopped"}
        # AnimAction restores the previous animation owner as soon as a timed
        # subclip completes, so PlaybackPositionSeconds may already be reset to
        # zero on the first status poll that reports Completed.  This queue
        # contains exactly the validated place suffix; completion therefore is
        # authoritative even when its final source time is no longer exposed.
        if terminal:
            self._set_hoi_nav_place_object_frame(
                humanoid, task, plan.frame_count - 1, plan.duration_seconds,
            )
            placement = task.get("authored_box_support", {}).get("place", {})
            if placement.get("adapt_stance_reach") and animation.state == "Paused":
                actor = self._get_humanoid_handle(humanoid)
                remaining = math.hypot(*_vector(self._get_navigation_library().GetAuthoredCarryBodyOffset(
                    Humanoid=actor)).values())
                if remaining > 0.5:
                    now = float(actor.GetGameTimeSinceCreation())
                    # Keep the final authored pose and its foot anchors alive
                    # while the native reach correction eases off.
                    deadline = placement.setdefault("settle_deadline", now + min(0.8, 0.2 + remaining / 70.0))
                    if now < deadline:
                        return InteractionStatus(
                            state="Active", kind=interaction.kind, phase="place",
                            target_name=target.name, navigation_state="Reached",
                            animation_time_seconds=plan.duration_seconds, animation_phase=1.0,
                        )
            self._task_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            return InteractionStatus(
                state="Stopped", kind=interaction.kind, phase="place",
                target_name=target.name, navigation_state="Reached",
                animation_time_seconds=position, animation_phase=1.0,
                animation_finished=True,
            )
        return InteractionStatus(
            state="Active", kind=interaction.kind, phase="place",
            target_name=target.name, navigation_state="Reached",
            animation_time_seconds=position,
            animation_phase=(frame / max(plan.frame_count - 1, 1)),
        )

    @staticmethod
    def _kick_spec(interaction: KickInteraction) -> dict[str, Any]:
        return {
            "AnimationAsset": interaction.animation_asset,
            "bRightFoot": interaction.foot == "right",
            "StandOffCm": interaction.stand_off_cm,
            "ContactHeightCm": (
                -1.0 if interaction.height_cm is None else interaction.height_cm
            ),
            "FootSurfaceOffsetCm": interaction.foot_surface_offset_cm,
            "WindupDistanceCm": interaction.windup_distance_cm,
            "WindupLiftCm": interaction.windup_lift_cm,
            "WindupSeconds": interaction.windup_seconds,
            "StrikeSeconds": interaction.strike_seconds,
            "RecoverSeconds": interaction.recover_seconds,
            "ImpulseKgCmPerSecond": interaction.impulse_kg_cm_per_second,
            "PhysicalMassKg": interaction.physical_mass_kg or 0.0,
            "bFaceTarget": interaction.face_target,
            "bDrawDebug": interaction.draw_debug,
        }

    @staticmethod
    def _boxing_spec(interaction: BoxingInteraction) -> dict[str, Any]:
        return {
            "AnimationAsset": interaction.animation_asset,
            "bRightHand": interaction.hand == "right",
            "StandOffCm": interaction.stand_off_cm,
            "ContactHeightCm": (
                -1.0 if interaction.height_cm is None else interaction.height_cm
            ),
            "FistSurfaceOffsetCm": interaction.fist_surface_offset_cm,
            "WindupDistanceCm": interaction.windup_distance_cm,
            "WindupSeconds": interaction.windup_seconds,
            "StrikeSeconds": interaction.strike_seconds,
            "RecoverSeconds": interaction.recover_seconds,
            "ImpulseKgCmPerSecond": interaction.impulse_kg_cm_per_second,
            "PhysicalMassKg": interaction.physical_mass_kg or 0.0,
            "bFaceTarget": interaction.face_target,
            "bDrawDebug": interaction.draw_debug,
        }

    @staticmethod
    def _press_button_spec(interaction: PressButtonInteraction) -> dict[str, Any]:
        return {
            "AnimationAsset": interaction.animation_asset,
            "bRightHand": interaction.hand == "right",
            "StandOffCm": interaction.stand_off_cm,
            "bAutoFitStandOff": interaction.auto_fit_stand_off,
            "PreferredArmExtension": interaction.preferred_arm_extension,
            "PalmSurfaceOffsetCm": interaction.palm_surface_offset_cm,
            "IndexFingerReachCm": interaction.index_finger_reach_cm,
            "ReachSeconds": interaction.reach_seconds,
            "PressSeconds": interaction.press_seconds,
            "HoldSeconds": interaction.hold_seconds,
            "RecoverSeconds": interaction.recover_seconds,
            "bFaceTarget": interaction.face_target,
            "bDrawDebug": interaction.draw_debug,
        }

    @staticmethod
    def _carry_spec(interaction: CarryInteraction, transition_seconds: float,
                    turn_rate_degrees_per_second: float = 180.0) -> dict[str, Any]:
        destination = interaction.destination or (0.0, 0.0, 0.0)
        return {
            "Mode": 0 if interaction.normalized_mode is InteractionMode.ANIMATION else 1,
            "PhysicalMassKg": interaction.physical_mass_kg,
            "PhysicalGripLinearLimitCm": interaction.physical_grip_linear_limit_cm,
            "PhysicalGripStiffness": interaction.physical_grip_stiffness,
            "PhysicalGripDamping": interaction.physical_grip_damping,
            "PhysicalGripMaxForceNewtons": interaction.physical_grip_max_force_newtons,
            "PhysicalGripBreakForceNewtons": interaction.physical_grip_break_force_newtons,
            "PhysicalGripBreakDistanceCm": interaction.physical_grip_break_distance_cm,
            "PickupAnimationAsset": interaction.pickup_animation_asset,
            "bPickupAnimationContainsLift": interaction.pickup_animation_contains_lift,
            "IdleAnimationAsset": interaction.idle_animation_asset,
            "WalkAnimationAsset": interaction.walk_animation_asset,
            "bLoopWalkAnimation": interaction.loop_walk_animation,
            "PlaceAnimationAsset": interaction.place_animation_asset,
            "HoldDirection": {
                CarryHoldDirection.BOTTOM: 0,
                CarryHoldDirection.SIDE: 1,
            }[interaction.normalized_hold_direction],
            "StandOffCm": interaction.stand_off_cm,
            "SpeedCmPerSecond": interaction.speed_cm_per_second,
            "WalkAnimationReferenceSpeedCmPerSecond": (
                interaction.walk_animation_reference_speed_cm_per_second),
            "TurnRateDegreesPerSecond": turn_rate_degrees_per_second,
            "DestinationToleranceCm": interaction.destination_tolerance_cm,
            "bUseDestination": interaction.destination is not None,
            "Destination": {
                "X": destination[0], "Y": destination[1], "Z": destination[2]
            },
            "CarryHeightCm": interaction.resolved_carry_height,
            "LiftClearanceCm": interaction.lift_clearance_cm,
            "PickupBodyLoweringCm": interaction.pickup_body_lowering_cm,
            "AdjustDurationSeconds": interaction.adjust_duration_seconds,
            "MaxRetreatCm": interaction.max_retreat_cm,
            "CarryForwardCm": interaction.carry_forward_cm,
            "AnimationVerticalMotionScale": interaction.animation_vertical_motion_scale,
            "AnimationLateralMotionScale": interaction.animation_lateral_motion_scale,
            "MaxAnimationVerticalOffsetCm": interaction.max_animation_vertical_offset_cm,
            "MaxAnimationLateralOffsetCm": interaction.max_animation_lateral_offset_cm,
            "GripHalfWidthScale": interaction.grip_half_width_scale,
            "GripForwardScale": interaction.grip_forward_scale,
            "GripHeightFromBottomCm": interaction.grip_height_from_bottom_cm,
            "SideGripHeightFraction": interaction.side_grip_height_fraction,
            "SideContactToleranceCm": interaction.side_contact_tolerance_cm,
            "SidePalmThicknessCm": interaction.side_palm_thickness_cm,
            "EntryBlendSeconds": transition_seconds,
            "ReachDurationSeconds": interaction.reach_duration_seconds,
            "LiftDurationSeconds": interaction.lift_duration_seconds,
            "LowerDurationSeconds": interaction.lower_duration_seconds,
            "ReleaseDurationSeconds": interaction.release_duration_seconds,
            "MaxReachScale": interaction.max_reach_scale,
            "CarryIKAlpha": interaction.carry_ik_alpha,
            "MinLiftIKAlpha": interaction.min_lift_ik_alpha,
            "LiftIKFullErrorCm": interaction.lift_ik_full_error_cm,
            "MaxPlacementCrouchAlpha": interaction.max_placement_crouch_alpha,
            "PalmAlignmentAlpha": interaction.palm_alignment_alpha,
            "bFaceTarget": interaction.face_target,
            "bDrawDebug": interaction.draw_debug,
        }

    @staticmethod
    def _linear_spec(
        interaction: PushInteraction, direction: tuple[float, float, float],
        transition_seconds: float,
    ) -> dict[str, Any]:
        destination = interaction.destination or (0.0, 0.0, 0.0)
        return {
            "Mode": 0 if interaction.normalized_mode is InteractionMode.ANIMATION else 1,
            "PhysicsBackend": 1 if interaction.normalized_physics_backend.value == "mujoco" else 0,
            "AnimationAsset": interaction.animation_asset,
            "StopAnimationAsset": interaction.stop_animation_asset,
            "SurfaceClearanceCm": interaction.surface_clearance_cm,
            "HandSurfacePaddingCm": interaction.hand_surface_padding_cm,
            "PalmAlignmentAlpha": interaction.palm_alignment_alpha,
            "ContactHeightCm": (
                -1.0 if interaction.height_cm is None else interaction.height_cm
            ),
            "MaxReachScale": interaction.max_reach_scale,
            "BlendInSeconds": transition_seconds,
            "PushDirection": {"X": direction[0], "Y": direction[1], "Z": direction[2]},
            "StandOffCm": interaction.stand_off_cm,
            "bFaceTarget": interaction.face_target,
            "bDrawDebug": interaction.draw_debug,
            "AttachmentBone": interaction.attachment_bone,
            "PhysicalForce": interaction.physical_force,
            "InteractionSpeedCmPerSecond": interaction.speed_cm_per_second,
            "AnimationReferenceSpeedCmPerSecond": (
                interaction.animation_reference_speed_cm_per_second or 0.0
            ),
            "MinAnimationPlayRate": interaction.min_animation_play_rate,
            "MaxAnimationPlayRate": interaction.max_animation_play_rate,
            "PhysicalMassKg": interaction.physical_mass_kg or 0.0,
            "bUseDestination": interaction.destination is not None,
            "Destination": {
                "X": destination[0], "Y": destination[1], "Z": destination[2]
            },
            "DestinationToleranceCm": interaction.destination_tolerance_cm,
        }

    def _get_interaction_library(self) -> Any:
        if self._interaction_library is None:
            self._interaction_library = self.game.get_unreal_object(
                uclass="UHumanoidInteractionLibrary"
            )
        return self._interaction_library

    def find_interaction_target(self, name: str) -> InteractionTarget | None:
        if not name:
            raise ValueError("interaction target name cannot be empty")
        actors = self.game.unreal_service.find_actors_by_class_as_dict(
            uclass="AActor", include_unreal_name=True
        )
        matches = [
            (key, actor) for key, actor in actors.items()
            if key == name or key.rsplit(":", 1)[-1] == name
        ]
        if not matches:
            return None
        if len(matches) > 1:
            names = ", ".join(sorted(key for key, _ in matches))
            raise RuntimeError(
                f"Interaction target {name!r} is ambiguous; use one of: {names}"
            )
        stable_name, actor = matches[0]
        return self._create_interaction_target(actor, stable_name)

    def _start_sit_animation(self, humanoid: Humanoid, interaction: SitInteraction) -> None:
        assets = {interaction.action_name: interaction.animation_asset}
        configured = self._get_animation_library().ConfigureAnimationAssets(
            Humanoid=self._get_humanoid_handle(humanoid),
            AnimationAssets=assets,
            as_dict=True,
        )
        if str(_field(configured, "state", "Success")).lower() == "failed":
            raise RuntimeError(str(_field(configured, "error", "Could not configure sit animation")))
        sit_end = interaction.pause_after_seconds
        reverse_position = (
            interaction.stand_start_position_seconds
            if interaction.stand_start_position_seconds is not None
            else sit_end
        )
        requests = [AnimationRequest(
            action=interaction.action_name,
            # The sit clip carries meaningful pelvis displacement. Keep the
            # character capsule at its calibrated front anchor while the pose
            # moves the pelvis backwards and down onto the seat.
            root_motion_mode="force_origin",
            end_after_seconds=None if interaction.stand_up else sit_end,
            pause_after_seconds=sit_end if not interaction.stand_up else None,
            reverse_at_position_seconds=reverse_position if interaction.stand_up else None,
            hold_before_reverse_seconds=(
                interaction.seated_hold_seconds if interaction.stand_up else 0.0
            ),
            final_pause_position_seconds=0.1 if interaction.stand_up else None,
        )]
        self.schedule_animations(humanoid, tuple(requests))

    def _align_sit_anchor(
        self, humanoid: Humanoid, seat: Any, approach: dict[str, float]
    ) -> None:
        actor = self._get_humanoid_handle(humanoid)
        current = _vector(actor.K2_GetActorLocation())
        seat_yaw = float(_field(seat.K2_GetActorRotation(), "yaw", 0.0))
        actor.K2_SetActorLocation(
            NewLocation={"X": approach["X"], "Y": approach["Y"], "Z": current["Z"]},
            bSweep=False, bTeleport=True,
        )
        # Sofa local +X points out through its front. Matching that yaw makes
        # the humanoid look away from the sofa, with the butt facing the seat.
        actor.K2_SetActorRotation(
            NewRotation={"Pitch": 0.0, "Yaw": seat_yaw, "Roll": 0.0}
        )

    def _measure_seat_pose(
        self, humanoid: Humanoid, seat: Any
    ) -> dict[str, Any]:
        seat_origin = _vector(seat.GetSeatCenterWorld())
        seat_surface = float(seat.GetSeatSurfaceZ())
        seat_size = _vector(seat.GetSeatSizeCm())
        seat_yaw = float(_field(seat.K2_GetActorRotation(), "yaw", 0.0))
        mesh = self.game.unreal_service.get_component_by_class(
            actor=self._get_humanoid_handle(humanoid),
            uclass="USkeletalMeshComponent",
        )
        pelvis = _vector(mesh.GetSocketLocation(InSocketName="pelvis"))
        dx, dy = pelvis["X"] - seat_origin["X"], pelvis["Y"] - seat_origin["Y"]
        yaw = math.radians(seat_yaw)
        local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        actor_yaw = float(_field(
            self._get_humanoid_handle(humanoid).K2_GetActorRotation(), "yaw", 0.0
        ))
        yaw_error = abs((actor_yaw - seat_yaw + 180.0) % 360.0 - 180.0)
        seated = (
            -5.0 <= local_x <= seat_size["X"] * 0.5
            and abs(local_y) <= seat_size["Y"] * 0.5 - 12.0
            and abs(pelvis["Z"] - seat_origin["Z"] - seat_surface) <= 38.0
            and yaw_error <= 12.0
        )
        stood_up = (
            local_x >= seat_size["X"] * 0.5
            and pelvis["Z"] - seat_origin["Z"] >= 75.0
            and yaw_error <= 12.0
        )
        return {
            "pelvis": pelvis, "local_x": local_x, "local_y": local_y,
            "seat_surface": seat_surface, "yaw_error": yaw_error,
            "seated": seated, "stood_up": stood_up,
        }

    def _start_door_action(
        self, humanoid: Humanoid, task: dict[str, Any]
    ) -> InteractionStatus:
        interaction, target = task["interaction"], task["target"]
        door = self._get_interaction_target_handle(target)
        # Reached is a terminal navigation result, but the native locomotion
        # component can retain its final approach goal for another tick. Cancel
        # it before the door component performs its small animation-mode stance
        # correction; otherwise rotated frames can pull the actor back to the
        # NavMesh endpoint and make identical handles orientation-dependent.
        self.cancel_navigation(humanoid)
        native = self._get_interaction_library().StartDoorHandleReach(
            Humanoid=self._get_humanoid_handle(humanoid),
            Door=door,
            bBackSide=task["handle_back_side"],
            OpenAngleDegrees=interaction.open_angle_degrees,
            bPullDoor=(interaction.normalized_mode is DoorMode.PULL),
            bCloseDoor=(interaction.normalized_mode is DoorMode.CLOSE),
            bUseHandle=interaction.use_handle,
            # Standalone SPEAR requires explicit values for legacy Blueprint pins.
            CrossingAnimationAsset="",
            CrossingReferenceSpeedCmPerSecond=120.0,
            CrossingSpeedCmPerSecond=interaction.doorway_speed_cm_per_second,
            StanceNormalDistanceCm=task["stance_normal_distance_cm"],
            as_dict=True,
        )
        reach = _interaction_status_from_spear(native)
        if reach.state == "Failed":
            self._task_interactions.pop(humanoid, None)
            return reach
        task["phase"] = "door_action"
        return InteractionStatus(
            state="Active", kind=interaction.kind, phase=reach.phase,
            target_name=target.name, approach_location=task["approach"],
            handle_location=task["handle_location"],
            navigation_state="Reached",
            left_hand_error_cm=reach.left_hand_error_cm,
            right_hand_error_cm=reach.right_hand_error_cm,
            door_handle_press_alpha=reach.door_handle_press_alpha,
            door_open_angle_degrees=reach.door_open_angle_degrees,
        )

    def start_interaction(
        self, humanoid: Humanoid, interaction: Interaction, target: InteractionTarget
    ) -> InteractionStatus:
        if not isinstance(interaction, Interaction):
            raise TypeError("interaction must implement the Interaction domain class")
        interaction = _bind_native_action_assets(interaction, getattr(humanoid.config, "animation_assets", {}))
        interaction.validate()
        if not isinstance(target, InteractionTarget):
            raise TypeError("target must be an InteractionTarget")
        self._hoi_nav_interactions.pop(humanoid, None)
        if isinstance(interaction, HoiNavInteraction):
            if interaction.normalized_playback_mode is HoiNavPlaybackMode.ORIGINAL:
                self.stop_interaction(humanoid)
                return self._start_hoi_nav_original(humanoid, interaction, target)
            if interaction.normalized_playback_mode is HoiNavPlaybackMode.NAVIGATION:
                self.stop_interaction(humanoid)
                return self._start_hoi_nav_navigation(humanoid, interaction, target)
            # Validate/split before ComputeCarryApproach or navigate_to.  An
            # unsuitable motion therefore has no world-side effects.
            plan = interaction.split_motion()
            interaction.validate_phase_assets(plan)
            reference_speed = (
                interaction.walk_animation_reference_speed_cm_per_second
                or plan.reference_speed_cm_per_second
            )
            interaction = replace(
                interaction,
                motion_cycle=plan.cycle,
                walk_animation_reference_speed_cm_per_second=reference_speed,
                lift_duration_seconds=plan.start.duration_seconds,
                lower_duration_seconds=plan.end.duration_seconds,
            )
            self._hoi_nav_interactions[humanoid] = interaction
        if isinstance(interaction, FetchInteraction):
            self.stop_interaction(humanoid)
            return self._start_fetch(humanoid, interaction, target)
        if isinstance(interaction, DoorInteraction):
            door = self._get_interaction_target_handle(target)
            origin = _vector(door.K2_GetActorLocation())
            rotation = door.K2_GetActorRotation()
            yaw = math.radians(float(_field(rotation, "yaw", 0.0)))
            normal = (math.cos(yaw), math.sin(yaw))
            human = _vector(self._get_humanoid_handle(humanoid).K2_GetActorLocation())
            signed_side = (human["X"] - origin["X"]) * normal[0] + (
                human["Y"] - origin["Y"]) * normal[1]
            side = 1.0 if signed_side >= 0.0 else -1.0
            handle_location = _vector(door.GetHandleWorldLocation(bBackSide=side < 0.0))
            stance_normal_distance_cm = interaction.approach_distance_cm
            stance = self._get_interaction_library().ComputeDoorApproach(
                Humanoid=self._get_humanoid_handle(humanoid), Door=door,
                bBackSide=side < 0, bPullDoor=interaction.normalized_mode is DoorMode.PULL,
                bUseHandle=interaction.use_handle, StanceNormalDistanceCm=stance_normal_distance_cm,
                as_dict=True,
            )
            if not _field(stance, "bValid", False):
                return InteractionStatus(state="Failed", kind=interaction.kind, target_name=target.name,
                                         error=str(_field(stance, "Error", "Door stance unavailable")))
            approach = _vector(_field(stance, "Location", {}))
            # A pull's lateral stance is only clearance for the swinging leaf.
            # It does not make the human face diagonally towards the handle:
            # both modes approach face-on to the door and retain that heading
            # while crossing, so traversal cannot read as sideways walking.
            final_facing_x = -normal[0] * side
            final_facing_y = -normal[1] * side
            staging = {
                "X": approach["X"] - final_facing_x * 80.0,
                "Y": approach["Y"] - final_facing_y * 80.0,
                "Z": origin["Z"],
            }
            crossing = {
                "X": origin["X"] - normal[0] * side * interaction.crossing_distance_cm,
                "Y": origin["Y"] - normal[1] * side * interaction.crossing_distance_cm,
                "Z": origin["Z"],
            }
            # This mandatory point lies just beyond the centre of the aperture.
            # Routing through it prevents a valid but semantically wrong path
            # around the outside of the frame.
            threshold_exit = {
                "X": origin["X"] - normal[0] * side * 65.0,
                "Y": origin["Y"] - normal[1] * side * 65.0,
                "Z": origin["Z"],
            }
            navigation = self.navigate_to(
                humanoid, staging,
                speed=interaction.navigation_speed_cm_per_second,
                acceptance_radius=min(
                    interaction.navigation_acceptance_radius_cm, 8.0
                ),
            )
            task = {
                "interaction": interaction, "target": target,
                "phase": "approaching_staging",
                "staging": staging, "approach": approach,
                "stance_normal_distance_cm": stance_normal_distance_cm,
                "threshold_exit": threshold_exit,
                "crossing": crossing,
                "handle_location": handle_location,
                "handle_back_side": side < 0.0,
                "route_points": navigation.route_points,
                "navmesh_samples": navigation.navmesh_samples,
            }
            if navigation.state in {"Failed", "Cancelled"}:
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, target_name=target.name,
                    error=navigation.error, navigation_state=navigation.state,
                    approach_location=approach,
                    handle_location=handle_location,
                )
            self._task_interactions[humanoid] = task
            if navigation.state == "Reached":
                navigation = self.navigate_to(
                    humanoid, approach,
                    speed=interaction.navigation_speed_cm_per_second,
                    acceptance_radius=min(
                        interaction.navigation_acceptance_radius_cm, 1.0
                    ),
                )
                task["phase"] = "approaching"
                task["route_points"] = navigation.route_points
                task["navmesh_samples"] = navigation.navmesh_samples
                if navigation.state in {"Failed", "Cancelled"}:
                    self._task_interactions.pop(humanoid, None)
                    return InteractionStatus(
                        state="Failed", kind=interaction.kind,
                        target_name=target.name, error=navigation.error,
                        navigation_state=navigation.state,
                        approach_location=approach,
                        handle_location=handle_location,
                    )
                if navigation.state == "Reached":
                    return self._start_door_action(humanoid, task)
            return InteractionStatus(
                state="Approaching", kind=interaction.kind, phase=task["phase"],
                target_name=target.name, navigation_state=navigation.state,
                approach_location=approach,
                handle_location=handle_location,
                navigation_remaining_distance_cm=navigation.remaining_distance,
                route_points=navigation.route_points, navmesh_samples=navigation.navmesh_samples,
            )
        if isinstance(interaction, SitInteraction):
            seat = self._get_interaction_target_handle(target)
            origin = _vector(seat.K2_GetActorLocation())
            yaw_value = _field(seat.K2_GetActorRotation(), "yaw", 0.0)
            yaw = math.radians(float(yaw_value))
            forward = (math.cos(yaw), math.sin(yaw))
            approach = {
                "X": origin["X"] + forward[0] * interaction.approach_standoff_cm,
                "Y": origin["Y"] + forward[1] * interaction.approach_standoff_cm,
                "Z": origin["Z"],
            }
            navigation = self.navigate_to(
                humanoid, approach,
                speed=interaction.navigation_speed_cm_per_second,
                acceptance_radius=interaction.navigation_acceptance_radius_cm,
            )
            if navigation.state in {"Failed", "Cancelled"}:
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, target_name=target.name,
                    error=navigation.error or "Could not navigate to sofa approach point",
                    navigation_state=navigation.state, approach_location=approach,
                )
            self._task_interactions[humanoid] = {
                "interaction": interaction, "target": target,
                "phase": "approaching", "approach": approach,
            }
            if navigation.state != "Reached":
                return InteractionStatus(
                    state="Approaching", kind=interaction.kind, phase="approaching",
                    target_name=target.name, navigation_state=navigation.state,
                    approach_location=approach,
                    navigation_remaining_distance_cm=navigation.remaining_distance,
                    route_points=navigation.route_points,
                    navmesh_samples=navigation.navmesh_samples,
                )
            self._align_sit_anchor(humanoid, seat, approach)
            self._start_sit_animation(humanoid, interaction)
            self._task_interactions[humanoid]["phase"] = "sit_down"
            return InteractionStatus(
                state="Active", kind=interaction.kind, phase="sit_down",
                target_name=target.name,
            )

        if humanoid in self._fetch_executions:
            self._stop_fetch(humanoid)
        if isinstance(interaction, (BoxingInteraction, PressButtonInteraction)):
            library = self._get_interaction_library()
            if isinstance(interaction, BoxingInteraction):
                spec = self._boxing_spec(interaction)
                compute_approach = library.ComputeBoxingApproach
                prepare = library.PrepareBoxing
            else:
                spec = self._press_button_spec(interaction)
                compute_approach = library.ComputePressButtonApproach
                prepare = library.PreparePressButton
            approach = compute_approach(
                Humanoid=self._get_humanoid_handle(humanoid),
                Target=self._get_interaction_target_handle(target),
                Spec=spec, as_dict=True,
            )
            if not bool(_field(approach, "bValid", False)):
                return InteractionStatus(
                    state="Failed", kind=interaction.kind,
                    mode=interaction.normalized_mode.value,
                    target_name=target.name,
                    error=str(_field(
                        approach, "Error",
                        f"Could not compute {interaction.kind} approach"
                    )),
                )
            location = _vector(_field(approach, "Location", {}))
            direction_value = _vector(_field(approach, "PushDirection", {}))
            direction = tuple(direction_value[axis] for axis in "XYZ")
            navigation = self.navigate_to(
                humanoid, location, speed=interaction.navigation_speed,
                acceptance_radius=interaction.navigation_acceptance_radius,
            )
            pending = _PendingLinearInteraction(
                interaction, target, location, direction,
                navigation.route_points, navigation.navmesh_samples,
            )
            if navigation.state == "Failed":
                return InteractionStatus(
                    state="Failed", kind=interaction.kind,
                    mode=interaction.normalized_mode.value,
                    target_name=target.name, error=navigation.error,
                    navigation_state=navigation.state,
                    approach_location=location, push_direction=direction,
                )
            prepared = _interaction_status_from_spear(prepare(
                Humanoid=self._get_humanoid_handle(humanoid),
                Target=self._get_interaction_target_handle(target), Spec=spec,
                ApproachLocation=location,
                AcceptanceRadiusCm=interaction.navigation_acceptance_radius,
                as_dict=True,
            ))
            if prepared.state == "Failed":
                self.cancel_navigation(humanoid)
                return prepared
            self._pending_interactions[humanoid] = pending
            return _approaching_status(pending, navigation)
        if isinstance(interaction, KickInteraction):
            library = self._get_interaction_library()
            spec = self._kick_spec(interaction)
            approach = library.ComputeKickApproach(
                Humanoid=self._get_humanoid_handle(humanoid),
                Target=self._get_interaction_target_handle(target),
                Spec=spec, as_dict=True,
            )
            if not bool(_field(approach, "bValid", False)):
                return InteractionStatus(
                    state="Failed", kind="kick", mode="physical",
                    target_name=target.name,
                    error=str(_field(approach, "Error", "Could not compute kick approach")),
                )
            location = _vector(_field(approach, "Location", {}))
            direction_value = _vector(_field(approach, "PushDirection", {}))
            direction = tuple(direction_value[axis] for axis in "XYZ")
            navigation = self.navigate_to(
                humanoid, location, speed=interaction.navigation_speed,
                acceptance_radius=interaction.navigation_acceptance_radius,
            )
            pending = _PendingLinearInteraction(
                interaction, target, location, direction,
                navigation.route_points, navigation.navmesh_samples,
            )
            if navigation.state == "Failed":
                return InteractionStatus(
                    state="Failed", kind="kick", mode="physical",
                    target_name=target.name, error=navigation.error,
                    navigation_state=navigation.state,
                    approach_location=location, push_direction=direction,
                )
            prepared = _interaction_status_from_spear(library.PrepareKick(
                Humanoid=self._get_humanoid_handle(humanoid),
                Target=self._get_interaction_target_handle(target), Spec=spec,
                ApproachLocation=location,
                AcceptanceRadiusCm=interaction.navigation_acceptance_radius,
                as_dict=True,
            ))
            if prepared.state == "Failed":
                self.cancel_navigation(humanoid)
                return prepared
            self._pending_interactions[humanoid] = pending
            return _approaching_status(pending, navigation)
        if isinstance(interaction, CarryInteraction):
            library = self._get_interaction_library()
            transition_seconds = (
                interaction.resolved_transition_seconds(humanoid.config.anim_transition)
                if isinstance(interaction, HoiNavInteraction)
                else humanoid.config.anim_transition
            )
            spec = self._carry_spec(
                interaction, transition_seconds,
                humanoid.config.turn_rate_degrees_per_second)
            approach = library.ComputeCarryApproach(
                Humanoid=self._get_humanoid_handle(humanoid),
                Target=self._get_interaction_target_handle(target),
                Spec=spec,
                as_dict=True,
            )
            if not bool(_field(approach, "bValid", False)):
                self._hoi_nav_interactions.pop(humanoid, None)
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, mode=interaction.normalized_mode.value,
                    target_name=target.name,
                    error=str(_field(approach, "Error", "Could not compute carry approach")),
                )
            location = _vector(_field(approach, "Location", {}))
            direction_value = _vector(_field(approach, "PushDirection", {}))
            direction = tuple(direction_value[axis] for axis in "XYZ")
            # GetNavigationStatus deliberately gives path following two
            # centimetres of numerical slack.  Keep that slack inside the
            # interaction component's contact radius so a Recast completion
            # can always hand off to StartCarryInternal instead of leaving the
            # component indefinitely prepared a few centimetres away.
            navigation_acceptance = (
                max(interaction.navigation_acceptance_radius - 2.0, 0.0)
                if isinstance(interaction, HoiNavInteraction)
                else interaction.navigation_acceptance_radius
            )
            navigation = self.navigate_to(
                humanoid, location, speed=interaction.navigation_speed,
                acceptance_radius=navigation_acceptance,
            )
            pending = _PendingLinearInteraction(
                interaction, target, location, direction,
                navigation.route_points, navigation.navmesh_samples,
            )
            if navigation.state == "Failed":
                self._hoi_nav_interactions.pop(humanoid, None)
                return InteractionStatus(
                    state="Failed", kind=interaction.kind, mode=interaction.normalized_mode.value,
                    target_name=target.name, error=navigation.error,
                    navigation_state=navigation.state, approach_location=location,
                    push_direction=direction,
                )
            prepared = _interaction_status_from_spear(library.PrepareCarry(
                Humanoid=self._get_humanoid_handle(humanoid),
                Target=self._get_interaction_target_handle(target), Spec=spec,
                ApproachLocation=location,
                AcceptanceRadiusCm=interaction.navigation_acceptance_radius,
                as_dict=True,
            ))
            if prepared.state == "Failed":
                self.cancel_navigation(humanoid)
                self._hoi_nav_interactions.pop(humanoid, None)
                return replace(prepared, kind=interaction.kind)
            self._pending_interactions[humanoid] = pending
            return _approaching_status(pending, navigation)

        if not isinstance(interaction, PushInteraction):
            raise NotImplementedError(
                f"SPEAR does not implement interaction kind {interaction.kind!r}"
            )

        direction = tuple(float(component) for component in interaction.direction)
        is_pull = isinstance(interaction, PullInteraction)
        library = self._get_interaction_library()
        compute_approach = (
            library.ComputePullApproach if is_pull else library.ComputePushApproach
        )
        approach = compute_approach(
            Humanoid=self._get_humanoid_handle(humanoid),
            Target=self._get_interaction_target_handle(target),
            Spec=self._linear_spec(interaction, direction, humanoid.config.anim_transition),
            as_dict=True,
        )
        if not bool(_field(approach, "bValid", False)):
            return InteractionStatus(
                state="Failed", kind=interaction.kind,
                mode=interaction.normalized_mode.value,
                target_name=target.name,
                error=str(_field(
                    approach, "Error",
                    f"Could not compute {interaction.kind} approach"
                )),
                push_direction=direction,
            )
        location = _vector(_field(approach, "Location", {}))
        normalized = _vector(_field(approach, "PushDirection", {}))
        normalized_direction = tuple(normalized[axis] for axis in "XYZ")
        navigation = self.navigate_to(
            humanoid,
            location,
            speed=interaction.navigation_speed,
            acceptance_radius=interaction.navigation_acceptance_radius,
        )
        pending = _PendingLinearInteraction(
            interaction, target, location, normalized_direction,
            navigation.route_points, navigation.navmesh_samples,
        )
        if navigation.state == "Failed":
            return InteractionStatus(
                state="Failed", kind=interaction.kind, target_name=target.name,
                error=navigation.error, navigation_state=navigation.state,
                approach_location=location, push_direction=normalized_direction,
            )
        prepare = library.PreparePull if is_pull else library.PreparePush
        prepared_value = prepare(
            Humanoid=self._get_humanoid_handle(humanoid),
            Target=self._get_interaction_target_handle(target),
            Spec=self._linear_spec(
                interaction, normalized_direction, humanoid.config.anim_transition),
            ApproachLocation=location,
            AcceptanceRadiusCm=interaction.navigation_acceptance_radius,
            as_dict=True,
        )
        prepared = _interaction_status_from_spear(prepared_value)
        if prepared.state == "Failed":
            self.cancel_navigation(humanoid)
            return prepared
        self._pending_interactions[humanoid] = pending
        return _approaching_status(pending, navigation)

    def interaction_status(self, humanoid: Humanoid) -> InteractionStatus:
        task = getattr(self, "_task_interactions", {}).get(humanoid)
        if task is not None:
            if isinstance(task, dict):
                interaction, target = task["interaction"], task["target"]
            else:
                interaction, target = task
            if (isinstance(interaction, HoiNavInteraction)
                    and interaction.normalized_playback_mode is HoiNavPlaybackMode.ORIGINAL):
                return self._hoi_nav_original_status(humanoid, task)
            if (isinstance(interaction, HoiNavInteraction)
                    and interaction.normalized_playback_mode
                    is HoiNavPlaybackMode.NAVIGATION):
                return self._hoi_nav_navigation_status(humanoid, task)
            if isinstance(interaction, DoorInteraction):
                door = self._get_interaction_target_handle(target)
                phase = task["phase"]
                if phase in {"approaching_staging", "approaching"}:
                    navigation = self.navigation_status(humanoid)
                    if navigation.state in {"Failed", "Cancelled"}:
                        self._task_interactions.pop(humanoid, None)
                        return InteractionStatus(
                            state="Failed", kind=interaction.kind, target_name=target.name,
                            error=navigation.error, navigation_state=navigation.state,
                            approach_location=task["approach"],
                            handle_location=task["handle_location"],
                        )
                    if navigation.state != "Reached":
                        return InteractionStatus(
                            state="Approaching", kind=interaction.kind, phase=phase,
                            target_name=target.name, navigation_state=navigation.state,
                            approach_location=task["approach"],
                            handle_location=task["handle_location"],
                            navigation_remaining_distance_cm=navigation.remaining_distance,
                            route_points=navigation.route_points,
                            navmesh_samples=navigation.navmesh_samples,
                        )
                    if phase == "approaching_staging":
                        navigation = self.navigate_to(
                            humanoid, task["approach"],
                            speed=interaction.navigation_speed_cm_per_second,
                            acceptance_radius=min(
                                interaction.navigation_acceptance_radius_cm, 1.0
                            ),
                        )
                        task["phase"] = "approaching"
                        task["route_points"] = navigation.route_points
                        task["navmesh_samples"] = navigation.navmesh_samples
                        if navigation.state in {"Failed", "Cancelled"}:
                            self._task_interactions.pop(humanoid, None)
                            return InteractionStatus(
                                state="Failed", kind=interaction.kind,
                                target_name=target.name, error=navigation.error,
                                navigation_state=navigation.state,
                                approach_location=task["approach"],
                                handle_location=task["handle_location"],
                            )
                        if navigation.state != "Reached":
                            return InteractionStatus(
                                state="Approaching", kind=interaction.kind,
                                phase="approaching", target_name=target.name,
                                navigation_state=navigation.state,
                                approach_location=task["approach"],
                                handle_location=task["handle_location"],
                                navigation_remaining_distance_cm=(
                                    navigation.remaining_distance
                                ),
                                route_points=navigation.route_points,
                                navmesh_samples=navigation.navmesh_samples,
                            )
                    return self._start_door_action(humanoid, task)
                if phase == "door_action":
                    native_value = self._get_interaction_library().GetInteractionStatus(
                        Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
                    )
                    native = _interaction_status_from_spear(native_value)
                    task["handle_location"] = _vector(
                        door.GetHandleWorldLocation(bBackSide=task["handle_back_side"])
                    )
                    if native.state == "Failed":
                        self._task_interactions.pop(humanoid, None)
                        return native
                    if native.phase in {"door_open", "door_closed"}:
                        self._get_interaction_library().StopInteraction(
                            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
                        )
                        if interaction.normalized_mode is DoorMode.CLOSE:
                            self._task_interactions.pop(humanoid, None)
                            return InteractionStatus(
                                state="Stopped", kind=interaction.kind,
                                phase="door_closed", target_name=target.name,
                                door_handle_press_alpha=native.door_handle_press_alpha,
                                door_open_angle_degrees=native.door_open_angle_degrees,
                            )
                        current = _vector(
                            self._get_humanoid_handle(humanoid).K2_GetActorLocation()
                        )
                        threshold_distance = math.hypot(
                            current["X"] - task["threshold_exit"]["X"],
                            current["Y"] - task["threshold_exit"]["Y"],
                        )
                        threshold_tolerance = min(
                            interaction.navigation_acceptance_radius_cm, 6.0
                        )
                        threshold_already_reached = (
                            threshold_distance <= threshold_tolerance
                        )
                        navigation = self.navigate_to(
                            humanoid,
                            task["crossing"] if threshold_already_reached
                            else task["threshold_exit"],
                            speed=interaction.doorway_speed_cm_per_second,
                            acceptance_radius=(
                                interaction.navigation_acceptance_radius_cm
                                if threshold_already_reached else threshold_tolerance
                            ),
                        )
                        if navigation.state in {"Failed", "Cancelled"}:
                            self._task_interactions.pop(humanoid, None)
                            return InteractionStatus(
                                state="Failed", kind=interaction.kind,
                                target_name=target.name,
                                error=("Door opened, but the mandatory doorway "
                                       f"threshold was unreachable: {navigation.error}"),
                                navigation_state=navigation.state,
                                approach_location=task["threshold_exit"],
                            )
                        task["phase"] = (
                            "crossing_exit" if threshold_already_reached
                            else "crossing_threshold"
                        )
                        return InteractionStatus(
                            state="Active", kind=interaction.kind,
                            phase=task["phase"], target_name=target.name,
                            navigation_state=navigation.state,
                            approach_location=(
                                task["crossing"] if threshold_already_reached
                                else task["threshold_exit"]
                            ),
                            navigation_remaining_distance_cm=navigation.remaining_distance,
                            route_points=navigation.route_points,
                            navmesh_samples=navigation.navmesh_samples,
                            door_handle_press_alpha=native.door_handle_press_alpha,
                            door_open_angle_degrees=native.door_open_angle_degrees,
                        )
                    return replace(
                        native,
                        state="Active",
                        kind=interaction.kind,
                        phase=native.phase,
                        target_name=target.name,
                        approach_location=task["approach"],
                        handle_location=task["handle_location"],
                        navigation_state="Reached",
                        error=(f"{native.phase}; wrist error L/R "
                               f"{native.left_hand_error_cm:.1f}/"
                               f"{native.right_hand_error_cm:.1f} cm"),
                    )
                if phase == "crossing_threshold":
                    navigation = self.navigation_status(humanoid)
                    if navigation.state in {"Failed", "Cancelled"}:
                        self._task_interactions.pop(humanoid, None)
                        return InteractionStatus(
                            state="Failed", kind=interaction.kind, target_name=target.name,
                            error=f"Doorway threshold traversal failed: {navigation.error}",
                            navigation_state=navigation.state,
                            approach_location=task["threshold_exit"],
                        )
                    if navigation.state == "Reached":
                        navigation = self.navigate_to(
                            humanoid, task["crossing"],
                            speed=interaction.doorway_speed_cm_per_second,
                            acceptance_radius=interaction.navigation_acceptance_radius_cm,
                        )
                        if navigation.state in {"Failed", "Cancelled"}:
                            self._task_interactions.pop(humanoid, None)
                            return InteractionStatus(
                                state="Failed", kind=interaction.kind,
                                target_name=target.name,
                                error=f"Doorway exit traversal failed: {navigation.error}",
                                navigation_state=navigation.state,
                                approach_location=task["crossing"],
                            )
                        task["phase"] = "crossing_exit"
                        return InteractionStatus(
                            state="Active", kind=interaction.kind,
                            phase="crossing_exit", target_name=target.name,
                            navigation_state=navigation.state,
                            approach_location=task["crossing"],
                            navigation_remaining_distance_cm=navigation.remaining_distance,
                            route_points=navigation.route_points,
                            navmesh_samples=navigation.navmesh_samples,
                        )
                    return InteractionStatus(
                        state="Active", kind=interaction.kind, phase=phase,
                        target_name=target.name, navigation_state=navigation.state,
                        approach_location=task["threshold_exit"],
                        navigation_remaining_distance_cm=navigation.remaining_distance,
                        route_points=navigation.route_points,
                        navmesh_samples=navigation.navmesh_samples,
                    )
                if phase == "crossing_exit":
                    navigation = self.navigation_status(humanoid)
                    if navigation.state in {"Failed", "Cancelled"}:
                        self._task_interactions.pop(humanoid, None)
                        return InteractionStatus(
                            state="Failed", kind=interaction.kind,
                            target_name=target.name,
                            error=f"Doorway exit traversal failed: {navigation.error}",
                            navigation_state=navigation.state,
                            approach_location=task["crossing"],
                        )
                    if navigation.state == "Reached":
                        self._task_interactions.pop(humanoid, None)
                        return InteractionStatus(
                            state="Stopped", kind=interaction.kind, phase="crossed",
                            target_name=target.name, navigation_state="Reached",
                            approach_location=task["crossing"],
                        )
                    return InteractionStatus(
                        state="Active", kind=interaction.kind, phase=phase,
                        target_name=target.name, navigation_state=navigation.state,
                        approach_location=task["crossing"],
                        navigation_remaining_distance_cm=navigation.remaining_distance,
                        route_points=navigation.route_points,
                        navmesh_samples=navigation.navmesh_samples,
                    )
            if isinstance(interaction, SitInteraction):
                if task.get("phase") == "approaching":
                    navigation = self.navigation_status(humanoid)
                    if navigation.state in {"Failed", "Cancelled"}:
                        self._task_interactions.pop(humanoid, None)
                        return InteractionStatus(
                            state="Failed", kind=interaction.kind,
                            target_name=target.name, error=navigation.error,
                            navigation_state=navigation.state,
                            approach_location=task["approach"],
                        )
                    if navigation.state != "Reached":
                        return InteractionStatus(
                            state="Approaching", kind=interaction.kind,
                            phase="approaching", target_name=target.name,
                            navigation_state=navigation.state,
                            approach_location=task["approach"],
                            navigation_remaining_distance_cm=navigation.remaining_distance,
                            route_points=navigation.route_points,
                            navmesh_samples=navigation.navmesh_samples,
                        )
                    self._align_sit_anchor(
                        humanoid, self._get_interaction_target_handle(target),
                        task["approach"],
                    )
                    self._start_sit_animation(humanoid, interaction)
                    task["phase"] = "sit_down"
                animation = self.animation_status(humanoid)
                seat = self._get_interaction_target_handle(target)
                measurement = self._measure_seat_pose(humanoid, seat)
                sit_end = float(
                    interaction.stand_start_position_seconds
                    if interaction.stand_start_position_seconds is not None
                    else interaction.pause_after_seconds or 0.0
                )
                elapsed = animation.action_elapsed_seconds
                if sit_end <= elapsed < sit_end + interaction.seated_hold_seconds:
                    task["seated_verified"] = bool(measurement["seated"])
                    phase = "seated"
                elif elapsed >= sit_end + interaction.seated_hold_seconds:
                    phase = "standing_up"
                else:
                    phase = "sit_down"
                state = "Active"
                error = animation.error
                if animation.state.lower() == "failed":
                    state = "Failed"
                elif (animation.state.lower() in {"completed", "idle", "stopped"}
                      or animation.state.lower() == "paused"):
                    if interaction.stand_up:
                        state = "Stopped" if (
                            task.get("seated_verified", False)
                            and measurement["stood_up"]
                        ) else "Failed"
                        phase = "stood_up" if state == "Stopped" else "standing_up"
                        if state == "Failed":
                            error = (
                                "Sit/stand sequence did not verify both supported sitting "
                                "and an upright final pose: "
                                f"{measurement}"
                            )
                    else:
                        state = "Stopped" if measurement["seated"] else "Failed"
                        phase = "seated" if state == "Stopped" else "sit_down"
                    # Retain a successful terminal Sit task so repeated status
                    # queries continue to report stood_up instead of exposing a
                    # stale native status from an earlier door interaction.
                    if state == "Failed":
                        self._task_interactions.pop(humanoid, None)
                return InteractionStatus(
                    state=state, kind=interaction.kind,
                    phase=phase,
                    target_name=target.name, error=error,
                )
        if humanoid in self._fetch_executions:
            return self._fetch_status(humanoid)
        native_value = self._get_interaction_library().GetInteractionStatus(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
        )
        native = _interaction_status_from_spear(native_value)
        pending = self._pending_interactions.get(humanoid)
        if pending is None:
            hoi_nav = self._hoi_nav_interactions.get(humanoid)
            if hoi_nav is not None:
                native = replace(native, kind=hoi_nav.kind)
                if native.state in {"Stopped", "Failed"}:
                    self._hoi_nav_interactions.pop(humanoid, None)
            return native
        if native.state in {"Active", "Stopped", "Failed"}:
            # StartLinearInteraction/StartCarryInternal already stop the AI
            # controller and character movement at this hand-off. Calling the
            # public navigation cancel here would also restore the pre-navigation
            # AnimInstance, replacing the interaction AnimInstance that UE just
            # installed and freezing its playback cursor at zero.
            self._pending_interactions.pop(humanoid, None)
            if isinstance(pending.interaction, HoiNavInteraction):
                native = replace(native, kind=pending.interaction.kind)
                if native.state in {"Stopped", "Failed"}:
                    self._hoi_nav_interactions.pop(humanoid, None)
            return native
        navigation = self.navigation_status(humanoid)
        manual_contact_limit = (
            30.0
            if (isinstance(pending.interaction, HoiNavInteraction)
                and pending.interaction.normalized_hold_direction
                    is CarryHoldDirection.SIDE
                and pending.interaction.side_palm_thickness_cm > 0.0)
            else 15.0
        )
        if (isinstance(pending.interaction, HoiNavInteraction)
                and navigation.state == "Failed"
                and navigation.error
                    == "Path following stopped before reaching destination"
                and navigation.remaining_distance <= manual_contact_limit):
            # The native carry component intentionally stops AI path following
            # inside its contact zone and finishes the stance with swept actor
            # motion.  That Idle transition is an expected hand-off, not a
            # failed route.  Keep the prepared component alive until it reports
            # Active (or its own contact/collision failure).
            return replace(
                _approaching_status(pending, navigation),
                navigation_state="ManualContact", error="",
            )
        if navigation.state in {"Failed", "Cancelled"}:
            self._pending_interactions.pop(humanoid, None)
            self._hoi_nav_interactions.pop(humanoid, None)
            self._get_interaction_library().StopInteraction(
                Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
            )
            return InteractionStatus(
                state="Failed" if navigation.state == "Failed" else "Stopped",
                kind=pending.interaction.kind,
                mode=pending.interaction.normalized_mode.value,
                target_name=pending.target.name,
                error=navigation.error, navigation_state=navigation.state,
                approach_location=pending.approach_location,
                push_direction=pending.push_direction,
            )
        if (navigation.state == "Reached"
                and isinstance(pending.interaction, HoiNavInteraction)):
            # The source component supports an automatic Prepared -> Active
            # hand-off in TickComponent, but packaged plugin binaries can lag
            # that source implementation.  HoiNav owns this boundary explicitly:
            # start the native three-phase carry only after NavMesh arrival.
            interaction = pending.interaction
            transition_seconds = interaction.resolved_transition_seconds(
                humanoid.config.anim_transition)
            native = _interaction_status_from_spear(
                self._get_interaction_library().StartCarry(
                    Humanoid=self._get_humanoid_handle(humanoid),
                    Target=self._get_interaction_target_handle(pending.target),
                    Spec=self._carry_spec(
                        interaction, transition_seconds,
                        humanoid.config.turn_rate_degrees_per_second),
                    as_dict=True,
                )
            )
            self._pending_interactions.pop(humanoid, None)
            native = replace(native, kind=interaction.kind)
            if native.state in {"Stopped", "Failed"}:
                self._hoi_nav_interactions.pop(humanoid, None)
            return native
        return _approaching_status(pending, navigation)

    def stop_interaction(self, humanoid: Humanoid) -> InteractionStatus:
        hoi_nav = self._hoi_nav_interactions.pop(humanoid, None)
        task = self._task_interactions.pop(humanoid, None)
        if task is not None:
            if isinstance(task, dict):
                interaction, target = task["interaction"], task["target"]
            else:
                interaction, target = task
            if isinstance(interaction, SitInteraction):
                self.stop_animation(humanoid)
            elif (isinstance(interaction, HoiNavInteraction)
                  and interaction.normalized_playback_mode is HoiNavPlaybackMode.ORIGINAL):
                self.stop_animation(humanoid)
            elif (isinstance(interaction, HoiNavInteraction)
                  and interaction.normalized_playback_mode
                  is HoiNavPlaybackMode.NAVIGATION):
                if task.get("phase") == "navigate":
                    self.clear_navigation_upper_body_overlay(
                        humanoid,
                        blend_out_seconds=interaction.resolved_transition_seconds(
                            humanoid.config.anim_transition),
                    )
                    self.cancel_navigation(humanoid)
                else:
                    self.stop_animation(humanoid)
            elif isinstance(interaction, DoorInteraction):
                if task.get("phase") == "door_action":
                    self._get_interaction_library().StopInteraction(
                        Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
                    )
                self.cancel_navigation(humanoid)
            return InteractionStatus(
                state="Stopped", kind=interaction.kind, target_name=target.name,
            )
        if humanoid in self._fetch_executions:
            return self._stop_fetch(humanoid)
        pending = self._pending_interactions.pop(humanoid, None)
        if pending is not None:
            self.cancel_navigation(humanoid)
        value = self._get_interaction_library().StopInteraction(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
        )
        status = _interaction_status_from_spear(value)
        return replace(status, kind=hoi_nav.kind) if hoi_nav is not None else status
