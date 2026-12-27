"""Solve HoiNav timing and routes from source tracks without a simulator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.humanoid import HumanoidConfig
from moveanyx.replay.tracks import normalize_replay_embodiment, replay_object_indices, replay_track_role


class HoiNavEmbodiment(str, Enum):
    SMPLX = "smplx"
    G1 = "g1"


@dataclass(frozen=True)
class HoiNavReplayPlan:
    embodiment: HoiNavEmbodiment | str
    ground_route_cm: np.ndarray
    humanoid_ground_route_cm: np.ndarray
    actor_navigation_route_cm: np.ndarray
    mesh_root_offsets_actor_cm: np.ndarray
    desired_centres_cm: np.ndarray
    actor_locations_cm: np.ndarray
    actor_yaw_degrees: np.ndarray
    world_root_yaw_degrees: np.ndarray
    source_progress: np.ndarray
    source_frames: np.ndarray
    source_blend_frames: np.ndarray
    source_blend_alpha: np.ndarray
    route_distance_cm: float
    walking_speed_cm_s: float
    walking_time_seconds: float
    playback_rate: float
    loop_count: float
    complete_loops: int
    partial_loop_fraction: float
    transition_seconds: float
    arrival_transition_seconds: float = 0.0
    track_role: str = "source"
    approach: dict | None = None

    @property
    def embodiment_name(self) -> str:
        return normalize_replay_embodiment(self.embodiment)

    @property
    def total_distance_cm(self) -> float:
        """Backward-compatible name for the solved humanoid route length."""
        return self.route_distance_cm


def _rotate_xy(values: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    value = np.asarray(values, dtype=float)
    result = value.copy()
    result[..., 0] = c * value[..., 0] - s * value[..., 1]
    result[..., 1] = s * value[..., 0] + c * value[..., 1]
    return result


def _placed_replay_reference(points, yaw, location, offset):
    """Place source points after actor-local task/root compensation, in cm."""
    return _rotate_xy(np.asarray(points) + np.asarray(offset), yaw) + np.asarray(location)


def _rotate_xy_frames(values: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Rotate one XYZ value per frame by one yaw angle per frame."""
    value = np.asarray(values, dtype=float)
    angles = np.asarray(yaw, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3 or angles.shape != (len(value),):
        raise ValueError("per-frame XY rotation needs values (T, 3) and yaw (T,)")
    c, s = np.cos(angles), np.sin(angles)
    result = value.copy()
    result[:, 0] = c * value[:, 0] - s * value[:, 1]
    result[:, 1] = s * value[:, 0] + c * value[:, 1]
    return result


def _object_geometry_centres_cm(
    manifest: Mapping[str, Any], target_poses: np.ndarray, role: str,
) -> np.ndarray:
    """Return an object's animated AABB centre, not its tracking origin.

    HiPHI object tracks use a capture origin that need not coincide with the
    mesh centre.  Task start/end positions are explicitly geometry centres, so
    routing the tracking origin would translate the shared humanoid actor by
    that local-origin offset and sink or float its feet.
    """
    meshes = list(manifest.get("target_meshes", ()))
    matches = [index for index in replay_object_indices(manifest) if meshes[index].get("role") == role]
    if len(matches) != 1:
        raise ValueError(f"replay needs exactly one {role} route anchor")
    index = matches[0]
    vertices = np.asarray(meshes[index].get("vertices", ()), dtype=float)
    poses = np.asarray(target_poses, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError(f"replay {role} mesh has no finite XYZ vertices")
    if not np.isfinite(vertices).all():
        raise ValueError(f"replay {role} mesh has non-finite vertices")
    if poses.ndim != 3 or poses.shape[1] != len(meshes) or poses.shape[2] != 7:
        raise ValueError("replay target poses do not match manifest meshes")
    local_centre = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    pose = poses[:, index]
    rotated = Rotation.from_quat(pose[:, 3:]).apply(
        np.broadcast_to(local_centre, (len(pose), 3)).copy()
    )
    # g1_transforms.bin stores both object roles in the shared target replay
    # scene. source_offset_cm applies only to the SMPL-X skeletal component;
    # both object tracks receive target_offset_cm in G1ReplayActor.
    offset = np.asarray(manifest.get("target_offset_cm", (0., 0., 0.)), dtype=float)
    return pose[:, :3] + rotated + offset


def _validated_route_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    route = np.asarray(points, dtype=float)
    if route.ndim != 2 or route.shape[0] < 2 or route.shape[1] != 3:
        raise ValueError("route_waypoints_cm must contain at least two XYZ points")
    if not np.isfinite(route).all():
        raise ValueError("route_waypoints_cm must contain finite coordinates")
    lengths = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
    if np.any(lengths <= 1e-6):
        raise ValueError("consecutive route waypoints must differ in XY")
    return route


def _sample_polyline(route: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Sample an XYZ polyline by XY arc length."""
    segment_lengths = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment_lengths)]
    values = np.clip(np.asarray(distances, dtype=float), 0.0, cumulative[-1])
    indices = np.searchsorted(cumulative[1:], values, side="right")
    indices = np.minimum(indices, len(segment_lengths) - 1)
    local = (values - cumulative[indices]) / segment_lengths[indices]
    return route[indices] + local[:, None] * (route[indices + 1] - route[indices])


def _heading_segments(route: np.ndarray) -> np.ndarray:
    """Measure yaw between real bends, independent of straight-line sampling."""
    xy = route[:, :2]
    steps = np.diff(xy, axis=0)
    if len(steps) < 2:
        return steps
    # A change in elevation can be a required waypoint even on a straight
    # heading. Keep the original polyline for positions and heights.
    unit = steps / np.linalg.norm(steps, axis=1, keepdims=True)
    changes = np.linalg.norm(np.diff(unit, axis=0), axis=1) > 1.e-10
    return np.diff(xy[np.r_[True, changes, True]], axis=0)


def _turn_spans(lengths, turns, radius_cm):
    # Split the arc swept by the pelvis about the load between both legs
    # of a bend. The turn must still fit between adjacent corners.
    lookahead = np.clip(.08 * lengths.sum(), 10., 35.)
    return np.minimum(np.maximum(lookahead, .5 * radius_cm * np.abs(turns)),
                      .5 * np.minimum(lengths[:-1], lengths[1:]))


def _polyline_yaw(route: np.ndarray, distances: np.ndarray, *, radius_cm: float = 0.) -> np.ndarray:
    """Turn through each waypoint with continuous angular velocity and acceleration."""
    def rounded_ramp(x, width):
        # A triangular window rounds the ends of the linear tangent blend
        # while retaining its timing and slope away from the endpoints.
        u = np.clip(x / width, -1., 1.)
        edge = width * ((u + 1.)**3 - 2. * np.maximum(u, 0.)**3) / 6.
        return np.where(x >= width, x, edge)

    segments = _heading_segments(route)
    lengths = np.linalg.norm(segments, axis=1)
    corners = np.cumsum(lengths)
    headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    distances = np.asarray(distances, dtype=float)
    yaw = np.full(distances.shape, headings[0])
    turns = np.diff(headings)
    for index, (turn, span) in enumerate(zip(turns, _turn_spans(lengths, turns, radius_cm))):
        blend = .24 * span
        offset = distances - corners[index]
        t = (rounded_ramp(offset + span, blend) - rounded_ramp(offset - span, blend)) / (2. * span)
        # Interpolate angles on the unwrapped arc. Blending unit vectors
        # creates a large angular-speed spike as tangents approach opposition.
        yaw += turn * t
    return yaw


def _route_progress_from_roots(roots: np.ndarray) -> np.ndarray:
    """Return monotonic locomotion progress without counting manipulation sway.

    Lift and place motions often move the pelvis backwards or sideways before
    locomotion starts. Accumulated XY distance incorrectly treats that motion
    as route travel and moves the entire replay actor, including a supported
    object. Projecting onto the clip's net travel direction and taking the
    running maximum keeps those authored approach motions local to the replay.
    """
    root_xy = np.asarray(roots, dtype=float)[:, :2]
    net = root_xy[-1] - root_xy[0]
    travel = float(np.linalg.norm(net))
    if travel <= 1e-6:
        return np.linspace(0.0, 1.0, len(root_xy))
    projected = (root_xy - root_xy[0]) @ (net / travel)
    forward = np.maximum.accumulate(np.clip(projected, 0.0, travel))
    # The last sample projects to exactly ``travel`` up to floating-point
    # precision. Assign it explicitly so the requested goal is exact.
    forward[-1] = travel
    return forward / travel


def _handoff_offsets(centres, bounds, yaw):
    """World offsets from the requested endpoints to the moving interval."""
    return _rotate_xy_frames(centres[list(bounds)] - centres[[0, -1]], yaw)


def _transport_paths(ground_xy, progress, yaw, pelvis_from_object, handoff):
    """Use the same moving load and pelvis reference for timing and support."""
    load = ground_xy
    if handoff is not None:
        start, end = _handoff_offsets(*handoff, yaw[[0, -1]])[:, :2]
        load = load + start + progress[:, None] * (end - start)
    offset = np.broadcast_to(np.r_[pelvis_from_object, 0.], (len(yaw), 3))
    return load, load + _rotate_xy_frames(offset, yaw)[:, :2]


def _carry_corner_pace(route: np.ndarray, pelvis_from_object: np.ndarray, source_heading: float,
                       *, handoff=None, fixed_time=False):
    """Return route, time and gait distances in the same sampling order."""
    tangents = _heading_segments(route)
    lengths = np.linalg.norm(tangents, axis=1)
    boundaries = np.r_[0., np.cumsum(lengths)]
    # A fixed centimetre grid undersamples a tight corner when the body
    # sweeps a large arc about a short object segment. Allocate samples
    # in proportion to the angular sweep, independent of route length.
    turns = np.abs(np.diff(np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))))
    radius = float(np.linalg.norm(pelvis_from_object))
    spans = _turn_spans(lengths, turns, radius)
    samples = [boundaries]
    for i, (angle, span) in enumerate(zip(turns, spans)):
        # Cover both rounded ends of the ramp, including short segments.
        count = max(48, int(math.ceil(256. * angle)))
        if angle > 0.:
            # The exact centre already belongs to boundaries. Sampling each
            # half separately avoids a second, nearly coincident reversal.
            half = np.linspace(0., 1.24 * span, count + 1)[1:]
            samples.extend((boundaries[i + 1] - half, boundaries[i + 1] + half))
    distance = np.unique(np.concatenate(samples))
    yaw = _polyline_yaw(route, distance, radius_cm=radius) - source_heading
    load, carrier = _transport_paths(
        _sample_polyline(route, distance)[:, :2], distance / distance[-1],
        yaw, pelvis_from_object, handoff,
    )
    load_steps = np.linalg.norm(np.diff(load, axis=0), axis=1)
    carrier_steps = np.linalg.norm(np.diff(carrier, axis=0), axis=1)
    # The length of the mean of the two unit tangents is cos(turn / 2).
    # Use this as a speed fraction at the waypoint. Interpolate squared
    # speed over distance for a finite braking interval, even on a reversal.
    speed = np.ones_like(distance)
    for centre, angle, span in zip(boundaries[1:-1], turns, spans):
        lo, hi = np.searchsorted(distance, [centre - span, centre + span])
        fraction = np.minimum(1., np.abs(distance[lo:hi] - centre) / span)
        corner = math.cos(.5 * angle)
        speed[lo:hi] = np.sqrt(corner**2 + (1. - corner**2) * fraction)
    # Preserve the requested route budget. Turns or an outward handoff
    # may require extra time. Pickup and placement never consume gait cycles.
    travel = np.maximum(load_steps, carrier_steps)
    increments = 2. * np.maximum(np.diff(distance), travel) / (speed[:-1] + speed[1:])
    phase_steps = load_steps if fixed_time else carrier_steps
    return distance, np.r_[0., np.cumsum(increments)], np.r_[0., np.cumsum(phase_steps)]


def _sample_frames(values: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Linearly sample a per-frame numeric array at fractional frame indices."""
    source = np.asarray(values, dtype=float)
    samples = np.clip(np.asarray(frames, dtype=float), 0.0, len(source) - 1.0)
    lower = np.floor(samples).astype(int)
    upper = np.minimum(lower + 1, len(source) - 1)
    alpha = samples - lower
    return source[lower] * (1.0 - alpha).reshape((-1,) + (1,) * (source.ndim - 1)) \
        + source[upper] * alpha.reshape((-1,) + (1,) * (source.ndim - 1))


def _public_object_poses_from_state(
    state: Mapping[str, Any], *, object_pose_index: Mapping[str, int],
    location_cm: Sequence[float], yaw_degrees: float,
) -> np.ndarray:
    """Return backend object poses as public UE XYZ-cm + XYZW rows.

    SPEAR returns dense public poses. Isaac's G1 replay returns role-tagged
    world poses in metres/WXYZ, so remove its placement transform and reflect
    back to the public UE basis before validation or tracing.
    """
    raw = state.get("object_poses", ())
    if not isinstance(raw, (list, tuple)) or not raw or not isinstance(raw[0], Mapping):
        return np.asarray(raw, dtype=float)

    result = np.full((len(object_pose_index), 7), np.nan, dtype=float)
    reflection = np.diag((1.0, -1.0, 1.0))
    location = np.asarray(location_cm, dtype=float)
    yaw = math.radians(float(yaw_degrees))
    unplace_rotation = Rotation.from_euler("z", yaw)
    for item in raw:
        role = str(item.get("role", ""))
        index = object_pose_index.get(role)
        if index is None:
            continue
        if "pose" in item:
            pose = np.asarray(item["pose"], dtype=float)
            if pose.shape == (7,):
                result[index] = pose
            continue
        position_m = np.asarray(item.get("position_m", ()), dtype=float)
        orientation_wxyz = np.asarray(item.get("orientation_wxyz", ()), dtype=float)
        if position_m.shape != (3,) or orientation_wxyz.shape != (4,):
            continue
        # Isaac: F*location + Rz(-yaw)*F*object. Undo placement, then
        # convert metres and the reflected Y basis back to public UE units.
        local_isaac = unplace_rotation.apply(
            position_m - reflection @ (location / 100.0)
        )
        public_position = reflection @ local_isaac * 100.0
        world_rotation = Rotation.from_quat(orientation_wxyz[[1, 2, 3, 0]])
        local_isaac_rotation = unplace_rotation * world_rotation
        public_rotation = Rotation.from_matrix(
            reflection @ local_isaac_rotation.as_matrix() @ reflection
        ).as_quat()
        result[index] = np.concatenate((public_position, public_rotation))
    return result


def _sample_poses(values: np.ndarray, frame: float) -> np.ndarray:
    """Sample XYZ+XYZW quaternion poses using linear translation and SLERP."""
    poses = np.asarray(values, dtype=float)
    sample = float(np.clip(frame, 0.0, len(poses) - 1.0))
    lower = int(math.floor(sample)); upper = min(lower + 1, len(poses) - 1)
    alpha = sample - lower
    result = poses[lower].copy()
    result[..., :3] = poses[lower, ..., :3] * (1.0 - alpha) + poses[upper, ..., :3] * alpha
    q0 = poses[lower, ..., 3:7].copy(); q1 = poses[upper, ..., 3:7].copy()
    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dots < 0.0, -q1, q1); dots = np.abs(dots)
    theta = np.arccos(np.clip(dots, -1.0, 1.0))
    sin_theta = np.sin(theta)
    linear = sin_theta < 1e-6
    w0 = np.where(linear, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / np.maximum(sin_theta, 1e-12))
    w1 = np.where(linear, alpha, np.sin(alpha * theta) / np.maximum(sin_theta, 1e-12))
    quaternion = w0 * q0 + w1 * q1
    quaternion /= np.maximum(np.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12)
    result[..., 3:7] = quaternion
    return result


def _blend_frames(
    values: np.ndarray, frames_a: np.ndarray, frames_b: np.ndarray,
    blend_alpha: np.ndarray,
) -> np.ndarray:
    """Sample two numeric tracks and blend their values elementwise."""
    a = _sample_frames(values, frames_a)
    b = _sample_frames(values, frames_b)
    alpha = np.asarray(blend_alpha, dtype=float).reshape(
        (-1,) + (1,) * (a.ndim - 1)
    )
    return a * (1.0 - alpha) + b * alpha


def _skeletal_reference_sample(state, frame_a, frame_b, alpha):
    """Match UE float UFUNCTION inputs and FTransform::Blend endpoint snapping."""
    a = float(np.float32(state.get("source_sample_a", frame_a)))
    b = float(np.float32(state.get("source_sample_b", frame_b)))
    weight = float(np.float32(state.get("blend_alpha", alpha)))
    # UE Core Math/VectorRegister.h: ZERO_ANIMWEIGHT_THRESH.
    if abs(weight) <= 1.e-5:
        weight = 0.
    elif abs(weight-1.) <= 1.e-5:
        weight = 1.
    return a, b, weight


def _blend_pose_sample(
    values: np.ndarray, frame_a: float, frame_b: float, blend_alpha: float,
) -> np.ndarray:
    """Sample and blend two XYZ+XYZW pose arrays."""
    a = _sample_poses(values, frame_a)
    b = _sample_poses(values, frame_b)
    alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    result = a.copy()
    result[..., :3] = a[..., :3] * (1.0 - alpha) + b[..., :3] * alpha
    q0 = a[..., 3:7].copy(); q1 = b[..., 3:7].copy()
    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dots < 0.0, -q1, q1); dots = np.abs(dots)
    theta = np.arccos(np.clip(dots, -1.0, 1.0))
    sin_theta = np.sin(theta)
    linear = sin_theta < 1e-6
    w0 = np.where(
        linear, 1.0 - alpha,
        np.sin((1.0 - alpha) * theta) / np.maximum(sin_theta, 1e-12),
    )
    w1 = np.where(
        linear, alpha,
        np.sin(alpha * theta) / np.maximum(sin_theta, 1e-12),
    )
    quaternion = w0 * q0 + w1 * q1
    quaternion /= np.maximum(
        np.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12,
    )
    result[..., 3:7] = quaternion
    return result


def _blend_pose_frames(
    values: np.ndarray, frames_a: np.ndarray, frames_b: np.ndarray,
    blend_alpha: np.ndarray,
) -> np.ndarray:
    """Sample two pose tracks and blend each pair on the shortest rotation arc."""
    return np.stack([
        _blend_pose_sample(values, frame_a, frame_b, alpha)
        for frame_a, frame_b, alpha in zip(
            np.asarray(frames_a, dtype=float),
            np.asarray(frames_b, dtype=float),
            np.asarray(blend_alpha, dtype=float),
        )
    ])


def _support_ground_offset_cm(
    ankle_poses: Sequence[np.ndarray], ground_z_cm: Sequence[float],
) -> float:
    """Return the closest foot-to-own-ground signed height residual.

    The two ankle joints do not necessarily have the same pivot height when
    their soles touch the floor (for example, because their authored foot
    rotations differ).  Comparing the lower ankle against the lower of both
    calibration heights therefore reports a false lift whenever the other
    foot is swinging.  Measure each ankle against its own calibrated contact
    height, then select the supporting foot by the smallest absolute residual.
    """
    if len(ankle_poses) != len(ground_z_cm) or not ankle_poses:
        raise ValueError("ankle poses and ground heights must be non-empty pairs")
    residuals = [
        float(np.asarray(pose, dtype=float)[2]) - float(ground_z)
        for pose, ground_z in zip(ankle_poses, ground_z_cm)
    ]
    return min(residuals, key=abs)


def _phase_schedule(
    manifest: Mapping[str, Any], route_distance_cm: float,
    *, walking_speed_cm_s: float | None, walking_time_seconds: float | None,
    transition_seconds: float,
    carry_loop_frames: tuple[int, int] | None = None,
    replay_root_poses: np.ndarray | None = None,
    arrival_transition_seconds: float | None = None,
    carry_phase_follows_distance: bool = False,
    carry_pace: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    phase_reference: np.ndarray | None = None,
    endpoint_density: np.ndarray | None = None,
    source_walk=None,
    continuous_search_carry: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Mapping[str, float | np.ndarray]]:
    """Build source-pose blends and route-distance samples for staged HoiNav."""
    frames = int(manifest.get("frames", len(manifest["root_centres"])))
    fps = float(manifest.get("fps", 30.0))
    phases = manifest.get("hoi_nav_phases")
    if not isinstance(phases, Mapping):
        native_duration = (frames - 1) / fps
        native_speed = route_distance_cm / max(native_duration, 1.0e-9)
        desired_speed = (
            route_distance_cm / float(walking_time_seconds)
            if walking_time_seconds is not None else
            float(walking_speed_cm_s)
            if walking_speed_cm_s is not None else native_speed
        )
        duration = route_distance_cm / desired_speed
        output_frames = max(2, int(round(duration * fps)) + 1)
        phase = np.linspace(0.0, frames - 1.0, output_frames)
        source = np.floor(phase)
        source_blend = np.minimum(source + 1.0, frames - 1.0)
        source_alpha = phase - source
        native_progress = _route_progress_from_roots(
            np.asarray(manifest["root_centres"], dtype=float)
        )
        distance = np.interp(
            phase, np.arange(frames, dtype=float), native_progress,
        ) * route_distance_cm
        return source, source_blend, source_alpha, distance, {
            "walking_speed_cm_s": desired_speed,
            "walking_time_seconds": duration,
            "playback_rate": native_duration / duration,
            "loop_count": 1.0,
            "complete_loops": 1,
            "partial_loop_fraction": 0.0,
            "transition_seconds": 0.0,
            "arrival_transition_seconds": 0.0,
        }

    lift_start, carry_start = map(int, phases["lift"])
    carry_check, carry_end = map(int, phases["carry"])
    place_start, place_end = map(int, phases["place"])
    if not (lift_start == 0 and carry_start == carry_check
            and carry_end == place_start and place_end == frames
            and 0 < carry_start < carry_end < frames):
        raise ValueError(f"invalid hoi_nav_phases metadata: {phases}")
    roots = np.asarray(manifest["root_centres"], dtype=float)
    loop_start, loop_end = (
        (carry_start, carry_end) if carry_loop_frames is None
        else tuple(map(int, carry_loop_frames))
    )
    if not (carry_start <= loop_start < loop_end <= carry_end):
        raise ValueError(
            "carry_loop_frames must stay inside the authored carry phase "
            f"[{carry_start}, {carry_end}]"
        )
    # Count strides in the same coordinates as the planned distance. A load
    # can move farther than the hips while the arms extend or the trunk bends.
    reference = roots[loop_start:loop_end + 1, :2]
    if phase_reference is not None:
        moving = phase_reference[loop_start:loop_end + 1, :2]
        if np.linalg.norm(moving[-1] - moving[0]) > 1.e-6:
            reference = moving
    authored_steps = np.diff(reference, axis=0)
    authored_distance = float(np.linalg.norm(authored_steps, axis=1).sum())
    if authored_distance <= 1e-6:
        raise ValueError("HoiNav carry phase has no usable authored travel distance")
    native_duration = (loop_end - loop_start) / fps
    native_speed = (
        authored_distance / native_duration
    )
    desired_speed = (
        route_distance_cm / float(walking_time_seconds)
        if walking_time_seconds is not None else
        float(walking_speed_cm_s) if walking_speed_cm_s is not None else native_speed
    )
    speed_limited = carry_pace is not None and walking_time_seconds is None
    duration = route_distance_cm / desired_speed
    if carry_pace is not None:
        pace_distance, elapsed_distance, carrier_distance = carry_pace
        if speed_limited:
            duration = elapsed_distance[-1] / desired_speed
    if duration <= 0.0:
        raise ValueError("HoiNav route needs a positive walking duration")
    if source_walk is not None:
        if (carry_loop_frames is not None or
                (source_walk.start, source_walk.stop) != (carry_start, carry_end)):
            raise ValueError("Source walk must own exactly the authored transport window")
        reference = phase_reference if phase_reference is not None else roots
        requested = duration if walking_speed_cm_s is not None else walking_time_seconds
        source, blend, alpha, shift_xy, seconds, intervals, extra = source_walk.compose(
            frames, route_distance_cm, fps, requested)
        # Keep a single continuous track for both the route clock and placement.
        # The raw samples are still needed to cancel the native actor transform.
        path = _blend_frames(reference, source, blend, alpha)
        path[:, :2] += shift_xy
        suffix = frames - 1 - carry_end
        travel = path[carry_start:len(path)-suffix]
        if np.linalg.norm(travel[-1, :2] - travel[0, :2]) <= 1.e-6:
            raise ValueError("No translation during the transport phase")
        progress = np.pad(_route_progress_from_roots(travel), (carry_start, suffix), mode="edge")
        distance = (progress * route_distance_cm if carry_pace is None else
                    np.interp(progress * elapsed_distance[-1], elapsed_distance, pace_distance))
        return source, blend, alpha, distance, dict(
            walk_path_cm=path, walking_speed_cm_s=route_distance_cm/seconds, walking_time_seconds=seconds,
            playback_rate=intervals/(fps*seconds), loop_count=1+extra, complete_loops=1+extra,
            partial_loop_fraction=0., transition_seconds=0., arrival_transition_seconds=0.,
            carry_start=carry_start, carry_end=carry_end,
            authored_carry_start=carry_start, authored_carry_end=carry_end)
    from moveanyx.hoi.planning.interaction_time import endpoint_samples
    density = np.ones(frames-1,dtype=int) if endpoint_density is None else np.asarray(endpoint_density)
    if (density.shape != (frames-1,) or not np.issubdtype(density.dtype,np.integer)
            or (density < 1).any() or (density[carry_start:carry_end] != 1).any()):
        raise ValueError("Expected positive integral subdivisions only outside travel")
    lift = endpoint_samples(lift_start, carry_start, density, include_start=True)
    # Both endpoints are sampled: N frame intervals require N+1 samples.
    intervals = math.ceil(duration * fps - 1.e-9) if speed_limited else round(duration * fps)
    carry_frames = max(2, int(intervals) + 1)
    step_distance = np.linspace(0.0, route_distance_cm, carry_frames, endpoint=True)
    route_distance = step_distance
    if carry_pace is not None:
        # A fixed-duration action keeps a uniform gait clock over the moving
        # segment. A speed limit lets the gait follow the carrier around bends.
        route_distance = np.interp(
            np.linspace(0., elapsed_distance[-1], carry_frames), elapsed_distance, pace_distance)
        if speed_limited:
            step_distance = np.interp(route_distance, pace_distance, carrier_distance)
        else:
            step_distance = np.linspace(0., carrier_distance[-1], carry_frames)
    step_total = step_distance[-1]
    if walking_time_seconds is not None and step_total > 1.e-6:
        desired_speed = step_total / duration
    playback_rate = desired_speed / native_speed
    loop_count = step_total / authored_distance
    complete = int(math.floor(loop_count + 1e-9))
    partial = max(0.0, loop_count - complete)
    loop_intervals = loop_end - loop_start
    source_phase = np.linspace(0., 1., loop_intervals + 1)
    if carry_phase_follows_distance:
        # A fixed route speed needs a variable source rate during weight
        # transfer. Match against the clip's measured forward displacement
        # so route advance does not pull a grounded foot through its plant.
        travel = _route_progress_from_roots(reference)
        advance = np.maximum(np.diff(travel), .33 / loop_intervals)
        source_phase = np.r_[0., np.cumsum(advance) / advance.sum()]
    source_axis = np.arange(loop_start, loop_end + 1, dtype=float)
    if continuous_search_carry:
        # A capture can disable backend animation transitions without opting
        # out of source-clock continuity on a route composed by Search.
        transition_seconds = max(transition_seconds, .4)
        arrival_transition_seconds = max(arrival_transition_seconds or 0.0, transition_seconds)
    transition_distance = min(desired_speed * transition_seconds, authored_distance * .45)
    # Resolve a partial seam on either side of a full stride. Only the
    # gait clock changes. Route samples and arrival time stay fixed.
    nearest = round(loop_count)
    residual = abs(step_total - nearest * authored_distance)
    if phase_reference is not None:
        # Reach and stance change the distance moved by the grasped object.
        # If the requested time fits the same whole cycles, keep their final
        # support phase instead of splicing in a fractional step at arrival.
        residual = min(residual, abs(duration - nearest * native_duration) * native_speed)
    if carry_phase_follows_distance and nearest > 0 and residual < .5 * transition_distance:
        complete, loop_count, partial = nearest, float(nearest), 0.
        step_total = complete * authored_distance
        step_distance = step_distance * (step_total / step_distance[-1])
    cycle_distance = np.mod(step_distance / authored_distance, 1.)
    if complete and abs(step_total - complete * authored_distance) <= 1.e-6:
        # No following cycle at the last sample. The arrival blend must
        # start from the end of the completed stride, not from its start.
        cycle_distance[-1] = 1.
    source_carry = np.interp(cycle_distance, source_phase, source_axis)
    blend_carry = source_carry.copy()
    blend_alpha = np.zeros(carry_frames, dtype=float)
    # Cross-fade every loop seam instead of wrapping the source frame abruptly.
    applied_transition = 0.0
    if transition_seconds > 0.0 and carry_frames > 1:
        for boundary_index in range(1, complete + 1):
            boundary = boundary_index * authored_distance
            if boundary >= step_total - 1e-6:
                break
            if carry_phase_follows_distance:
                # The load still moves during a gait crossover. Keep both
                # poses advancing, easing the outgoing clip to its end and
                # joining the incoming clip at its ordinary playback rate.
                radius = min(.5 * transition_distance, .5 * (step_total - boundary))
                start, stop = boundary - radius, boundary + radius
                if stop <= start:
                    continue
                mask = (step_distance >= start) & (step_distance <= stop)
                u = (step_distance[mask] - start) / (stop - start)
                tail = 1. - radius / authored_distance * np.square(1. - u)
                head = radius / authored_distance * np.square(u)
                source_carry[mask] = np.interp(tail, source_phase, source_axis)
                blend_carry[mask] = np.interp(head, source_phase, source_axis)
                blend_alpha[mask] = u * u * (3. - 2. * u)
                continue

            # Legacy staged replays cross-fade to the carry-start pose.
            start_distance = boundary - transition_distance
            mask = ((step_distance >= start_distance)
                    & (step_distance <= boundary))
            u = np.clip(
                (step_distance[mask] - start_distance)
                / max(transition_distance, 1e-9), 0.0, 1.0,
            )
            blend_carry[mask] = float(loop_start)
            blend_alpha[mask] = u * u * (3.0 - 2.0 * u)

        if loop_start != carry_start:
            # Blend from the authored pickup hand-off into the selected stable
            # sub-window without playing the intervening high-turn frames.
            entry_distance = min(step_total, transition_distance)
            entry_mask = step_distance <= entry_distance
            entry_u = np.clip(
                step_distance[entry_mask] / max(entry_distance, 1e-9),
                0.0, 1.0,
            )
            source_carry[entry_mask] = float(carry_start)
            blend_carry[entry_mask] = np.minimum(
                loop_end - 1.,
                np.interp(step_distance[entry_mask] / authored_distance, source_phase, source_axis),
            )
            blend_alpha[entry_mask] = entry_u * entry_u * (3.0 - 2.0 * entry_u)
            if blend_alpha[-1] >= 1. - 1.e-9:
                source_carry[-1] = blend_carry[-1]
                blend_alpha[-1] = 0.
        applied_transition = min(transition_seconds, duration)
    else:
        source_carry[-1] = float(place_start)
        blend_carry[-1] = float(place_start)
    # Do not blend into the place pose while the character is still walking.
    # With object-anchored routing, changing the object-to-body offset during
    # that final path segment makes the root solver compensate by moving the
    # humanoid at several times the requested navigation speed.  Finish the
    # route on the natural carry pose, then cross-fade at the stationary
    # arrival pose.  The source carry pose is held as pose A while pose B moves
    # to the adjacent place-start frame; the following place frames therefore
    # continue at the clip's authored rate without a frame skip.
    arrival_duration = max(
        0.0,
        float(transition_seconds if arrival_transition_seconds is None
              else arrival_transition_seconds),
    )
    if replay_root_poses is not None and transition_seconds > 0.0:
        root_poses = np.asarray(replay_root_poses, dtype=float)
        if root_poses.shape != (frames, 7) or not np.isfinite(root_poses).all():
            raise ValueError(
                "replay_root_poses must have shape (T, 7) with finite XYZ+XYZW poses"
            )
        carry_end_pose = _blend_pose_sample(
            root_poses, float(source_carry[-1]), float(source_carry[-1]), 0.0,
        )
        place_start_pose = root_poses[place_start]
        angular_delta = float((
            Rotation.from_quat(carry_end_pose[3:]).inv()
            * Rotation.from_quat(place_start_pose[3:])
        ).magnitude())
        # Keep the actor stationary at the route endpoint while the authored
        # root orientation and carry/place body pose blend at a controlled
        # rate. This lengthens only the stationary hand-off; walking pace and
        # the carry-loop seam transition remain unchanged.
        arrival_duration = min(
            2.0,
            max(arrival_duration, angular_delta / math.radians(90.0)),
        )
    # A complete stride can already end on the first set-down sample. In
    # that case an arrival cross-fade repeats a single pose and stops the gait.
    arrived = (abs(source_carry[-1] - place_start) <= 1.e-9
               and (blend_alpha[-1] == 0. or abs(blend_carry[-1] - place_start) <= 1.e-9))
    arrival_frames = (
        max(1, int(round(arrival_duration * fps)))
        if arrival_duration > 0.0 and not arrived else 0
    )
    if arrival_frames:
        transition_source = np.full(
            arrival_frames, float(source_carry[-1]), dtype=float,
        )
        transition_blend = np.full(
            arrival_frames, float(place_start), dtype=float,
        )
        transition_u = np.arange(
            1, arrival_frames + 1, dtype=float,
        ) / arrival_frames
        transition_alpha = transition_u * transition_u * (3.0 - 2.0 * transition_u)
    else:
        transition_source = transition_blend = transition_alpha = np.empty(
            0, dtype=float,
        )
    place = endpoint_samples(place_start, place_end-1, density, include_start=False)
    source = np.concatenate((lift, source_carry, transition_source, place))
    source_blend = np.concatenate((
        lift, blend_carry, transition_blend, place,
    ))
    source_alpha = np.concatenate((
        np.zeros(len(lift)), blend_alpha, transition_alpha,
        np.zeros(len(place)),
    ))
    distances = np.concatenate((
        np.zeros(len(lift)), route_distance,
        np.full(arrival_frames, route_distance_cm),
        np.full(len(place), route_distance_cm),
    ))
    return source, source_blend, source_alpha, distances, {
        "walking_speed_cm_s": desired_speed,
        "walking_time_seconds": duration,
        "playback_rate": playback_rate, "loop_count": loop_count,
        "complete_loops": complete, "partial_loop_fraction": partial,
        "transition_seconds": applied_transition,
        "arrival_transition_seconds": arrival_frames / fps,
        "carry_start": float(loop_start), "carry_end": float(loop_end),
        "authored_carry_start": float(carry_start),
        "authored_carry_end": float(carry_end),
    }

def _root_route_metrics(actual_cm: np.ndarray, route_cm: np.ndarray, progress: np.ndarray) -> dict[str, Any]:
    """Validate actual executed XY, including the entire stationary suffix."""
    actual = np.asarray(actual_cm, dtype=float)
    if actual.shape != route_cm.shape or not np.isfinite(actual).all():
        return {"available": False, "passed": False, "final_xy_error_cm": float("inf")}
    error = np.linalg.norm(actual[:, :2] - route_cm[:, :2], axis=1)
    after = actual[np.asarray(progress) >= 1.0 - 1e-8, :2]
    drift = float(np.linalg.norm(after - after[0], axis=1).max()) if len(after) else float("inf")
    path = float(np.linalg.norm(np.diff(after, axis=0), axis=1).sum()) if len(after) else float("inf")
    return {"available": True, "passed": bool(error.max() < 0.1 and drift < 0.1),
            "samples": len(actual), "final_xy_error_cm": float(error[-1]),
            "max_xy_route_error_cm": float(error.max()),
            "post_arrival_max_drift_cm": drift, "post_arrival_path_length_cm": path}


def plan_hiphi_hoi_nav(
    manifest: Mapping[str, Any],
    *,
    embodiment: HoiNavEmbodiment | str,
    start_cm: Sequence[float],
    goal_cm: Sequence[float],
    route_waypoints_cm: Sequence[Sequence[float]] = (),
    humanoid_route_waypoints_cm: Sequence[Sequence[float]] = (),
    walking_speed_cm_s: float | None = None,
    walking_time_seconds: float | None = None,
    transition_seconds: float = HumanoidConfig().anim_transition,
    route_anchor_centres_cm: np.ndarray | None = None,
    replay_root_poses: np.ndarray | None = None,
    replay_pelvis_centres_cm: np.ndarray | None = None,
    carry_loop_frames: tuple[int, int] | None = None,
    carry_phase_follows_distance: bool = False,
    endpoint_density: np.ndarray | None = None,
    source_walk=None,
    continuous_search_carry: bool = False,
) -> HoiNavReplayPlan:
    """Map an authored action continuously onto a straight or waypoint route."""
    name = normalize_replay_embodiment(embodiment)
    selected = next((identifier for identifier in HoiNavEmbodiment if identifier.value == name), name)
    track_role = replay_track_role(manifest, selected)
    start = np.asarray(start_cm, dtype=float)
    goal = np.asarray(goal_cm, dtype=float)
    roots = np.asarray(manifest["root_centres"], dtype=float)
    if roots.ndim != 2 or roots.shape[1] != 3 or len(roots) < 2:
        raise ValueError("replay root_centres must have shape (T, 3), T >= 2")
    route = (
        _validated_route_points(route_waypoints_cm)
        if len(route_waypoints_cm) else np.stack((start, goal))
    )
    if not np.allclose(route[0], start, atol=1e-6):
        raise ValueError("route_waypoints_cm must begin at start_cm")
    if not np.allclose(route[-1], goal, atol=1e-6):
        raise ValueError("route_waypoints_cm must end at goal_cm")
    humanoid_route = (
        _validated_route_points(humanoid_route_waypoints_cm)
        if len(humanoid_route_waypoints_cm) else route
    )
    object_segment_lengths = np.linalg.norm(
        np.diff(route[:, :2], axis=0), axis=1,
    )
    object_total_distance = float(object_segment_lengths.sum())
    humanoid_segment_lengths = np.linalg.norm(
        np.diff(humanoid_route[:, :2], axis=0), axis=1,
    )
    total_distance = float(humanoid_segment_lengths.sum())
    base_distances = np.r_[0.0, np.cumsum(humanoid_segment_lengths)]
    walking_distances = base_distances
    # The searched stances describe the body before pickup and after placement.
    # Authored interaction offsets move the actual carry boundaries away from
    # those stances. Time the path the visible pelvis will really travel, not
    # the longer/shorter stance-to-stance path. Keep every spatial pose/offset.
    phases_for_timing = manifest.get("hoi_nav_phases")
    if (route_anchor_centres_cm is not None and len(humanoid_route_waypoints_cm)
            and isinstance(phases_for_timing, Mapping)
            and "carry" in phases_for_timing):
        carry_begin, carry_finish = map(int, phases_for_timing["carry"])
        timing_begin, timing_finish = (carry_begin, carry_finish) if carry_loop_frames is None else carry_loop_frames
        if (0 <= carry_begin < carry_finish < len(roots)
                and carry_begin <= timing_begin < timing_finish <= carry_finish):
            delta = roots[timing_finish, :2] - roots[timing_begin, :2]
            source_angle = math.atan2(delta[1], delta[0])
            key = f"{track_role}_offset_cm"
            timing_pelvis = (roots + np.asarray(manifest[key]) if replay_pelvis_centres_cm is None
                             else np.asarray(replay_pelvis_centres_cm, dtype=float))
            if timing_pelvis.shape != roots.shape or not np.isfinite(timing_pelvis).all():
                raise ValueError("replay_pelvis_centres_cm must match root_centres with finite XYZ values")
            endpoint_yaw = _polyline_yaw(humanoid_route, np.array([0.0, total_distance])) - source_angle
            first_offset = _rotate_xy(timing_pelvis[carry_begin] - timing_pelvis[0], float(endpoint_yaw[0]))
            last_offset = _rotate_xy(timing_pelvis[carry_finish] - timing_pelvis[-1], float(endpoint_yaw[1]))
            fractions = base_distances[:, None] / total_distance
            carry_route = humanoid_route + (1.0-fractions)*first_offset + fractions*last_offset
            actual_steps = np.diff(carry_route[:, :2], axis=0)
            actual_lengths = np.linalg.norm(actual_steps, axis=1)
            if (np.any(actual_lengths <= 1e-6)
                    or np.any(np.sum(actual_steps*np.diff(humanoid_route[:, :2], axis=0),axis=1) <= 0.0)):
                raise ValueError("task route is too short for the authored pickup/place body displacement")
            walking_distances = np.r_[0.0, np.cumsum(actual_lengths)]
    carry_pace = None
    turn_radius_cm = 0.
    if (carry_phase_follows_distance and not len(humanoid_route_waypoints_cm)
            and route_anchor_centres_cm is not None and isinstance(phases_for_timing, Mapping)
            and "carry" in phases_for_timing):
        bounds = tuple(map(int, phases_for_timing["carry"]))
        begin, finish = bounds if carry_loop_frames is None else carry_loop_frames
        if 0 <= begin < finish < len(roots):
            pelvis = (roots + np.asarray(manifest[f"{track_role}_offset_cm"])
                      if replay_pelvis_centres_cm is None else np.asarray(replay_pelvis_centres_cm))
            anchors = np.asarray(route_anchor_centres_cm)
            if pelvis.shape == roots.shape and anchors.shape == roots.shape:
                delta = roots[finish, :2] - roots[begin, :2]
                carrier_offset = np.median(pelvis[begin:finish + 1, :2] - anchors[begin:finish + 1, :2], axis=0)
                if np.isfinite(carrier_offset).all():
                    turn_radius_cm = float(np.linalg.norm(carrier_offset))
                    carry_pace = _carry_corner_pace(
                        route, carrier_offset, math.atan2(delta[1], delta[0]),
                        handoff=(anchors, bounds), fixed_time=walking_time_seconds is not None,
                    )
    anchor_centres = (
        roots if route_anchor_centres_cm is None
        else np.asarray(route_anchor_centres_cm, dtype=float)
    )
    if anchor_centres.shape != roots.shape or not np.isfinite(anchor_centres).all():
        raise ValueError("route anchor centres must match root_centres with finite XYZ values")
    walk_on_object_route = (source_walk is not None and route_anchor_centres_cm is not None
                            and not len(humanoid_route_waypoints_cm))
    use_anchor_clock = walk_on_object_route or (carry_pace is not None and walking_time_seconds is not None)
    source_frames, source_blend_frames, source_blend_alpha, route_distance, timing = _phase_schedule(
        manifest, float(walking_distances[-1]), walking_speed_cm_s=walking_speed_cm_s,
        walking_time_seconds=walking_time_seconds,
        transition_seconds=transition_seconds,
        carry_loop_frames=carry_loop_frames,
        replay_root_poses=replay_root_poses,
        arrival_transition_seconds=transition_seconds,
        carry_phase_follows_distance=carry_phase_follows_distance,
        carry_pace=carry_pace,
        phase_reference=anchor_centres if use_anchor_clock else None,
        endpoint_density=endpoint_density,
        source_walk=source_walk,
        continuous_search_carry=continuous_search_carry,
    )
    # Resample the stance polyline by the actual carry arc length. This also
    # keeps speed constant when endpoint offsets change individual leg lengths.
    route_distance = np.interp(route_distance, walking_distances, base_distances)
    sampled_roots = _blend_frames(
        roots, source_frames, source_blend_frames, source_blend_alpha,
    )
    sampled_anchor = _blend_frames(
        anchor_centres, source_frames, source_blend_frames, source_blend_alpha,
    )
    progress = route_distance / total_distance
    ground_route = _sample_polyline(
        route, progress * object_total_distance,
    )
    humanoid_ground_route = _sample_polyline(
        humanoid_route, route_distance,
    )
    phases = manifest.get("hoi_nav_phases")
    if isinstance(phases, Mapping):
        loop_start = int(timing["carry_start"])
        loop_end = int(timing["carry_end"])
        authored_carry_start = int(timing["authored_carry_start"])
        authored_carry_end = int(timing["authored_carry_end"])
        source_delta = roots[loop_end, :2] - roots[loop_start, :2]
    else:
        loop_start, loop_end = 0, len(roots) - 1
        authored_carry_start, authored_carry_end = loop_start, loop_end
        source_delta = roots[-1, :2] - roots[0, :2]
    walking_anchor = timing.get("walk_path_cm") if walk_on_object_route else None
    if walking_anchor is not None:
        source_delta = walking_anchor[-1, :2] - walking_anchor[0, :2]
    # A pose-only replay has no locomotion direction; retain its native +X
    # convention.  Any actual walking clip uses its measured displacement.
    source_heading = (
        math.atan2(source_delta[1], source_delta[0])
        if np.linalg.norm(source_delta) > 1e-6 else 0.0
    )

    # Rotate the clip's measured displacement onto the requested path. Keep
    # the clip's facing relative to its travel direction: this is essential for
    # authored backward locomotion (e.g. HiPHI 0162).
    route_yaw = _polyline_yaw(humanoid_route, route_distance, radius_cm=turn_radius_cm)
    yaw = route_yaw - source_heading
    if carry_pace is not None:
        # Only infer a stance when no human route was supplied. Hold its XY
        # at the handoffs during lift/place and leave ground height alone.
        _, humanoid_ground_route[:, :2] = _transport_paths(
            ground_route[:, :2], progress, yaw, carrier_offset, (anchors, bounds),
        )

    sampled_root_yaw = np.zeros_like(yaw)
    if replay_root_poses is not None:
        root_poses = np.asarray(replay_root_poses, dtype=float)
        if root_poses.shape != (len(roots), 7) or not np.isfinite(root_poses).all():
            raise ValueError(
                "replay_root_poses must have shape (T, 7) with finite XYZ+XYZW poses"
            )
        sampled_root_poses = _blend_pose_frames(
            root_poses, source_frames, source_blend_frames, source_blend_alpha,
        )
        sampled_forward = Rotation.from_quat(sampled_root_poses[:, 3:7]).apply(
            np.broadcast_to(
                np.array((1.0, 0.0, 0.0)), (len(sampled_root_poses), 3)
            ).copy()
        )
        sampled_root_yaw = np.unwrap(
            np.arctan2(sampled_forward[:, 1], sampled_forward[:, 0])
        )
    # Root yaw is authored pose data, not the clip's locomotion direction. Do
    # not cancel it here: doing so turns backward steps into forward-facing ones.
    world_root_yaw = np.unwrap(yaw + sampled_root_yaw)
    offset_key = f"{track_role}_offset_cm"
    offset = np.asarray(manifest[offset_key], dtype=float)
    displayed_roots = sampled_roots + offset
    if replay_pelvis_centres_cm is None:
        pelvis_track = roots + offset
        displayed_pelvis_centres = displayed_roots
    else:
        pelvis_track = np.asarray(replay_pelvis_centres_cm, dtype=float)
        if pelvis_track.shape != roots.shape or not np.isfinite(pelvis_track).all():
            raise ValueError(
                "replay_pelvis_centres_cm must match root_centres with finite XYZ values"
            )
        # Keep the comparison-layout pelvis track here: the runtime mesh
        # component and camera mounts carry the same offset. The root offset
        # below cancels it when placing the visible pelvis on the searched
        # task route.
        displayed_pelvis_centres = _blend_frames(
            pelvis_track, source_frames, source_blend_frames, source_blend_alpha,
        )
    displayed_anchor = sampled_anchor + (offset if route_anchor_centres_cm is None else 0.0)
    rotated_anchor = _rotate_xy_frames(displayed_anchor, yaw)
    # Preserve the replay's authored root/object motion. The actor transform
    # supplies only the residual needed to map the authored net displacement
    # onto the requested route. In particular, when progress is held at zero
    # during pickup, the shared actor transform stays fixed, so a supported
    # object cannot drift merely because the pelvis approaches it.
    local_deviation_source = np.empty_like(displayed_anchor)
    if walking_anchor is not None:
        # Warp only the endpoint displacement. On a matching straight route
        # this is one rigid placement throughout, so the load and both feet
        # keep their authored sway and elevation even at zero forward speed.
        local_deviation_source = walking_anchor - walking_anchor[0] - (
            progress[:, None] * (walking_anchor[-1] - walking_anchor[0]))
    elif isinstance(phases, Mapping):
        carry_mask = (route_distance > 0.0) & (route_distance < total_distance)
        before_mask = route_distance <= 0.0
        after_mask = route_distance >= total_distance
        # The carry loop may end at any capture-space location. Its pose is
        # blended into place, but its global translation must not enter either
        # the object target or visible pelvis route after navigation arrives.
        # Raw sampled tracks above remain necessary to cancel replay motion.
        place_frames = np.maximum(source_frames, authored_carry_end)
        place_blend_frames = np.maximum(source_blend_frames, authored_carry_end)
        place_anchor = _blend_frames(anchor_centres, place_frames,
                                     place_blend_frames, source_blend_alpha)
        place_pelvis = _blend_frames(pelvis_track, place_frames,
                                     place_blend_frames, source_blend_alpha)
        carry_span = anchor_centres[loop_end] - anchor_centres[loop_start]
        phase_a = np.clip(
            (source_frames - loop_start) / max(loop_end - loop_start, 1),
            0.0, 1.0,
        )
        phase_b = np.clip(
            (source_blend_frames - loop_start) / max(loop_end - loop_start, 1),
            0.0, 1.0,
        )
        phase_fraction = (
            phase_a * (1.0 - source_blend_alpha)
            + phase_b * source_blend_alpha
        )
        if route_anchor_centres_cm is None:
            local_deviation_source[before_mask] = (
                sampled_anchor[before_mask] - anchor_centres[0]
            )
            local_deviation_source[carry_mask] = (
                sampled_anchor[carry_mask] - anchor_centres[loop_start]
                - phase_fraction[carry_mask, None] * carry_span[None]
            )
            local_deviation_source[after_mask] = (
                sampled_anchor[after_mask] - anchor_centres[authored_carry_end]
            )
        else:
            # The searched API specifies initial and final object centres.
            # Preserve the authored lift above the initial support and the
            # authored lower onto the final support while the carry interval
            # follows the requested polyline.  Interpolating the two endpoint
            # lift offsets makes all three boundaries continuous and leaves
            # the first/last object centres exact.
            local_deviation_source[before_mask] = (
                sampled_anchor[before_mask] - anchor_centres[0]
            )
            # The object route is authoritative during carry.  Source-frame
            # phase resets at every loop and may itself trace circles, so using
            # it here makes the world object and humanoid orbit even when the
            # NavMesh polyline is smooth.  Interpolate only the lift/place
            # endpoint offsets with monotonic route progress.
            fraction = progress[carry_mask, None]
            local_deviation_source[carry_mask] = (
                (1.0 - fraction)
                * (anchor_centres[authored_carry_start] - anchor_centres[0])[None]
                + fraction
                * (anchor_centres[authored_carry_end] - anchor_centres[-1])[None]
            )
            local_deviation_source[after_mask] = (
                place_anchor[after_mask] - anchor_centres[-1]
            )
    else:
        authored_delta = displayed_anchor - displayed_anchor[0]
        authored_linear = progress[:, None] * (
            displayed_anchor[-1] - displayed_anchor[0]
        )[None]
        local_deviation_source = authored_delta - authored_linear
    local_deviation = _rotate_xy_frames(local_deviation_source, yaw)
    if (walking_anchor is None and isinstance(phases, Mapping)
            and route_anchor_centres_cm is not None
            and np.any(carry_mask)):
        # Endpoint offsets describe where the lifted object sits relative to
        # its requested start/goal.  Rotate each endpoint once in its boundary
        # frame, then interpolate in world space.  Rotating that offset by the
        # per-frame counter-yaw makes it orbit the route on every source loop.
        before_index = int(np.flatnonzero(before_mask)[-1])
        after_index = int(np.flatnonzero(after_mask)[0])
        start_offset_world, end_offset_world = _handoff_offsets(
            anchor_centres, (authored_carry_start, authored_carry_end), yaw[[before_index, after_index]],
        )
        fraction = progress[carry_mask, None]
        local_deviation[carry_mask] = (
            (1.0 - fraction) * start_offset_world[None]
            + fraction * end_offset_world[None]
        )
    # Pickup/place retain the authored object displacement relative to their
    # task supports. Carry uses only the interpolated boundary offsets above,
    # never the source's looping capture-space trajectory. Zeroing all XY here
    # made a natural inward lift become a vertical lift far from the hands.
    desired = np.empty_like(rotated_anchor)
    desired[:, :2] = ground_route[:, :2] + local_deviation[:, :2]
    # Start/goal Z is the route's ground height. The authored body's vertical
    # motion remains intact because it stays in the replay-local coordinates.
    if route_anchor_centres_cm is None:
        desired[:, 2] = displayed_roots[:, 2] + ground_route[:, 2]
    else:
        desired[:, 2] = local_deviation[:, 2] + ground_route[:, 2]
    locations = desired - rotated_anchor
    actor_navigation_route = locations.copy()
    if route_anchor_centres_cm is not None and len(humanoid_route_waypoints_cm):
        # Search has already solved the actor stance in the NavMesh/world frame.
        # Do not replace its endpoints with clip-derived actor transforms: those
        # transforms are in the replay-root frame and can be hundreds of
        # centimetres away. Mixing them with raw NavMesh interior points creates
        # a path much longer than the distance used for gait timing (for example
        # 10.4 m actor travel for a 3.3 m searched route in the 20->55 case).
        # Keep one coordinate authority for both the route and its playback speed.
        actor_navigation_route = humanoid_ground_route.copy()
        locations[:, :2] = actor_navigation_route[:, :2]
        # The searched humanoid route owns capsule height; object height is
        # represented by task_object_offset and must not lower the whole body.
        locations[:, 2] = actor_navigation_route[:, 2]
    elif route_anchor_centres_cm is not None:
        # Direct callers without a separately searched human route retain their
        # clip-derived actor path; no coordinate-space waypoint splice is needed.
        actor_navigation_route = locations.copy()
        actor_navigation_route[:, 2] = locations[:, 2]
    if (isinstance(phases, Mapping)
            and route_anchor_centres_cm is not None
            and not len(humanoid_route_waypoints_cm)):
        # Keep the pickup source frame fixed while the object is still at its
        # starting support. At arrival the phase blend can sample a pose from
        # anywhere in the carry clip. Keep cancelling that sampled offset until
        # the place pose takes over, or the actor jumps by the unused clip travel.
        before = np.flatnonzero(route_distance <= 0.0)
        if len(before):
            locations[before] = locations[before[0]]
        actor_navigation_route = locations.copy()
    if route_anchor_centres_cm is None:
        # Root-route tasks specify the visible/structural root projection, not
        # the replay actor origin or a comparison-layout midpoint. Cancel ALL
        # authored horizontal root travel in the current rotated frame. This
        # includes loop seams and the place suffix: neither may orbit the goal.
        # Keep authored vertical motion and articulation unchanged.
        desired[:, :2] = ground_route[:, :2]
        world_pelvis_offset = _rotate_xy_frames(displayed_pelvis_centres, yaw)
        locations[:, :2] = desired[:, :2] - world_pelvis_offset[:, :2]
        actor_navigation_route = locations.copy()
    mesh_root_offsets_actor = np.zeros_like(locations)
    if (route_anchor_centres_cm is not None
            and len(humanoid_route_waypoints_cm)):
        # Navigation replaces long-range travel, not the pelvis displacement
        # within a bend/lift/place. Map each interaction with the same rigid
        # frame as its prop; interpolate only the two boundary deviations while
        # walking. The resulting root correction cancels capture-space loops
        # without destroying the authored body/object relationship.
        deviation = np.zeros_like(locations)
        if isinstance(phases, Mapping):
            before_indices = np.flatnonzero(before_mask)
            after_indices = np.flatnonzero(after_mask)
            if len(before_indices) and len(after_indices):
                first, last = int(before_indices[-1]), int(after_indices[0])
                deviation[before_mask] = _rotate_xy_frames(
                    displayed_pelvis_centres[before_mask] - displayed_pelvis_centres[0],
                    yaw[before_mask],
                )
                deviation[after_mask] = _rotate_xy_frames(
                    place_pelvis[after_mask] - pelvis_track[-1],
                    yaw[after_mask],
                )
                start_deviation = _rotate_xy(
                    pelvis_track[authored_carry_start] - pelvis_track[0],
                    float(yaw[first]))
                end_deviation = _rotate_xy(
                    pelvis_track[authored_carry_end] - pelvis_track[-1],
                    float(yaw[last]))
                fraction = progress[carry_mask, None]
                deviation[carry_mask] = (
                    (1.0 - fraction) * start_deviation
                    + fraction * end_deviation
                )
        uncorrected_pelvis_world = (
            locations
            + _rotate_xy_frames(displayed_pelvis_centres, yaw)
        )
        desired_pelvis_world = humanoid_ground_route + deviation
        pelvis_correction_world = (
            desired_pelvis_world - uncorrected_pelvis_world
        )
        mesh_root_offsets_actor = _rotate_xy_frames(
            pelvis_correction_world, -yaw,
        )
        mesh_root_offsets_actor[:, 2] = 0.0
    return HoiNavReplayPlan(
        selected, ground_route, humanoid_ground_route,
        actor_navigation_route, mesh_root_offsets_actor, desired, locations,
        np.degrees(yaw), np.degrees(world_root_yaw),
        progress, source_frames, source_blend_frames,
        source_blend_alpha, total_distance,
        float(timing["walking_speed_cm_s"]), float(timing["walking_time_seconds"]),
        float(timing["playback_rate"]), float(timing["loop_count"]),
        int(timing["complete_loops"]), float(timing["partial_loop_fraction"]),
        float(timing["transition_seconds"]),
        float(timing["arrival_transition_seconds"]),
        track_role,
    )
