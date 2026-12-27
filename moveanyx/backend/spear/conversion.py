"""Convert domain animation values to and from SPEAR reflection payloads."""

from __future__ import annotations

from typing import Any

from ...humanoid import AnimationRequest, AnimationStatus
from ...navigation import NavigationStatus


def animation_status_from_spear(value: dict[str, Any]) -> AnimationStatus:
    if "ReturnValue" in value:
        value = value["ReturnValue"]
    normalized = {key.replace("_", "").lower(): item for key, item in value.items()}

    def field(name: str, default: Any) -> Any:
        return normalized.get(name.replace("_", "").lower(), default)

    raw_state = field("state", "Idle")
    state_names = ["Idle", "Playing", "Completed", "Stopped", "Failed", "Waiting", "Paused"]
    if isinstance(raw_state, int) and 0 <= raw_state < len(state_names):
        state = state_names[raw_state]
    else:
        state = str(raw_state).split("::")[-1]

    return AnimationStatus(
        state=state,
        action=str(field("action", "")),
        error=str(field("error", "")),
        queue_index=int(field("queue_index", -1)),
        queue_length=int(field("queue_length", 0)),
        repeats_remaining=int(field("repeats_remaining", 0)),
        playback_position_seconds=float(field("playback_position_seconds", 0.0)),
        wait_remaining_seconds=float(field("wait_remaining_seconds", 0.0)),
        action_elapsed_seconds=float(field("action_elapsed_seconds", 0.0)),
        mesh_asset=str(field("mesh_asset", "")),
        mesh_skeleton=str(field("mesh_skeleton", "")),
        sequence_skeleton=str(field("sequence_skeleton", "")),
        mesh_identity_preserved=bool(field("b_mesh_identity_preserved", True)),
        implementation_version=str(field("implementation_version", "")),
        effective_root_motion_mode=str(field("effective_root_motion_mode", "")),
        # Optional, not currently surfaced by all callers.
        # root_motion_mode = str(field("root_motion_mode", "continue_root")),
    )


def animation_request_to_spear(request: AnimationRequest) -> dict[str, Any]:
    request.validate()
    mode_by_name = {
        "continue_root": 0,
        "force_origin": 1,
        "freeze_root": 2,
    }
    root_motion_mode = mode_by_name.get(request.root_motion_mode, 0)
    return {
        "Name": request.action,
        "Count": request.count,
        "WaitSeconds": 0.0 if request.wait_seconds is None else request.wait_seconds,
        "EndAfterSeconds": -1.0 if request.end_after_seconds is None else request.end_after_seconds,
        "PauseAfterSeconds": -1.0 if request.pause_after_seconds is None else request.pause_after_seconds,
        "StartPositionSeconds": (
            -1.0 if request.start_position_seconds is None
            else request.start_position_seconds
        ),
        "PlayRate": request.play_rate,
        "ReverseAtPositionSeconds": (
            -1.0 if request.reverse_at_position_seconds is None
            else request.reverse_at_position_seconds
        ),
        "HoldBeforeReverseSeconds": request.hold_before_reverse_seconds,
        "FinalPausePositionSeconds": (
            -1.0 if request.final_pause_position_seconds is None
            else request.final_pause_position_seconds
        ),
        "RootMotionMode": root_motion_mode,
        **({"bBlendGroundedEntryPose": True} if request.blend_grounded_entry_pose else {}),
        **({
            "bAlignAnatomicalFacing": True,
            "AnatomicalFacingYawDegrees": request.anatomical_facing_yaw_degrees,
        } if request.anatomical_facing_yaw_degrees is not None else {}),
    }


def navigation_status_from_spear(value: dict[str, Any]) -> NavigationStatus:
    if "ReturnValue" in value:
        value = value["ReturnValue"]
    normalized = {key.replace("_", "").lower(): item for key, item in value.items()}

    def field(name: str, default: Any) -> Any:
        return normalized.get(name.replace("_", "").lower(), default)

    raw_state = field("state", "Idle")
    state_names = ["Idle", "Moving", "Paused", "Reached", "Failed", "Cancelled"]
    if isinstance(raw_state, int) and 0 <= raw_state < len(state_names):
        state = state_names[raw_state]
    else:
        state = str(raw_state).split("::")[-1]

    def vector(name: str) -> dict[str, float]:
        raw = field(name, {}) or {}
        values = {str(key).lower(): item for key, item in raw.items()}
        return {
            "X": float(values.get("x", 0.0)),
            "Y": float(values.get("y", 0.0)),
            "Z": float(values.get("z", 0.0)),
        }

    raw_route = field("route_points", ()) or ()
    def route_vector(item):
        values = {str(key).lower(): value for key, value in (item or {}).items()}
        return {"X": float(values.get("x", 0.0)), "Y": float(values.get("y", 0.0)), "Z": float(values.get("z", 0.0))}
    route = tuple(route_vector(item) for item in raw_route)
    raw_navmesh = field("navmesh_samples", ()) or ()
    navmesh = tuple(route_vector(item) for item in raw_navmesh)

    return NavigationStatus(
        state=state,
        error=str(field("error", "")),
        destination=vector("destination"),
        current_location=vector("current_location"),
        remaining_distance=float(field("remaining_distance", 0.0)),
        speed=float(field("speed", 0.0)),
        turning=bool(field("b_turning", False)),
        locomotion_action=str(field("locomotion_action", "")),
        turn_progress=float(field("turn_progress", 0.0)),
        turn_target_angle=float(field("turn_target_angle", 0.0)),
        turn_count=int(field("turn_count", 0)),
        left_foot_planted=bool(field("b_left_foot_planted", False)),
        right_foot_planted=bool(field("b_right_foot_planted", False)),
        left_foot_lock_error_cm=float(field("left_foot_lock_error_cm", 0.0)),
        right_foot_lock_error_cm=float(field("right_foot_lock_error_cm", 0.0)),
        max_foot_lock_error_cm=float(field("max_foot_lock_error_cm", 0.0)),
        recovery_count=int(field("recovery_count", 0)),
        route_points=route,
        navmesh_samples=navmesh,
    )
