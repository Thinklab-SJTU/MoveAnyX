"""Backend-independent humanoid navigation values."""

from __future__ import annotations

from dataclasses import dataclass, field
@dataclass(frozen=True)
class NavigationStatus:
    state: str
    error: str
    destination: dict[str, float]
    current_location: dict[str, float]
    remaining_distance: float
    speed: float
    turning: bool = False
    locomotion_action: str = ""
    turn_progress: float = 0.0
    turn_target_angle: float = 0.0
    turn_count: int = 0
    left_foot_planted: bool = False
    right_foot_planted: bool = False
    left_foot_lock_error_cm: float = 0.0
    right_foot_lock_error_cm: float = 0.0
    max_foot_lock_error_cm: float = 0.0
    recovery_count: int = 0
    route_points: tuple[dict[str, float], ...] = field(default_factory=tuple)
    route_index: int = 0
    replan_count: int = 0
    replan_failure_count: int = 0
    last_replan_error: str = ""
    route_deviation_cm: float = 0.0
    nearest_obstacle_distance_cm: float = 0.0
    current_route_blocked: bool = False
    dynamic_waiting: bool = False
    dynamic_obstacle_count: int = 0
    dynamic_obstacle_max_speed_m_s: float = 0.0
    navmesh_samples: tuple[dict[str, float], ...] = field(default_factory=tuple)
    controller: str = ""
    execution_mode: str = ""
    physically_closed_loop: bool = False
    root_height_cm: float = 0.0
    root_pitch_degrees: float = 0.0
    root_roll_degrees: float = 0.0
    root_yaw_degrees: float = 0.0
    actual_speed: float = 0.0
    joint_position_error_rms: float = 0.0
    fallen: bool = False
    elapsed_seconds: float = 0.0
    stalled_seconds: float = 0.0
    root_writes_during_navigation: int = 0
    joint_target_commands: int = 0
    navigation_root_drive_enabled: bool = False
    navigation_root_drive_samples: int = 0
    navigation_root_drive_force_n: tuple[float, ...] = field(default_factory=tuple)
    navigation_root_drive_torque_nm: tuple[float, ...] = field(default_factory=tuple)
    reference_speed_cm_s: float = 0.0
    reference_yaw_rate_degrees_s: float = 0.0
    reference_root_height_cm: float = 0.0
    reference_phase_seconds: float = 0.0
    turn_clip_phase_seconds: float = 0.0
    turn_clip_action: str = ""
    turn_clip_cycle_count: int = 0
    tracker_action_rms: float = 0.0
