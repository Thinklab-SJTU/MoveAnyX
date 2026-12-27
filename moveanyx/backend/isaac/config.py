"""Configuration owned by the Isaac Sim backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
import os
from pathlib import Path
import sys
from typing import Mapping

from ...humanoid import HumanoidConfig


DEFAULT_ISAAC_ROOT = Path("isaac-sim")
DEFAULT_G1_RELATIVE_USD = Path(
    "exts/isaacsim.asset.transformer.rules/data/tests/G1/g1.usda"
)
# The default asset's 29-DoF configuration used by existing replay packages.
DEFAULT_G1_USD_VARIANTS = {
    "Physics": ("SimplifiedPhysX", "physx", "physics", "PhysX"),
    "Sensor": ("Sensors",), "left_hand": ("None",), "right_hand": ("None",),
    "Thor": ("None",),
}
DEFAULT_ISAAC_EXPERIENCE = (
    Path(__file__).resolve().parent
    / "experiences"
    / "moveanyx.isaac.minimal.kit"
)


@dataclass(frozen=True)
class IsaacBackendConfig:
    """Process, physics and asset configuration for one Isaac runtime."""

    isaac_root: str | Path = field(default_factory=lambda: Path(os.environ.get("MOVEANYX_ISAAC_ROOT", DEFAULT_ISAAC_ROOT)))
    g1_usd: str | Path | None = None
    headless: bool = True
    physics_delta_time: float = 1.0 / 120.0
    rendering_delta_time: float = 1.0 / 30.0
    control_delta_time: float = 1.0 / 30.0
    startup_timeout_seconds: float = 300.0
    request_timeout_seconds: float = 120.0
    host: str = "127.0.0.1"
    port: int = 0
    log_dir: str | Path = "output/moveanyx/isaac"
    experience: str | Path | None = DEFAULT_ISAAC_EXPERIENCE
    onnx_python: str | Path = field(default_factory=lambda: Path(sys.executable))
    sensor_array_transport: str = 'base64'

    @property
    def root_path(self) -> Path:
        return Path(self.isaac_root).expanduser().resolve()

    @property
    def python_path(self) -> Path:
        return self.root_path / ("python.bat" if os.name == "nt" else "python.sh")

    @property
    def resolved_g1_usd(self) -> Path:
        if self.g1_usd is not None:
            return Path(self.g1_usd).expanduser().resolve()
        return self.root_path / DEFAULT_G1_RELATIVE_USD

    @property
    def resolved_log_dir(self) -> Path:
        return Path(self.log_dir).expanduser().resolve()

    def validate(self, *, require_runtime: bool = True) -> None:
        for name, value in (
            ("physics_delta_time", self.physics_delta_time),
            ("rendering_delta_time", self.rendering_delta_time),
            ("control_delta_time", self.control_delta_time),
            ("startup_timeout_seconds", self.startup_timeout_seconds),
            ("request_timeout_seconds", self.request_timeout_seconds),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"Isaac {name} must be finite and positive")
        if self.control_delta_time + 1e-12 < self.physics_delta_time:
            raise ValueError("Isaac control_delta_time cannot be shorter than physics_delta_time")
        ratio = self.control_delta_time / self.physics_delta_time
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                "Isaac control_delta_time must be an integer multiple of physics_delta_time"
            )
        if not self.host.strip():
            raise ValueError("Isaac host cannot be empty")
        if not 0 <= self.port <= 65535:
            raise ValueError("Isaac port must be between 0 and 65535")
        if self.sensor_array_transport not in ('base64', 'binary'):
            raise ValueError('Isaac sensor_array_transport must be base64 or binary')
        if require_runtime:
            if not self.python_path.is_file():
                raise FileNotFoundError(f"Isaac Python launcher not found: {self.python_path}")
            if not Path(self.onnx_python).expanduser().is_file():
                raise FileNotFoundError(
                    f"normal Python for ONNX sidecars not found: {self.onnx_python}"
                )
        if self.experience is not None and not Path(self.experience).expanduser().is_file():
            raise FileNotFoundError(f"Isaac experience not found: {self.experience}")

    def to_worker_payload(self) -> dict[str, object]:
        self.validate()
        return {
            "isaac_root": str(self.root_path),
            "g1_usd": str(self.resolved_g1_usd),
            "headless": bool(self.headless),
            "sensor_array_transport": self.sensor_array_transport,
            "physics_delta_time": float(self.physics_delta_time),
            "rendering_delta_time": float(self.rendering_delta_time),
            "control_delta_time": float(self.control_delta_time),
            "experience": (
                str(Path(self.experience).expanduser().resolve())
                if self.experience is not None else None
            ),
            "onnx_python": str(Path(self.onnx_python).expanduser().resolve()),
        }


@dataclass(frozen=True)
class IsaacHumanoidConfig(HumanoidConfig):
    """One Isaac articulation behind the backend-independent humanoid API.

    Learned physical controllers remain G1-specific.  Deterministic kinematic
    replay and reference navigation accept any articulation with an explicit
    USD and retargeted joint-name mapping.
    """

    robot: str = "unitree_g1_29dof"
    representation: str = "articulation"
    mesh_library: str | Path | None = None
    usd_path: str | Path | None = None
    animation_assets: Mapping[str, str | Path] = field(default_factory=dict)
    joint_aliases: Mapping[str, str] = field(default_factory=dict)
    execution_mode: str = "kinematic_replay"
    navigation_controller: str = "reference_replay"
    navigation_planner: str = "grid_aabb"
    navigation_grid_resolution_m: float = 0.20
    navigation_agent_radius_m: float = 0.35
    navigation_clearance_weight: float = 2.0
    navigation_soft_clearance_m: float = 0.60
    navigation_heading_lead_m: float = 0.80
    navigation_obstacle_max_planar_area_m2: float = 400.0
    navigation_replan_deviation_m: float = 0.25
    navigation_replan_interval_seconds: float = 0.20
    navigation_replan_confirmations: int = 2
    navigation_dynamic_prediction_horizon_seconds: float = 0.75
    navigation_dynamic_prediction_max_speed_m_s: float = 2.0
    position_target_kp_scale: float = 1.0
    position_target_kd_scale: float = 1.0
    locomotion_policy_path: str | Path | None = None
    locomotion_policy_config_path: str | Path | None = None
    locomotion_policy_joint_order: str = "mjw"
    velocity_policy_max_yaw_rate_rad_s: float = 0.35
    velocity_policy_speed_acceleration_m_s2: float = 0.30
    velocity_policy_turn_in_place_threshold_degrees: float = 25.0
    velocity_policy_turn_resume_threshold_degrees: float = 10.0
    twist2_policy_path: str | Path | None = None
    twist2_action_scale: float = 0.5
    twist2_hoi_output_mode: str = "full_body_policy"
    twist2_hoi_upper_body_blend: float = 1.0
    twist2_heading_gain: float = 0.8
    twist2_reference_position_gain: float = 0.8
    twist2_reference_max_speed_m_s: float = 0.60
    twist2_reference_position_deadband_m: float = 0.12
    twist2_locomotion_full_blend_speed_m_s: float = 0.30
    twist2_locomotion_blend_rate_per_second: float = 2.0
    twist2_hoi_arrival_hold_seconds: float = 4.0
    twist2_turn_in_place_threshold_degrees: float = 20.0
    twist2_turn_resume_threshold_degrees: float = 15.0
    twist2_max_yaw_rate_degrees_per_second: float = 60.0
    twist2_yaw_acceleration_degrees_per_second2: float = 120.0
    twist2_turn_brake_speed_m_s: float = 0.15
    twist2_arc_turn_speed_m_s: float = 0.10
    twist2_speed_acceleration_m_s2: float = 0.15
    twist2_min_turning_radius_m: float = 1.20
    twist2_in_place_yaw_rate_degrees_per_second: float = 60.0
    twist2_turn_state_enabled: bool = False
    twist2_turn_clip_playback_rate: float = 0.5
    twist2_turn_use_source_yaw_rate: bool = False
    twist2_turn_clip_blend_seconds: float = 0.3
    twist2_reset_history_at_waypoints: bool = False
    physical_navigation_fall_height_m: float = 0.45
    physical_navigation_fall_tilt_degrees: float = 60.0
    physical_navigation_stall_timeout_seconds: float = 4.0
    physical_navigation_waypoint_radius_m: float = 0.14
    physical_navigation_lookahead_m: float = 0.60
    # None uses the asset defaults (including the packaged legacy preset).
    # An explicit mapping selects variants on top of the authored USD.
    usd_variants: Mapping[str, str] | None = None

    @classmethod
    def from_humanoid_config(cls, config: HumanoidConfig) -> "IsaacHumanoidConfig":
        if isinstance(config, cls):
            return config
        return cls(
            name=config.name,
            anim_transition=config.anim_transition,
            ground_contact_clearance=config.ground_contact_clearance,
            turn_rate_degrees_per_second=config.turn_rate_degrees_per_second,
        )

    def validate(self) -> None:
        super().validate()
        if self.representation not in {"articulation", "vertex_mesh"}:
            raise ValueError("Invalid Isaac humanoid representation")
        if self.representation == "vertex_mesh":
            if self.mesh_library is None or not Path(self.mesh_library).is_file():
                raise FileNotFoundError(f"Missing SMPL-X mesh library: {self.mesh_library}")
            if (self.execution_mode != "kinematic_replay"
                    or self.navigation_controller != "reference_replay"):
                raise ValueError("Skinned mesh requires kinematic_replay + reference_replay")
        if not self.robot.strip():
            raise ValueError("Isaac humanoid robot name cannot be empty")
        if self.execution_mode not in {"kinematic_replay", "position_target"}:
            raise ValueError(
                "Isaac execution_mode must be 'kinematic_replay' or 'position_target'"
            )
        if not self.navigation_controller.strip():
            raise ValueError("Isaac navigation_controller cannot be empty")
        if (self.representation == "articulation" and self.usd_path is None
                and self.robot not in {"unitree_g1_29dof", "unitree_g1_23dof"}):
            raise ValueError("An Isaac articulation without a built-in asset requires usd_path")
        if self.navigation_controller == "velocity_policy":
            if self.execution_mode != "position_target":
                raise ValueError(
                    "Isaac velocity_policy requires execution_mode='position_target'"
                )
            if self.locomotion_policy_path is None:
                raise ValueError("Isaac velocity_policy requires locomotion_policy_path")
            if self.locomotion_policy_config_path is None:
                raise ValueError(
                    "Isaac velocity_policy requires locomotion_policy_config_path"
                )
            for name, path in (
                ("locomotion_policy_path", self.locomotion_policy_path),
                ("locomotion_policy_config_path", self.locomotion_policy_config_path),
            ):
                if not Path(path).expanduser().is_file():
                    raise FileNotFoundError(f"Isaac {name} not found: {path}")
            if self.locomotion_policy_joint_order not in {"mjw", "physx"}:
                raise ValueError(
                    "Isaac locomotion_policy_joint_order must be 'mjw' or 'physx'"
                )
        if (
            not isfinite(self.velocity_policy_max_yaw_rate_rad_s)
            or self.velocity_policy_max_yaw_rate_rad_s <= 0.0
        ):
            raise ValueError(
                "Isaac velocity_policy_max_yaw_rate_rad_s must be finite and positive"
            )
        if (
            not isfinite(self.velocity_policy_speed_acceleration_m_s2)
            or self.velocity_policy_speed_acceleration_m_s2 <= 0.0
        ):
            raise ValueError(
                "Isaac velocity_policy_speed_acceleration_m_s2 must be finite and positive"
            )
        if not (
            0.0 < self.velocity_policy_turn_resume_threshold_degrees
            < self.velocity_policy_turn_in_place_threshold_degrees < 180.0
        ):
            raise ValueError(
                "Isaac velocity policy turn thresholds must satisfy "
                "0 < resume < enter < 180 degrees"
            )
        if self.navigation_controller == "twist2_reference":
            if self.execution_mode != "position_target":
                raise ValueError(
                    "Isaac twist2_reference requires execution_mode='position_target'"
                )
            if self.twist2_policy_path is None:
                raise ValueError("Isaac twist2_reference requires twist2_policy_path")
            if not Path(self.twist2_policy_path).expanduser().is_file():
                raise FileNotFoundError(
                    f"Isaac twist2_policy_path not found: {self.twist2_policy_path}"
                )
            walk = self.animation_assets.get("walk_forward")
            if walk is None or not Path(walk).expanduser().is_file():
                raise FileNotFoundError(
                    "Isaac twist2_reference requires a valid animation_assets['walk_forward']"
                )
        if not isfinite(self.twist2_action_scale) or self.twist2_action_scale <= 0.0:
            raise ValueError("Isaac twist2_action_scale must be finite and positive")
        if self.twist2_hoi_output_mode not in {
            "full_body_policy", "policy_lower_hoi_upper",
        }:
            raise ValueError(
                "Isaac twist2_hoi_output_mode must be 'full_body_policy' or "
                "'policy_lower_hoi_upper'"
            )
        if (
            not isfinite(self.twist2_hoi_upper_body_blend)
            or not 0.0 <= self.twist2_hoi_upper_body_blend <= 1.0
        ):
            raise ValueError(
                "Isaac twist2_hoi_upper_body_blend must be finite and between 0 and 1"
            )
        if not isfinite(self.twist2_heading_gain) or self.twist2_heading_gain <= 0.0:
            raise ValueError("Isaac twist2_heading_gain must be finite and positive")
        if (
            not isfinite(self.twist2_reference_position_gain)
            or self.twist2_reference_position_gain <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_reference_position_gain must be finite and positive"
            )
        if (
            not isfinite(self.twist2_reference_max_speed_m_s)
            or self.twist2_reference_max_speed_m_s <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_reference_max_speed_m_s must be finite and positive"
            )
        if (
            not isfinite(self.twist2_reference_position_deadband_m)
            or self.twist2_reference_position_deadband_m < 0.0
        ):
            raise ValueError(
                "Isaac twist2_reference_position_deadband_m must be finite and "
                "nonnegative"
            )
        if (
            not isfinite(self.twist2_locomotion_full_blend_speed_m_s)
            or self.twist2_locomotion_full_blend_speed_m_s <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_locomotion_full_blend_speed_m_s must be finite "
                "and positive"
            )
        if (
            not isfinite(self.twist2_locomotion_blend_rate_per_second)
            or self.twist2_locomotion_blend_rate_per_second <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_locomotion_blend_rate_per_second must be finite "
                "and positive"
            )
        if (
            not isfinite(self.twist2_hoi_arrival_hold_seconds)
            or self.twist2_hoi_arrival_hold_seconds < 0.0
        ):
            raise ValueError(
                "Isaac twist2_hoi_arrival_hold_seconds must be finite and "
                "nonnegative"
            )
        if (
            not isfinite(self.twist2_turn_in_place_threshold_degrees)
            or not 0.0 < self.twist2_turn_in_place_threshold_degrees < 180.0
        ):
            raise ValueError(
                "Isaac twist2_turn_in_place_threshold_degrees must be between 0 and 180"
            )
        if (
            not isfinite(self.twist2_turn_resume_threshold_degrees)
            or not 0.0 < self.twist2_turn_resume_threshold_degrees
            < self.twist2_turn_in_place_threshold_degrees
        ):
            raise ValueError(
                "Isaac twist2_turn_resume_threshold_degrees must be positive and "
                "smaller than twist2_turn_in_place_threshold_degrees"
            )
        if (
            not isfinite(self.twist2_max_yaw_rate_degrees_per_second)
            or self.twist2_max_yaw_rate_degrees_per_second <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_max_yaw_rate_degrees_per_second must be finite and positive"
            )
        if (
            not isfinite(self.twist2_yaw_acceleration_degrees_per_second2)
            or self.twist2_yaw_acceleration_degrees_per_second2 <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_yaw_acceleration_degrees_per_second2 must be finite and positive"
            )
        if (
            not isfinite(self.twist2_turn_brake_speed_m_s)
            or self.twist2_turn_brake_speed_m_s < 0.0
        ):
            raise ValueError(
                "Isaac twist2_turn_brake_speed_m_s must be finite and nonnegative"
            )
        if (
            not isfinite(self.twist2_arc_turn_speed_m_s)
            or self.twist2_arc_turn_speed_m_s <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_arc_turn_speed_m_s must be finite and positive"
            )
        if (
            not isfinite(self.twist2_speed_acceleration_m_s2)
            or self.twist2_speed_acceleration_m_s2 <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_speed_acceleration_m_s2 must be finite and positive"
            )
        if (
            not isfinite(self.twist2_min_turning_radius_m)
            or self.twist2_min_turning_radius_m <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_min_turning_radius_m must be finite and positive"
            )
        if (
            not isfinite(self.twist2_in_place_yaw_rate_degrees_per_second)
            or self.twist2_in_place_yaw_rate_degrees_per_second <= 0.0
        ):
            raise ValueError(
                "Isaac twist2_in_place_yaw_rate_degrees_per_second must be "
                "finite and positive"
            )
        if not isfinite(self.twist2_turn_clip_playback_rate) or self.twist2_turn_clip_playback_rate <= 0:
            raise ValueError("Isaac twist2_turn_clip_playback_rate must be finite and positive")
        if not isfinite(self.twist2_turn_clip_blend_seconds) or self.twist2_turn_clip_blend_seconds <= 0:
            raise ValueError("Isaac twist2_turn_clip_blend_seconds must be finite and positive")
        if self.navigation_planner not in {"direct", "grid_aabb"}:
            raise ValueError("Isaac navigation_planner must be 'direct' or 'grid_aabb'")
        if not isfinite(self.navigation_grid_resolution_m) or self.navigation_grid_resolution_m <= 0:
            raise ValueError("Isaac navigation_grid_resolution_m must be finite and positive")
        if not isfinite(self.navigation_agent_radius_m) or self.navigation_agent_radius_m < 0:
            raise ValueError("Isaac navigation_agent_radius_m must be finite and nonnegative")
        if not isfinite(self.navigation_clearance_weight) or self.navigation_clearance_weight < 0:
            raise ValueError("Isaac navigation_clearance_weight must be finite and nonnegative")
        if not isfinite(self.navigation_soft_clearance_m) or self.navigation_soft_clearance_m < 0:
            raise ValueError("Isaac navigation_soft_clearance_m must be finite and nonnegative")
        if not isfinite(self.navigation_heading_lead_m) or self.navigation_heading_lead_m < 0:
            raise ValueError("Isaac navigation_heading_lead_m must be finite and nonnegative")
        if (
            not isfinite(self.navigation_obstacle_max_planar_area_m2)
            or self.navigation_obstacle_max_planar_area_m2 <= 0
        ):
            raise ValueError(
                "Isaac navigation_obstacle_max_planar_area_m2 must be finite and positive"
            )
        if (
            not isfinite(self.navigation_replan_deviation_m)
            or self.navigation_replan_deviation_m <= 0
        ):
            raise ValueError(
                "Isaac navigation_replan_deviation_m must be finite and positive"
            )
        if (
            not isfinite(self.navigation_replan_interval_seconds)
            or self.navigation_replan_interval_seconds <= 0
        ):
            raise ValueError(
                "Isaac navigation_replan_interval_seconds must be finite and positive"
            )
        if self.navigation_replan_confirmations <= 0:
            raise ValueError("Isaac navigation_replan_confirmations must be positive")
        if (
            not isfinite(self.navigation_dynamic_prediction_horizon_seconds)
            or self.navigation_dynamic_prediction_horizon_seconds < 0.0
        ):
            raise ValueError(
                "Isaac navigation_dynamic_prediction_horizon_seconds must be finite and nonnegative"
            )
        if (
            not isfinite(self.navigation_dynamic_prediction_max_speed_m_s)
            or self.navigation_dynamic_prediction_max_speed_m_s <= 0.0
        ):
            raise ValueError(
                "Isaac navigation_dynamic_prediction_max_speed_m_s must be finite and positive"
            )
        for name, value in (
            ("position_target_kp_scale", self.position_target_kp_scale),
            ("position_target_kd_scale", self.position_target_kd_scale),
            ("physical_navigation_fall_height_m", self.physical_navigation_fall_height_m),
            ("physical_navigation_fall_tilt_degrees", self.physical_navigation_fall_tilt_degrees),
            ("physical_navigation_stall_timeout_seconds", self.physical_navigation_stall_timeout_seconds),
            ("physical_navigation_waypoint_radius_m", self.physical_navigation_waypoint_radius_m),
            ("physical_navigation_lookahead_m", self.physical_navigation_lookahead_m),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"Isaac {name} must be finite and positive")
        if self.usd_path is not None and not str(self.usd_path).strip():
            raise ValueError("Isaac humanoid usd_path cannot be empty")
        if self.usd_variants is not None:
            if self.representation != "articulation" or not isinstance(self.usd_variants, Mapping):
                raise ValueError("usd_variants requires an articulation and a mapping of variant names")
            for group, choice in self.usd_variants.items():
                if not all(isinstance(v, str) and v.strip() for v in (group, choice)):
                    raise ValueError("USD variant set and selection names must be non-empty strings")
        for source, target in self.joint_aliases.items():
            if not str(source).strip() or not str(target).strip():
                raise ValueError("Isaac joint aliases need non-empty names")
        for action, path in self.animation_assets.items():
            if not action.strip() or not str(path).strip():
                raise ValueError("Isaac animation mappings need non-empty names and paths")

    def to_worker_payload(self) -> dict[str, object]:
        self.validate()
        return {
            "name": self.name,
            "robot": self.robot,
            "representation": self.representation,
            "mesh_library": str(Path(self.mesh_library).resolve()) if self.mesh_library else None,
            "usd_path": str(Path(self.usd_path).expanduser().resolve()) if self.usd_path else None,
            "usd_variants": None if self.usd_variants is None else dict(self.usd_variants),
            "animation_assets": {
                name: str(Path(path).expanduser().resolve())
                for name, path in self.animation_assets.items()
            },
            "joint_aliases": {
                str(source): str(target)
                for source, target in self.joint_aliases.items()
            },
            "execution_mode": self.execution_mode,
            "navigation_controller": self.navigation_controller,
            "navigation_planner": self.navigation_planner,
            "navigation_grid_resolution_m": float(self.navigation_grid_resolution_m),
            "navigation_agent_radius_m": float(self.navigation_agent_radius_m),
            "navigation_clearance_weight": float(self.navigation_clearance_weight),
            "navigation_soft_clearance_m": float(self.navigation_soft_clearance_m),
            "navigation_heading_lead_m": float(self.navigation_heading_lead_m),
            "navigation_obstacle_max_planar_area_m2": float(
                self.navigation_obstacle_max_planar_area_m2
            ),
            "navigation_replan_deviation_m": float(
                self.navigation_replan_deviation_m
            ),
            "navigation_replan_interval_seconds": float(
                self.navigation_replan_interval_seconds
            ),
            "navigation_replan_confirmations": int(
                self.navigation_replan_confirmations
            ),
            "navigation_dynamic_prediction_horizon_seconds": float(
                self.navigation_dynamic_prediction_horizon_seconds
            ),
            "navigation_dynamic_prediction_max_speed_m_s": float(
                self.navigation_dynamic_prediction_max_speed_m_s
            ),
            "physical_navigation_lookahead_m": float(
                self.physical_navigation_lookahead_m
            ),
            "position_target_kp_scale": float(self.position_target_kp_scale),
            "position_target_kd_scale": float(self.position_target_kd_scale),
            "locomotion_policy_path": (
                str(Path(self.locomotion_policy_path).expanduser().resolve())
                if self.locomotion_policy_path is not None else None
            ),
            "locomotion_policy_config_path": (
                str(Path(self.locomotion_policy_config_path).expanduser().resolve())
                if self.locomotion_policy_config_path is not None else None
            ),
            "locomotion_policy_joint_order": self.locomotion_policy_joint_order,
            "velocity_policy_max_yaw_rate_rad_s": float(
                self.velocity_policy_max_yaw_rate_rad_s
            ),
            "velocity_policy_speed_acceleration_m_s2": float(
                self.velocity_policy_speed_acceleration_m_s2
            ),
            "velocity_policy_turn_in_place_threshold_degrees": float(
                self.velocity_policy_turn_in_place_threshold_degrees
            ),
            "velocity_policy_turn_resume_threshold_degrees": float(
                self.velocity_policy_turn_resume_threshold_degrees
            ),
            "twist2_policy_path": (
                str(Path(self.twist2_policy_path).expanduser().resolve())
                if self.twist2_policy_path is not None else None
            ),
            "twist2_action_scale": float(self.twist2_action_scale),
            "twist2_hoi_output_mode": self.twist2_hoi_output_mode,
            "twist2_hoi_upper_body_blend": float(
                self.twist2_hoi_upper_body_blend
            ),
            "twist2_heading_gain": float(self.twist2_heading_gain),
            "twist2_reference_position_gain": float(
                self.twist2_reference_position_gain
            ),
            "twist2_reference_max_speed_m_s": float(
                self.twist2_reference_max_speed_m_s
            ),
            "twist2_reference_position_deadband_m": float(
                self.twist2_reference_position_deadband_m
            ),
            "twist2_locomotion_full_blend_speed_m_s": float(
                self.twist2_locomotion_full_blend_speed_m_s
            ),
            "twist2_locomotion_blend_rate_per_second": float(
                self.twist2_locomotion_blend_rate_per_second
            ),
            "twist2_hoi_arrival_hold_seconds": float(
                self.twist2_hoi_arrival_hold_seconds
            ),
            "twist2_turn_in_place_threshold_degrees": float(
                self.twist2_turn_in_place_threshold_degrees
            ),
            "twist2_turn_resume_threshold_degrees": float(
                self.twist2_turn_resume_threshold_degrees
            ),
            "twist2_max_yaw_rate_degrees_per_second": float(
                self.twist2_max_yaw_rate_degrees_per_second
            ),
            "twist2_yaw_acceleration_degrees_per_second2": float(
                self.twist2_yaw_acceleration_degrees_per_second2
            ),
            "twist2_turn_brake_speed_m_s": float(
                self.twist2_turn_brake_speed_m_s
            ),
            "twist2_arc_turn_speed_m_s": float(
                self.twist2_arc_turn_speed_m_s
            ),
            "twist2_speed_acceleration_m_s2": float(
                self.twist2_speed_acceleration_m_s2
            ),
            "twist2_min_turning_radius_m": float(
                self.twist2_min_turning_radius_m
            ),
            "twist2_in_place_yaw_rate_degrees_per_second": float(
                self.twist2_in_place_yaw_rate_degrees_per_second
            ),
            "twist2_turn_state_enabled": bool(self.twist2_turn_state_enabled),
            "twist2_turn_clip_playback_rate": float(self.twist2_turn_clip_playback_rate),
            "twist2_turn_use_source_yaw_rate": bool(
                self.twist2_turn_use_source_yaw_rate
            ),
            "twist2_turn_clip_blend_seconds": float(self.twist2_turn_clip_blend_seconds),
            "twist2_reset_history_at_waypoints": bool(
                self.twist2_reset_history_at_waypoints
            ),
            "physical_navigation_fall_height_m": float(
                self.physical_navigation_fall_height_m
            ),
            "physical_navigation_fall_tilt_degrees": float(
                self.physical_navigation_fall_tilt_degrees
            ),
            "physical_navigation_stall_timeout_seconds": float(
                self.physical_navigation_stall_timeout_seconds
            ),
            "physical_navigation_waypoint_radius_m": float(
                self.physical_navigation_waypoint_radius_m
            ),
            "anim_transition": float(self.anim_transition),
            "ground_contact_clearance_cm": float(self.ground_contact_clearance),
            "turn_rate_degrees_per_second": float(self.turn_rate_degrees_per_second),
        }
