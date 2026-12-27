"""Isaac Sim process owned by :class:`IsaacProcessClient`.

This file is executed with Isaac Sim's ``python.bat``.  Keep all Kit imports
below ``SimulationApp`` construction so importing ``moveanyx`` in a normal
Python interpreter never loads Omniverse.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import json
from math import atan2, cos, radians, sin, tan
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import traceback
import uuid
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from moveanyx.replay.tracks import ArticulatedHoiNavReplay

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MoveAnyX Isaac worker")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--token", required=True)
    parser.add_argument("--config", required=True, type=Path)
    return parser.parse_args()


def _yaw_quaternion(yaw_radians: float) -> np.ndarray:
    return np.asarray((cos(yaw_radians * 0.5), 0.0, 0.0, sin(yaw_radians * 0.5)))


def _quaternion_yaw(quaternion: np.ndarray) -> float:
    w, x, y, z = normalize_wxyz(quaternion)
    return atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate_inverse_wxyz(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate a world-space vector into the quaternion's local frame."""
    w, x, y, z = normalize_wxyz(quaternion)
    q = np.asarray((x, y, z), dtype=np.float64)
    value = np.asarray(vector, dtype=np.float64)
    return (
        value * (2.0 * w * w - 1.0)
        - 2.0 * w * np.cross(q, value)
        + 2.0 * q * float(np.dot(q, value))
    )


def _sanitize_prim_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", value.strip())
    if not cleaned:
        cleaned = "Humanoid"
    if cleaned[0].isdigit():
        cleaned = "Humanoid_" + cleaned
    return cleaned


def _g1_position_gains(name: str) -> tuple[float, float]:
    """Return conservative G1 joint-space PD gains in SI units.

    The imported URDF preserves effort limits but does not author stiffness or
    damping.  Position targets therefore need explicit gains before they can
    support the floating base against gravity.
    """
    if "knee" in name:
        return 150.0, 4.0
    if "hip" in name:
        return 100.0, 3.0
    if "ankle" in name:
        return 40.0, 2.0
    if "waist" in name:
        return 100.0, 3.0
    if "shoulder" in name or "elbow" in name:
        return 40.0, 1.5
    if "wrist" in name:
        return 20.0, 0.8
    return 40.0, 1.5


class Twist2OnnxSidecar:
    """Synchronous JSON-lines client for the normal-Python ONNX process."""

    def __init__(self, python_path: str | Path, model_path: str | Path):
        script = Path(__file__).with_name("twist2_policy_server.py").resolve()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            [str(python_path), str(script), "--model", str(model_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
            creationflags=creationflags,
        )
        hello = self.request({"command": "hello"})
        if hello.get("input_size") != 1432 or hello.get("output_size") != 29:
            self.close(force=True)
            raise ValueError(f"unexpected TWIST2 sidecar contract: {hello}")

    def request(self, value: dict[str, Any]) -> dict[str, Any]:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("TWIST2 sidecar pipes are unavailable")
        if self.process.poll() is not None:
            raise RuntimeError(f"TWIST2 sidecar exited with code {self.process.returncode}")
        self.process.stdin.write(json.dumps(value, separators=(",", ":")) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"TWIST2 sidecar closed its output (exit={self.process.poll()})"
            )
        response = json.loads(line)
        if not response.get("ok", False):
            raise RuntimeError(
                f"TWIST2 sidecar {response.get('error_type', 'error')}: "
                f"{response.get('error', '')}"
            )
        return response

    def infer(self, observation: np.ndarray) -> np.ndarray:
        response = self.request({
            "command": "infer",
            "observation": np.asarray(observation, dtype=np.float32).tolist(),
        })
        return np.asarray(response["action"], dtype=np.float32).reshape(29)

    def close(self, *, force: bool = False) -> None:
        if self.process.poll() is None and not force:
            try:
                self.request({"command": "shutdown"})
            except Exception:
                force = True
        if self.process.poll() is None:
            if force:
                self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)


@dataclass
class NavigationState:
    state: str = "Idle"
    error: str = ""
    destination: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceptance_radius: float = 0.15
    speed: float = 0.0
    route_points: list[list[float]] = field(default_factory=list)
    route_index: int = 0
    phase_distance: float = 0.0
    locomotion: Any = None
    elapsed_seconds: float = 0.0
    stalled_seconds: float = 0.0
    best_remaining: float = float("inf")
    best_heading_error: float = float("inf")
    last_replan_seconds: float = -1.0e9
    replan_count: int = 0
    replan_failure_count: int = 0
    last_replan_error: str = ""
    replan_trigger_count: int = 0
    route_deviation_m: float = 0.0
    nearest_obstacle_distance_m: float = float("inf")
    current_route_blocked: bool = False
    dynamic_waiting: bool = False
    dynamic_evasion_active: bool = False
    dynamic_obstacle_count: int = 0
    dynamic_obstacle_max_speed_m_s: float = 0.0
    root_write_count_at_start: int = 0
    fallen: bool = False


@dataclass
class RobotState:
    identifier: str
    name: str
    prim_path: str
    articulation_prim_path: str
    robot: Any
    config: dict[str, Any]
    scheduler: AnimationScheduler
    robot_joint_indices: np.ndarray
    spawn_position: np.ndarray
    spawn_orientation: np.ndarray
    animation_anchor_position: np.ndarray
    animation_anchor_orientation: np.ndarray
    spawn_support_z: float | None = None
    active_animation_key: tuple[int, str] | None = None
    animation_previous_root_translation: np.ndarray | None = None
    animation_previous_root_orientation: np.ndarray | None = None
    navigation: NavigationState = field(default_factory=NavigationState)
    desired_qpos: np.ndarray | None = None
    desired_position: np.ndarray | None = None
    desired_orientation: np.ndarray | None = None
    locomotion_enabled: bool = False
    locomotion_speed_m_s: float = 0.0
    locomotion_draw_debug: bool = False
    root_write_count: int = 0
    joint_target_commands: int = 0
    locomotion_policy: Any | None = None
    policy_joint_names: tuple[str, ...] = ()
    policy_to_robot_indices: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    robot_to_policy_indices: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    policy_nominal: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )
    policy_robot_nominal: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )
    policy_previous_action: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )
    policy_action_scale: float = 0.0
    velocity_policy_command_speed: float = 0.0
    velocity_policy_turning_in_place: bool = False
    twist2_policy: Any | None = None
    twist2_history: np.ndarray = field(
        default_factory=lambda: np.zeros((10, 127), dtype=np.float32)
    )
    twist2_last_action: np.ndarray = field(
        default_factory=lambda: np.zeros(29, dtype=np.float32)
    )
    twist2_reference_speed: float = 0.0
    twist2_reference_yaw_rate: float = 0.0
    twist2_reference_height: float = 0.8
    twist2_action_rms: float = 0.0
    twist2_braking_for_turn: bool = False
    twist2_turning_in_place: bool = False
    twist2_command_speed: float = 0.0
    twist2_command_yaw_rate: float = 0.0
    twist2_turn_action: str = ""
    twist2_turn_phase_seconds: float = 0.0
    twist2_turn_transition_reference: np.ndarray | None = None
    twist2_turn_cycle_count: int = 0
    navigation_root_drive_enabled: bool = False
    navigation_root_drive_stage_id: int = 0
    navigation_root_drive_body_id: int = 0
    navigation_root_drive_mass_kg: float = 0.0
    navigation_reference_root_position: np.ndarray | None = None
    navigation_reference_root_orientation: np.ndarray | None = None
    navigation_reference_world_velocity: np.ndarray | None = None
    navigation_reference_angular_velocity: np.ndarray | None = None
    navigation_root_drive_force_n: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    navigation_root_drive_torque_nm: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    navigation_root_drive_samples: int = 0


@dataclass
class ReplayObjectState:
    role: str
    translate_op: Any
    orient_op: Any
    prim_path: str = ""
    rigid_prim: Any | None = None
    dynamic: bool = False
    initialized: bool = False
    reference_position: np.ndarray | None = None
    reference_orientation: np.ndarray | None = None
    reference_linear_velocity: np.ndarray | None = None
    reference_angular_velocity: np.ndarray | None = None
    max_tracking_error_m: float = 0.0
    applied_force_samples: int = 0
    teleport_count: int = 0
    pending_force_n: np.ndarray | None = None
    pending_torque_nm: np.ndarray | None = None
    filtered_humanoid_colliders: int = 0
    active_hand_colliders: int = 0
    contact_sensor: Any | None = None
    hand_body_paths: dict[str, str] = field(default_factory=dict)
    hand_probe_paths: dict[str, tuple[str, ...]] = field(default_factory=dict)
    local_bounds_minimum: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    local_bounds_maximum: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    left_hand_contact: bool = False
    right_hand_contact: bool = False
    left_hand_raw_contact: bool = False
    right_hand_raw_contact: bool = False
    left_hand_surface_distance_m: float = float("inf")
    right_hand_surface_distance_m: float = float("inf")
    contact_force_n: float = 0.0
    contact_count: int = 0
    left_contact_frames: int = 0
    right_contact_frames: int = 0
    bilateral_contact_frames: int = 0
    bilateral_contact_streak: int = 0
    grasp_joint_path: str = ""
    grasp_anchor_body_path: str = ""
    grasp_secondary_joint_path: str = ""
    grasp_secondary_anchor_body_path: str = ""
    grasp_secondary_active: bool = False
    grasp_secondary_acquired_count: int = 0
    grasp_secondary_released_count: int = 0
    grasp_acquired_count: int = 0
    grasp_released_count: int = 0
    grasp_broken_count: int = 0
    grasp_active: bool = False
    grasp_acquisition_kind: str = ""
    grasp_acquired_source_frame: float = -1.0
    grasp_released_source_frame: float = -1.0
    lift_source_frame: int = 0
    release_source_frame: int = 0
    initial_position_m: np.ndarray | None = None
    maximum_position_z_m: float = float("-inf")


@dataclass
class ReplayCameraMount:
    view: str
    channel: str | None
    offset: dict[str, Any]
    pose_in_root: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class ReplayState:
    identifier: str
    replay: ArticulatedHoiNavReplay
    robot_state: RobotState
    object_prims: dict[str, ReplayObjectState]
    object_physics: dict[str, Any] = field(default_factory=dict)
    # Public actor-local centimetres. Keep object adaptation separate from root.
    task_offset_cm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    root_offset_cm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    arm_adapter: Any = None
    foot_support: Any = None
    foot_grounding_enabled: bool = True
    support_lift_m: float = 0.
    diagnostic_wrist_paths: dict[str, str] = field(default_factory=dict)
    sensor_mounts: dict[str, ReplayCameraMount] = field(default_factory=dict)
    pending_reference_qpos: np.ndarray | None = None
    pending_reference_world_velocity: np.ndarray | None = None
    pending_reference_yaw_rate: float = 0.0
    pending_reference_root_position: np.ndarray | None = None
    pending_reference_root_orientation: np.ndarray | None = None
    pending_reference_root_angular_velocity: np.ndarray | None = None
    previous_reference_root_position: np.ndarray | None = None
    previous_reference_root_orientation: np.ndarray | None = None
    robot_reference_initialized: bool = False
    root_write_count_at_execution_start: int = 0
    twist2_locomotion_phase_seconds: float = 0.0
    twist2_locomotion_blend: float = 0.0
    twist2_locomotion_native_speed_m_s: float = 0.0
    reference_route_origin_position: np.ndarray | None = None
    reference_route_origin_public_m: np.ndarray | None = None
    previous_reference_route_position: np.ndarray | None = None
    reference_route_yaw_radians: float | None = None
    reference_route_has_moved: bool = False
    filtered_object_root_compensation: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    direct_root_drive_enabled: bool = False
    direct_root_drive_stage_id: int = 0
    direct_root_drive_body_id: int = 0
    direct_root_drive_mass_kg: float = 0.0
    direct_root_drive_force_n: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    direct_root_drive_torque_nm: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    direct_root_drive_samples: int = 0


@dataclass
class SensorState:
    identifier: str
    prim_path: str
    camera: Any
    config: dict[str, Any]
    xform: Any = None
    camera_channels: Any = None
    point_tracker: Any = None
    camera_writer_owned: bool = False
    spatial: dict[str, Any] = field(default_factory=dict)
    parent_humanoid: str | None = None
    relative_pose: dict[str, float] = field(default_factory=dict)
    capture_receipts: list[dict[str, Any]] = field(default_factory=list)

    def get_world_pose(self) -> tuple[Any, Any]:
        if self.camera is not None:
            return self.camera.get_world_pose(camera_axes="world")
        return self.xform.get_world_pose()

    def set_world_pose(self, position: Any, orientation: Any) -> None:
        if self.camera is not None:
            self.camera.set_world_pose(position=position, orientation=orientation, camera_axes="world")
        else:
            self.xform.set_world_pose(position=position, orientation=orientation)

    def reset_history(self) -> None:
        if self.camera_channels is not None:
            self.camera_channels.reset_history()
        for sensor in self.spatial.values():
            sensor.reset_history()


class IsaacRuntime:
    """All Kit-facing state.  One instance lives on Kit's main thread."""

    def __init__(self, config: dict[str, Any], simulation_app: Any):
        from isaacsim.core.api import World

        self.config = config
        self.app = simulation_app
        self.physics_dt = float(config["physics_delta_time"])
        self.rendering_dt = float(config["rendering_delta_time"])
        self.control_dt = float(config["control_delta_time"])
        self.physics_steps_per_control = int(round(self.control_dt / self.physics_dt))
        self.default_g1_usd = Path(config["g1_usd"]).resolve()
        self._World = World
        self.world: Any | None = None
        self.world_name = ""
        self.running = False
        self.humanoids: dict[str, RobotState] = {}
        self.replays: dict[str, ReplayState] = {}
        self.sensors: dict[str, SensorState] = {}
        self._playing_camera_capture = None
        self._playing_capture_keys: tuple[str, ...] = ()
        self._playing_camera_frame = None
        self._playing_camera_history_aligned = False
        self._playing_camera_drain_updates = 0
        self._playing_camera_time_sampled_stage = False
        version_file = Path(config["isaac_root"]) / "VERSION"
        self._isaac_version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else ""
        from moveanyx.backend.isaac.replay.mesh_runtime import MeshRuntime
        self.mesh_runtime = MeshRuntime(self)
        self._navigation_geometry_cache_key: tuple[str, float] | None = None
        self._navigation_static_obstacles: tuple[Any, ...] = ()
        self._navigation_dynamic_specs: tuple[dict[str, Any], ...] = ()
        self._navigation_dynamic_pose_history: dict[str, tuple[float, np.ndarray]] = {}
        self._last_sensor_render_physics_frame = -1
        self._new_world(add_ground=False)

    def _new_world(self, *, add_ground: bool) -> None:
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import create_new_stage
        from moveanyx.backend.isaac.capture.camera_channels import InstanceIds

        self._close_playing_camera_capture()
        for state in tuple(self.sensors.values()):
            self.destroy_sensor({"identifier": state.identifier})
        if World.instance() is not None:
            World.clear_instance()
        create_new_stage()
        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.physics_dt,
            rendering_dt=self.rendering_dt,
        )
        if add_ground:
            self.world.scene.add_default_ground_plane()
        self.humanoids.clear()
        self.replays.clear()
        self.sensors.clear()
        self._sensor_instance_ids = InstanceIds()
        self._navigation_geometry_cache_key = None
        self._navigation_static_obstacles = ()
        self._navigation_dynamic_specs = ()
        self._navigation_dynamic_pose_history.clear()
        self._last_sensor_render_physics_frame = -1
        self._collection_render_group = 0
        self.running = False

    def _wait_for_stage(self, timeout_seconds: float = 10.0) -> None:
        from isaacsim.core.utils.stage import is_stage_loading

        deadline = time.monotonic() + timeout_seconds
        updates = 0
        while is_stage_loading():
            if time.monotonic() >= deadline:
                print(
                    f"[moveanyx.isaac] stage_loading_timeout updates={updates}",
                    flush=True,
                )
                return
            self.app.update()
            updates += 1

    def load_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        from isaacsim.core.utils.stage import add_reference_to_stage

        value = str(payload["world"])
        path = Path(value).expanduser()
        is_file = path.is_file()
        if is_file and path.suffix.lower() not in {".usd", ".usda", ".usdc"}:
            raise ValueError("Isaac world must be a USD file or the name 'empty'")
        if not is_file and value.lower() not in {"empty", "default", "ground"}:
            raise FileNotFoundError(path.resolve())
        self._new_world(add_ground=not is_file)
        representation = "empty_ground"
        if is_file:
            add_reference_to_stage(str(path.resolve()), "/World/Environment")
            self._wait_for_stage()
            representation = "usd_reference"
        self.world_name = value
        return {
            "world": value,
            "representation": representation,
            "physics_delta_time": self.physics_dt,
            "rendering_delta_time": self.rendering_dt,
            "fix_map": False,
        }

    def start_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._close_playing_camera_capture()
        self.world.reset()
        self._initialize_robot_mappings()
        self._initialize_sensors()
        self._update_sensor_mounts()
        self._sample_spatial_sensor_poses()
        self.running = True
        return {"running": True, "world": self.world_name}

    def stop_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._close_playing_camera_capture()
        self.world.stop()
        self.running = False
        return {"running": False, "world": self.world_name}

    def step_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        frames = int(payload.get("frames", 1))
        render = bool(payload.get("render", True))
        if frames <= 0:
            raise ValueError("frames must be positive")
        if not self.running:
            self.start_world({})
        from moveanyx.contact.ground_contact import capture_driven_render
        policies=[state.replay.manifest.get("task_hand_pose_policy") for state in self.replays.values()]
        policies += [state.sampler.manifest.get("task_hand_pose_policy") for state in self.mesh_runtime.replays.values()]
        camera_count = sum(state.camera is not None for state in self.sensors.values())
        capture_render = self._playing_camera_capture is not None or capture_driven_render(
            self.config.get("headless", True), policies, camera_count,
        )
        for _ in range(frames):
            self.mesh_runtime.tick(self.control_dt)
            self._control_tick()
            for _ in range(self.physics_steps_per_control):
                self._reapply_replay_object_drives()
                self._reapply_direct_qpos_root_drives()
                self._reapply_navigation_root_drives()
                self.world.step(render=False)
                self._reapply_kinematic_states()
            self._sync_kinematic_transforms()
            for replay in self.replays.values():
                self._refresh_tracked_replay_cameras(replay)
            self._update_sensor_mounts()
            self._sample_spatial_sensor_poses()
            if render and not capture_render:
                self.world.render()
        return {
            "render_policy": "sensor_capture" if capture_render else "world_step",
            "frames": frames,
            "physics_steps": frames * self.physics_steps_per_control,
            "simulation_time": float(self.world.current_time),
        }

    def _reapply_replay_object_drives(self) -> None:
        """Recompute HOI PD drives at every PhysX substep.

        Reapplying a force computed only at the 30 Hz control boundary makes a
        light prop overshoot for the remaining 120 Hz physics substeps.  Read
        the live velocity here so damping responds within the control frame.
        """
        for replay in self.replays.values():
            if replay.object_physics.get("mode") != "dynamic_pd":
                continue
            for state in replay.object_prims.values():
                if (
                    not state.dynamic or state.rigid_prim is None
                    or not state.initialized
                    or state.reference_position is None
                    or state.reference_orientation is None
                ):
                    continue
                force, torque = self._compute_replay_object_drive(replay, state)
                state.pending_force_n = force
                state.pending_torque_nm = torque
                state.rigid_prim.apply_forces_and_torques_at_pos(
                    forces=force.reshape(1, 3).astype(np.float32),
                    torques=torque.reshape(1, 3).astype(np.float32),
                )

    def _reapply_direct_qpos_root_drives(self) -> None:
        """Track the authored floating root with a physical PD wrench.

        This is direct qpos tracking: it uses no policy, no TWIST/SONIC
        inference and no per-frame root pose writes.  Forces and torques are
        recomputed at every PhysX substep from the live pelvis state.
        """
        for replay in self.replays.values():
            config = replay.robot_state.config
            if not (
                config.get("execution_mode") == "position_target"
                and config.get("navigation_controller") == "reference_replay"
                and replay.robot_reference_initialized
                and replay.direct_root_drive_enabled
                and replay.pending_reference_root_position is not None
                and replay.pending_reference_root_orientation is not None
            ):
                continue
            robot = replay.robot_state.robot
            actual_position, actual_orientation = robot.get_world_pose()
            actual_position = np.asarray(actual_position, dtype=np.float64)
            actual_orientation = normalize_wxyz(actual_orientation)
            actual_linear = np.asarray(
                robot.get_linear_velocity(), dtype=np.float64,
            )
            actual_angular = np.asarray(
                robot.get_angular_velocity(), dtype=np.float64,
            )
            reference_linear = (
                np.zeros(3, dtype=np.float64)
                if replay.pending_reference_world_velocity is None else
                np.asarray(replay.pending_reference_world_velocity, dtype=np.float64)
            )
            reference_angular = (
                np.zeros(3, dtype=np.float64)
                if replay.pending_reference_root_angular_velocity is None else
                np.asarray(
                    replay.pending_reference_root_angular_velocity,
                    dtype=np.float64,
                )
            )
            position_error = (
                np.asarray(replay.pending_reference_root_position, dtype=np.float64)
                - actual_position
            )
            orientation_delta = multiply_wxyz(
                np.asarray(
                    replay.pending_reference_root_orientation, dtype=np.float64,
                ),
                inverse_wxyz(actual_orientation),
            )
            if orientation_delta[0] < 0.0:
                orientation_delta = -orientation_delta
            vector = orientation_delta[1:]
            norm = float(np.linalg.norm(vector))
            rotation_error = (
                np.zeros(3, dtype=np.float64)
                if norm < 1.0e-9 else
                vector / norm * (2.0 * atan2(
                    norm, max(float(orientation_delta[0]), 1.0e-9),
                ))
            )
            mass = max(replay.direct_root_drive_mass_kg, 1.0)
            force = (
                float(config.get(
                    "direct_root_position_stiffness_n_m", 2000.0,
                )) * position_error
                + float(config.get(
                    "direct_root_position_damping_n_s_m", 500.0,
                )) * (reference_linear - actual_linear)
                + np.asarray((0.0, 0.0, mass * 9.81), dtype=np.float64)
            )
            torque = (
                float(config.get(
                    "direct_root_rotation_stiffness_nm_rad", 500.0,
                )) * rotation_error
                + float(config.get(
                    "direct_root_rotation_damping_nm_s_rad", 50.0,
                )) * (reference_angular - actual_angular)
            )

            def limited(value: np.ndarray, maximum: float) -> np.ndarray:
                magnitude = float(np.linalg.norm(value))
                return (
                    value if magnitude <= maximum else
                    value * (maximum / magnitude)
                )

            force = limited(force, float(config.get(
                "direct_root_max_force_n", 1800.0,
            )))
            torque = limited(torque, float(config.get(
                "direct_root_max_torque_nm", 600.0,
            )))
            # Use the low-level PhysX interface so the existing articulation
            # tensor view remains authoritative.  A balanced force couple
            # realizes the requested torque without creating a second rigid
            # body tensor view for the pelvis.
            import carb
            import omni.physx

            interface = omni.physx.get_physx_simulation_interface()
            interface.apply_force_at_pos(
                replay.direct_root_drive_stage_id,
                replay.direct_root_drive_body_id,
                carb.Float3(*map(float, force)),
                carb.Float3(*map(float, actual_position)),
            )
            torque_norm = float(np.linalg.norm(torque))
            if torque_norm > 1.0e-9:
                basis = (
                    np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
                    if abs(float(torque[0])) < 0.8 * torque_norm else
                    np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
                )
                lever_direction = np.cross(torque, basis)
                lever_direction /= max(
                    float(np.linalg.norm(lever_direction)), 1.0e-9,
                )
                lever = 0.20 * lever_direction
                couple_force = np.cross(torque, lever) / (
                    2.0 * float(np.dot(lever, lever))
                )
                for signed_lever, signed_force in (
                    (lever, couple_force), (-lever, -couple_force),
                ):
                    interface.apply_force_at_pos(
                        replay.direct_root_drive_stage_id,
                        replay.direct_root_drive_body_id,
                        carb.Float3(*map(float, signed_force)),
                        carb.Float3(*map(float, actual_position + signed_lever)),
                    )
            replay.direct_root_drive_force_n = force.copy()
            replay.direct_root_drive_torque_nm = torque.copy()
            replay.direct_root_drive_samples += 1

    def _initialize_navigation_root_drive(self, state: RobotState) -> None:
        """Resolve the floating pelvis body used by direct navigation replay."""
        if state.navigation_root_drive_enabled:
            return
        import omni.usd
        from pxr import PhysicsSchemaTools, Usd, UsdUtils

        stage = omni.usd.get_context().get_stage()
        state.navigation_root_drive_stage_id = int(
            UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        )
        state.navigation_root_drive_body_id = int(
            PhysicsSchemaTools.sdfPathToInt(state.articulation_prim_path)
        )
        robot_root = stage.GetPrimAtPath(state.prim_path)
        masses = []
        for prim in Usd.PrimRange(robot_root, Usd.TraverseInstanceProxies()):
            value = prim.GetAttribute("physics:mass").Get()
            if value is not None and np.isfinite(float(value)):
                masses.append(float(value))
        state.navigation_root_drive_mass_kg = float(sum(masses))
        if state.navigation_root_drive_mass_kg <= 0.0:
            state.navigation_root_drive_mass_kg = 34.4
        state.navigation_root_drive_enabled = True
        print(
            "[moveanyx.isaac] navigation_qpos_root_drive "
            f"body={state.articulation_prim_path} "
            f"mass_kg={state.navigation_root_drive_mass_kg:.3f} "
            "policy_solver=none",
            flush=True,
        )

    def _reapply_navigation_root_drives(self) -> None:
        """Apply physical root PD for joint-position navigation at every substep.

        The root is initialized once.  During navigation this method applies a
        PhysX wrench; it never writes the floating-root pose.  Body joints remain
        ordinary articulation position targets sampled from authored animation.
        """
        for state in self.humanoids.values():
            if not (
                state.config.get("execution_mode") == "position_target"
                and state.config.get("navigation_controller")
                == "joint_position_reference"
                and state.navigation_root_drive_enabled
                and state.navigation_reference_root_position is not None
                and state.navigation_reference_root_orientation is not None
            ):
                continue
            robot = state.robot
            actual_position, actual_orientation = robot.get_world_pose()
            actual_position = np.asarray(actual_position, dtype=np.float64)
            actual_orientation = normalize_wxyz(actual_orientation)
            actual_linear = np.asarray(
                robot.get_linear_velocity(), dtype=np.float64,
            )
            actual_angular = np.asarray(
                robot.get_angular_velocity(), dtype=np.float64,
            )
            reference_linear = (
                np.zeros(3, dtype=np.float64)
                if state.navigation_reference_world_velocity is None else
                np.asarray(
                    state.navigation_reference_world_velocity, dtype=np.float64,
                )
            )
            reference_angular = (
                np.zeros(3, dtype=np.float64)
                if state.navigation_reference_angular_velocity is None else
                np.asarray(
                    state.navigation_reference_angular_velocity, dtype=np.float64,
                )
            )
            position_error = (
                np.asarray(
                    state.navigation_reference_root_position, dtype=np.float64,
                ) - actual_position
            )
            orientation_delta = multiply_wxyz(
                np.asarray(
                    state.navigation_reference_root_orientation, dtype=np.float64,
                ),
                inverse_wxyz(actual_orientation),
            )
            if orientation_delta[0] < 0.0:
                orientation_delta = -orientation_delta
            vector = orientation_delta[1:]
            vector_norm = float(np.linalg.norm(vector))
            rotation_error = (
                np.zeros(3, dtype=np.float64)
                if vector_norm < 1.0e-9 else
                vector / vector_norm * (2.0 * atan2(
                    vector_norm, max(float(orientation_delta[0]), 1.0e-9),
                ))
            )
            mass = max(state.navigation_root_drive_mass_kg, 1.0)
            force = (
                float(state.config.get(
                    "navigation_root_position_stiffness_n_m",
                    state.config.get("direct_root_position_stiffness_n_m", 2000.0),
                )) * position_error
                + float(state.config.get(
                    "navigation_root_position_damping_n_s_m",
                    state.config.get("direct_root_position_damping_n_s_m", 500.0),
                )) * (reference_linear - actual_linear)
                + np.asarray((0.0, 0.0, mass * 9.81), dtype=np.float64)
            )
            torque = (
                float(state.config.get(
                    "navigation_root_rotation_stiffness_nm_rad",
                    state.config.get("direct_root_rotation_stiffness_nm_rad", 500.0),
                )) * rotation_error
                + float(state.config.get(
                    "navigation_root_rotation_damping_nm_s_rad",
                    state.config.get("direct_root_rotation_damping_nm_s_rad", 50.0),
                )) * (reference_angular - actual_angular)
            )

            def limited(value: np.ndarray, maximum: float) -> np.ndarray:
                magnitude = float(np.linalg.norm(value))
                return (
                    value if magnitude <= maximum else
                    value * (maximum / magnitude)
                )

            force = limited(force, float(state.config.get(
                "navigation_root_max_force_n",
                state.config.get("direct_root_max_force_n", 1800.0),
            )))
            torque = limited(torque, float(state.config.get(
                "navigation_root_max_torque_nm",
                state.config.get("direct_root_max_torque_nm", 600.0),
            )))
            import carb
            import omni.physx

            interface = omni.physx.get_physx_simulation_interface()
            interface.apply_force_at_pos(
                state.navigation_root_drive_stage_id,
                state.navigation_root_drive_body_id,
                carb.Float3(*map(float, force)),
                carb.Float3(*map(float, actual_position)),
            )
            torque_norm = float(np.linalg.norm(torque))
            if torque_norm > 1.0e-9:
                basis = (
                    np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
                    if abs(float(torque[0])) < 0.8 * torque_norm else
                    np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
                )
                lever_direction = np.cross(torque, basis)
                lever_direction /= max(
                    float(np.linalg.norm(lever_direction)), 1.0e-9,
                )
                lever = 0.20 * lever_direction
                couple_force = np.cross(torque, lever) / (
                    2.0 * float(np.dot(lever, lever))
                )
                for signed_lever, signed_force in (
                    (lever, couple_force), (-lever, -couple_force),
                ):
                    interface.apply_force_at_pos(
                        state.navigation_root_drive_stage_id,
                        state.navigation_root_drive_body_id,
                        carb.Float3(*map(float, signed_force)),
                        carb.Float3(*map(float, actual_position + signed_lever)),
                    )
            state.navigation_root_drive_force_n = force.copy()
            state.navigation_root_drive_torque_nm = torque.copy()
            state.navigation_root_drive_samples += 1

    def _compute_replay_object_drive(
        self, replay: ReplayState, state: ReplayObjectState,
    ) -> tuple[np.ndarray, np.ndarray]:
        prim = state.rigid_prim
        positions, orientations = prim.get_world_poses()
        linear, angular = prim.get_velocities()
        arrays = []
        for value in (positions, orientations, linear, angular):
            if hasattr(value, "numpy"):
                value = value.numpy()
            arrays.append(np.asarray(value, dtype=np.float64))
        actual_position = arrays[0].reshape(-1, 3)[0]
        actual_orientation = normalize_wxyz(arrays[1].reshape(-1, 4)[0])
        actual_linear = arrays[2].reshape(-1, 3)[0]
        actual_angular = arrays[3].reshape(-1, 3)[0]
        position_error = state.reference_position - actual_position
        orientation_delta = multiply_wxyz(
            state.reference_orientation, inverse_wxyz(actual_orientation),
        )
        if orientation_delta[0] < 0.0:
            orientation_delta = -orientation_delta
        orientation_vector = orientation_delta[1:]
        orientation_norm = float(np.linalg.norm(orientation_vector))
        rotation_error = (
            np.zeros(3, dtype=np.float64)
            if orientation_norm < 1.0e-9 else
            orientation_vector / orientation_norm
            * (2.0 * atan2(
                orientation_norm, max(orientation_delta[0], 1.0e-9),
            ))
        )
        config = replay.object_physics
        mass = float(config["mass_kg"])
        reference_linear = (
            np.zeros(3, dtype=np.float64)
            if state.reference_linear_velocity is None
            else state.reference_linear_velocity
        )
        reference_angular = (
            np.zeros(3, dtype=np.float64)
            if state.reference_angular_velocity is None
            else state.reference_angular_velocity
        )
        force = (
            float(config["position_stiffness_n_m"]) * position_error
            + float(config["position_damping_n_s_m"])
            * (reference_linear - actual_linear)
            + np.asarray((0.0, 0.0, mass * 9.81), dtype=np.float64)
        )
        torque = (
            float(config["rotation_stiffness_nm_rad"]) * rotation_error
            + float(config["rotation_damping_nm_s_rad"])
            * (reference_angular - actual_angular)
        )

        def limited(value: np.ndarray, maximum: float) -> np.ndarray:
            norm = float(np.linalg.norm(value))
            return value if norm <= maximum else value * (maximum / norm)

        return (
            limited(force, float(config["max_force_n"])),
            limited(torque, float(config["max_torque_nm"])),
        )

    def _select_robot_variants(self, prim, usd_path, requested) -> None:
        from moveanyx.backend.isaac.config import DEFAULT_G1_USD_VARIANTS

        if requested is None:
            selections = DEFAULT_G1_USD_VARIANTS if usd_path == self.default_g1_usd else {}
        else:
            selections = {name: (value,) for name, value in requested.items()}
        sets = prim.GetVariantSets()
        for name, candidates in selections.items():
            variant = sets.GetVariantSet(name)
            available = variant.GetVariantNames() if sets.HasVariantSet(name) else []
            chosen = next((value for value in candidates if value in available), None)
            if chosen is None:
                if requested is not None:
                    raise ValueError(f"USD {usd_path.name} has no variant {name}={requested[name]!r}; choices: {available}")
                continue
            if not variant.SetVariantSelection(chosen):
                raise ValueError(f"Failed to select USD variant {name}={chosen!r} on {prim.GetPath()}")

    @staticmethod
    def _find_articulation_root(prim_path: str) -> str:
        import omni.usd
        from pxr import Usd, UsdPhysics

        root = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
        matches = [
            prim for prim in Usd.PrimRange(root)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        if len(matches) != 1:
            paths = [str(prim.GetPath()) for prim in matches]
            raise RuntimeError(
                f"expected one articulation root below {prim_path}, found {paths}"
            )
        return str(matches[0].GetPath())

    def _create_robot(
        self,
        *,
        identifier: str,
        name: str,
        prim_path: str,
        config: dict[str, Any],
        position: np.ndarray,
        orientation: np.ndarray,
        spawn_support_z: float | None = None,
    ) -> RobotState:
        from isaacsim.core.api.robots import Robot
        from isaacsim.core.utils.stage import add_reference_to_stage
        import omni.usd

        usd_path = Path(config.get("usd_path") or self.default_g1_usd).resolve()
        if not usd_path.is_file():
            raise FileNotFoundError(usd_path)
        add_reference_to_stage(str(usd_path), prim_path)
        self._wait_for_stage()
        stage = omni.usd.get_context().get_stage()
        try:
            self._select_robot_variants(stage.GetPrimAtPath(prim_path), usd_path, config.get("usd_variants"))
            self._wait_for_stage()
            articulation_prim_path = self._find_articulation_root(prim_path)
        except Exception:
            stage.RemovePrim(prim_path)
            raise
        # Removing an articulation invalidates the running PhysX tensor view.
        # The Isaac Robot constructor binds to that view immediately if it is
        # present. End the old view before constructing the next articulation;
        # the existing world reset below initializes the new topology.
        if self.running:
            self.world.stop()
        try:
            robot = self.world.scene.add(
                Robot(prim_path=articulation_prim_path, name=identifier)
            )
        except Exception:
            if self.running:
                self.world.reset()
                self._initialize_robot_mappings()
                self._initialize_sensors()
            raise
        state = RobotState(
            identifier=identifier,
            name=name,
            prim_path=prim_path,
            articulation_prim_path=articulation_prim_path,
            robot=robot,
            config=config,
            scheduler=AnimationScheduler(
                config.get("animation_assets", {}),
                robot_name=str(config.get("robot") or name),
            ),
            robot_joint_indices=np.empty(0, dtype=np.int64),
            spawn_position=position.copy(),
            spawn_orientation=normalize_wxyz(orientation),
            animation_anchor_position=position.copy(),
            animation_anchor_orientation=normalize_wxyz(orientation),
            spawn_support_z=spawn_support_z,
        )
        self.humanoids[identifier] = state
        if self.running:
            self.world.reset()
            self._initialize_robot_mappings()
            # World.reset() also resets already initialized Camera prims.  A
            # dynamically spawned humanoid/replay must not silently move
            # existing static sensors back to their construction transforms.
            self._initialize_sensors()
            self._set_robot_root(state, state.spawn_position, orientation)
        return state

    def _initialize_robot_mappings(self) -> None:
        import omni.usd
        from pxr import Usd, UsdGeom

        for state in self.humanoids.values():
            names = tuple(str(name) for name in state.robot.dof_names)
            source_names = (tuple(state.config.get("replay_joint_names", ()))
                            or state.scheduler.reference_dof_names)
            if source_names:
                state.robot_joint_indices = articulation_joint_indices(
                    source_names,
                    names,
                    state.config.get("joint_aliases", {}),
                )
            else:
                state.robot_joint_indices = np.arange(len(names), dtype=np.int64)
            self._set_robot_root(state, state.spawn_position, state.spawn_orientation)
            if state.config.get("execution_mode") == "position_target":
                self._initialize_position_target_control(state, names)
            stage = omni.usd.get_context().get_stage()
            root = stage.GetPrimAtPath(state.prim_path)
            if state.spawn_support_z is not None:
                from moveanyx.backend.isaac.spawn_support import lowest_support_z

                self._publish_articulation_transforms()
                physical = state.config.get("execution_mode") == "position_target"
                dz = state.spawn_support_z - lowest_support_z(root, physical=physical)
                state.spawn_position[2] += dz
                state.animation_anchor_position = state.spawn_position.copy()
                if state.navigation_reference_root_position is not None:
                    state.navigation_reference_root_position[2] = state.spawn_position[2]
                self._set_robot_root(state, state.spawn_position, state.spawn_orientation)
                self._publish_articulation_transforms()
            meshes = [
                prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                if prim.IsA(UsdGeom.Mesh)
            ]
            bounds = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
            ).ComputeWorldBound(root).ComputeAlignedRange()
            print(
                "[moveanyx.isaac] robot_geometry "
                f"{state.identifier} meshes={len(meshes)} "
                f"min={list(bounds.GetMin())} max={list(bounds.GetMax())}",
                flush=True,
            )
            articulation = stage.GetPrimAtPath(state.articulation_prim_path)
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            print(
                "[moveanyx.isaac] robot_pose "
                f"{state.identifier} root={list(cache.GetLocalToWorldTransform(root).ExtractTranslation())} "
                f"articulation_path={state.articulation_prim_path} "
                f"articulation={list(cache.GetLocalToWorldTransform(articulation).ExtractTranslation())}",
                flush=True,
            )

    def _initialize_position_target_control(
        self, state: RobotState, robot_order_names: tuple[str, ...],
    ) -> None:
        """Configure direct joint-space PD drives without a learned solver.

        HoiNav direct dynamics seeds these drives from the first qpos frame.
        The floating base is placed once and is then left entirely to PhysX.
        """
        if state.config.get("navigation_controller") == "velocity_policy":
            self._initialize_velocity_policy_control(state, robot_order_names)
            return
        if state.config.get("navigation_controller") == "twist2_reference":
            self._initialize_twist2_reference_control(state, robot_order_names)
            return
        dofs = len(robot_order_names)
        initial = np.asarray(state.robot.get_joint_positions(), dtype=np.float32).copy()
        if initial.shape != (dofs,) or not np.isfinite(initial).all():
            raise ValueError("Invalid initial articulation joint positions")
        reference = state.config.get("position_target_initial_joint_positions")
        if reference is not None:
            reference = np.asarray(reference, dtype=np.float32)
            count = len(state.robot_joint_indices)
            if reference.shape != (count,) or not np.isfinite(reference).all():
                raise ValueError(f"Expected {count} finite reference joint positions")
            initial[state.robot_joint_indices] = reference

        controller = state.robot.get_articulation_controller()
        controller.switch_control_mode("position")
        # Use the drives authored on this USD, in the articulation's own order.
        kps, kds = controller.get_gains()
        controller.set_gains(
            kps=np.asarray(kps) * float(state.config.get("position_target_kp_scale", 1.0)),
            kds=np.asarray(kds) * float(state.config.get("position_target_kd_scale", 1.0)),
        )
        zero_velocity = np.zeros_like(initial)
        state.robot.set_joint_positions(initial)
        state.robot.set_joint_velocities(zero_velocity)
        from isaacsim.core.utils.types import ArticulationAction
        controller.apply_action(ArticulationAction(
            joint_positions=initial, joint_velocities=zero_velocity,
        ))
        state.desired_qpos = initial.copy()
        state.joint_target_commands += 1
        applied_kps, applied_kds = controller.get_gains()
        print(
            "[moveanyx.isaac] position_target_control "
            f"{state.identifier} kp_min={float(np.min(applied_kps)):.3f} "
            f"kp_max={float(np.max(applied_kps)):.3f} "
            f"kd_min={float(np.min(applied_kds)):.3f} "
            f"kd_max={float(np.max(applied_kds)):.3f}",
            flush=True,
        )

    def _initialize_twist2_reference_control(
        self, state: RobotState, robot_order_names: tuple[str, ...],
    ) -> None:
        """Configure the official 29-DoF TWIST2 motion tracker."""
        if len(robot_order_names) != 29 or set(robot_order_names) != set(G1_JOINT_NAMES_29):
            raise ValueError("TWIST2 requires the complete G1 29-DoF articulation")
        reference_order = tuple(robot_order_names[i] for i in state.robot_joint_indices)
        if reference_order != G1_JOINT_NAMES_29:
            raise ValueError("TWIST2 requires reference joints in the trained 29-DoF order")
        gait_names = state.scheduler.reference_dof_names
        if gait_names:
            aliases = state.config.get("joint_aliases", {})
            if tuple(aliases.get(name, name) for name in gait_names) != reference_order:
                raise ValueError("TWIST2 gait clips require the trained 29-DoF order")
        controller = state.robot.get_articulation_controller()
        controller.switch_control_mode("position")
        gains = [_g1_position_gains(name) for name in robot_order_names]
        kps = np.asarray([item[0] for item in gains], dtype=np.float32)
        kds = np.asarray([item[1] for item in gains], dtype=np.float32)
        kps *= float(state.config.get("position_target_kp_scale", 1.0))
        kds *= float(state.config.get("position_target_kd_scale", 1.0))
        controller.set_gains(kps=kps, kds=kds)

        initial = np.zeros(29, dtype=np.float32)
        initial[state.robot_joint_indices] = TWIST2_DEFAULT_JOINT_POSITION_29
        state.robot.set_joint_positions(initial)
        if hasattr(state.robot, "set_joint_velocities"):
            state.robot.set_joint_velocities(np.zeros(29, dtype=np.float32))
        from isaacsim.core.utils.types import ArticulationAction
        controller.apply_action(ArticulationAction(joint_positions=initial))
        state.desired_qpos = initial.copy()
        state.twist2_history = np.zeros((10, 127), dtype=np.float32)
        state.twist2_last_action = np.zeros(29, dtype=np.float32)
        state.twist2_policy = Twist2OnnxSidecar(
            self.config["onnx_python"], state.config["twist2_policy_path"],
        )
        if (
            state.config.get("locomotion_policy_path")
            and state.config.get("locomotion_policy_config_path")
        ):
            self._initialize_velocity_policy_control(
                state, robot_order_names, initialize_control=False,
            )
        state.joint_target_commands += 1
        print(
            "[moveanyx.isaac] twist2_reference_control "
            f"{state.identifier} policy={state.config['twist2_policy_path']} "
            f"action_scale={float(state.config.get('twist2_action_scale', 0.5)):.3f}",
            flush=True,
        )

    def _initialize_velocity_policy_control(
        self, state: RobotState, robot_order_names: tuple[str, ...], *,
        initialize_control: bool = True,
    ) -> None:
        """Load a velocity-conditioned policy and map its controlled G1 DoFs.

        The released policy uses older names for the waist and elbows and does
        not command the two extra waist axes or six wrist axes in our complete
        29-DoF G1.  Aliased joints receive policy targets; unrepresented joints
        stay at a stable full-body nominal pose under their ordinary PD gains.
        Policy-only hand joints remain at the policy nominal in observations
        and their output actions are ignored.
        """
        trained_legs = set(G1_JOINT_NAMES_29[:12])
        missing = trained_legs.difference(robot_order_names)
        if missing:
            raise ValueError(f"G1 locomotion policy requires the trained leg joints on the articulation: {sorted(missing)}")
        import torch
        import yaml

        policy_path = Path(state.config["locomotion_policy_path"]).resolve()
        policy_config_path = Path(
            state.config["locomotion_policy_config_path"]
        ).resolve()
        if not policy_path.is_file() or not policy_config_path.is_file():
            raise FileNotFoundError(
                f"G1 locomotion policy files are missing: {policy_path}, "
                f"{policy_config_path}"
            )
        policy_config = yaml.safe_load(policy_config_path.read_text(encoding="utf-8"))
        source_names = tuple(str(name) for name in policy_config["mjw_joint_names"])
        nominal_source = np.asarray(policy_config["mjw_joint_pos"], dtype=np.float32)
        stiffness_source = np.asarray(
            policy_config["mjw_joint_stiffness"], dtype=np.float32,
        )
        damping_source = np.asarray(
            policy_config["mjw_joint_damping"], dtype=np.float32,
        )
        if not (
            len(source_names) == len(nominal_source)
            == len(stiffness_source) == len(damping_source)
        ):
            raise ValueError("G1 locomotion policy YAML arrays have inconsistent lengths")
        joint_order = str(state.config.get("locomotion_policy_joint_order", "mjw"))
        if joint_order == "physx":
            policy_names = tuple(
                str(name) for name in policy_config["physx_joint_names"]
            )
            source_indices = np.asarray(
                [source_names.index(name) for name in policy_names], dtype=np.int64,
            )
            nominal = nominal_source[source_indices]
            stiffness = stiffness_source[source_indices]
            damping = damping_source[source_indices]
        elif joint_order == "mjw":
            policy_names = source_names
            nominal = nominal_source
            stiffness = stiffness_source
            damping = damping_source
        else:
            raise ValueError(f"unknown G1 policy joint order: {joint_order}")
        robot_to_policy_name = {
            "waist_yaw_joint": "torso_joint",
            "left_elbow_joint": "left_elbow_pitch_joint",
            "right_elbow_joint": "right_elbow_pitch_joint",
        }
        resolved_robot_policy_names = tuple(
            robot_to_policy_name.get(name, name) for name in robot_order_names
        )
        required_leg_joints = {name for name in resolved_robot_policy_names
                               if any(token in name for token in ("hip_", "knee_", "ankle_"))}
        missing_required = sorted(required_leg_joints.difference(policy_names))
        if missing_required:
            raise ValueError(
                f"G1 locomotion policy and articulation must share the trained leg joints: {missing_required}"
            )
        controlled_robot_names = {
            policy_name: robot_order_names[index]
            for index, policy_name in enumerate(resolved_robot_policy_names)
            if policy_name in policy_names
        }
        policy_to_robot = np.asarray(
            [
                robot_order_names.index(controlled_robot_names[name])
                if name in controlled_robot_names else -1
                for name in policy_names
            ],
            dtype=np.int64,
        )
        robot_to_policy = np.asarray(
            [
                policy_names.index(name) if name in policy_names else -1
                for name in resolved_robot_policy_names
            ],
            dtype=np.int64,
        )
        controlled = robot_to_policy >= 0
        full_body_nominal = np.zeros(len(robot_order_names), dtype=np.float32)
        canonical_lookup = {
            name: index for index, name in enumerate(G1_JOINT_NAMES_29)
        }
        for robot_index, robot_name in enumerate(robot_order_names):
            if controlled[robot_index]:
                full_body_nominal[robot_index] = nominal[robot_to_policy[robot_index]]
            elif robot_name in canonical_lookup:
                full_body_nominal[robot_index] = TWIST2_DEFAULT_JOINT_POSITION_29[
                    canonical_lookup[robot_name]
                ]
        kps = np.asarray(
            [
                stiffness[robot_to_policy[index]]
                if controlled[index] else _g1_position_gains(name)[0]
                for index, name in enumerate(robot_order_names)
            ],
            dtype=np.float32,
        )
        kds = np.asarray(
            [
                damping[robot_to_policy[index]]
                if controlled[index] else _g1_position_gains(name)[1]
                for index, name in enumerate(robot_order_names)
            ],
            dtype=np.float32,
        )
        kps *= float(state.config.get("position_target_kp_scale", 1.0))
        kds *= float(state.config.get("position_target_kd_scale", 1.0))

        if initialize_control:
            controller = state.robot.get_articulation_controller()
            controller.switch_control_mode("position")
            controller.set_gains(kps=kps, kds=kds)
            initial = full_body_nominal.copy()
            state.robot.set_joint_positions(initial)
            if hasattr(state.robot, "set_joint_velocities"):
                state.robot.set_joint_velocities(
                    np.zeros(len(robot_order_names), dtype=np.float32)
                )
            from isaacsim.core.utils.types import ArticulationAction
            controller.apply_action(ArticulationAction(joint_positions=initial))

        with torch.no_grad():
            policy = torch.jit.load(str(policy_path), map_location="cpu")
            policy.eval()
            observation_size = 12 + 3 * len(policy_names)
            probe = policy(torch.zeros((1, observation_size), dtype=torch.float32))
        if tuple(probe.shape) != (1, len(policy_names)):
            raise ValueError(
                "G1 locomotion policy shape mismatch: "
                f"input={observation_size}, output={tuple(probe.shape)}, "
                f"joints={len(policy_names)}"
            )
        state.locomotion_policy = policy
        state.policy_joint_names = policy_names
        state.policy_to_robot_indices = policy_to_robot
        state.robot_to_policy_indices = robot_to_policy
        state.policy_nominal = nominal
        state.policy_robot_nominal = full_body_nominal
        state.policy_previous_action = np.zeros(len(policy_names), dtype=np.float32)
        state.policy_action_scale = float(policy_config["action_scale"])
        if initialize_control:
            state.desired_qpos = full_body_nominal.copy()
            state.joint_target_commands += 1
        print(
            "[moveanyx.isaac] velocity_policy_control "
            f"{state.identifier} policy_dofs={len(policy_names)} "
            f"robot_dofs={len(robot_order_names)} "
            f"controlled_robot_dofs={int(np.count_nonzero(controlled))} "
            f"joint_order={joint_order} input={observation_size} "
            f"action_scale={state.policy_action_scale:.3f} "
            f"initialize_control={initialize_control}",
            flush=True,
        )

    def spawn_humanoid(self, payload: dict[str, Any]) -> dict[str, Any]:
        config = dict(payload["config"])
        name = str(config.get("name") or config.get("robot") or "humanoid")
        identifier = uuid.uuid4().hex
        prim_path = f"/World/Humanoids/{_sanitize_prim_name(name)}_{identifier[:8]}"
        location = payload.get("location_m")
        ground = payload.get("ground_location_m")
        support_z = None
        if location is not None:
            position = np.asarray(location, dtype=np.float64)
        else:
            position = np.asarray(ground or (0.0, 0.0, 0.0), dtype=np.float64)
            position[2] += float(config.get("ground_contact_clearance_cm", 0.0)) / 100.0
            assets = config.get("animation_assets", {})
            if assets:
                clip = ArticulationClip.load(next(iter(assets.values())))
                position[2] += float(clip.qpos[0, 2])
            else:
                support_z = float(position[2])
        orientation = normalize_wxyz(payload.get("orientation_wxyz", (1, 0, 0, 0)))
        state = self._create_robot(
            identifier=identifier,
            name=name,
            prim_path=prim_path,
            config=config,
            position=position,
            orientation=orientation,
            spawn_support_z=support_z,
        )
        if (
            config.get("execution_mode") == "position_target"
            and config.get("navigation_controller") == "joint_position_reference"
        ):
            self._initialize_navigation_root_drive(state)
            state.navigation_reference_root_position = state.spawn_position.copy()
            state.navigation_reference_root_orientation = orientation.copy()
            state.navigation_reference_world_velocity = np.zeros(
                3, dtype=np.float64,
            )
            state.navigation_reference_angular_velocity = np.zeros(
                3, dtype=np.float64,
            )
        return {"identifier": state.identifier, "prim_path": state.prim_path}

    def find_humanoid(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload["name"])
        for state in self.humanoids.values():
            if state.name == name:
                return {"found": True, "identifier": state.identifier, "prim_path": state.prim_path}
        return {"found": False}

    def destroy_humanoid(self, payload: dict[str, Any]) -> dict[str, Any]:
        import omni.usd

        state = self._robot(payload)
        if state.twist2_policy is not None:
            state.twist2_policy.close()
        self.humanoids.pop(state.identifier, None)
        self.world.scene.remove_object(state.identifier)
        omni.usd.get_context().get_stage().RemovePrim(state.prim_path)
        return {"destroyed": True}

    def _robot(self, payload: dict[str, Any]) -> RobotState:
        identifier = str(payload["identifier"])
        try:
            return self.humanoids[identifier]
        except KeyError as error:
            raise KeyError(f"unknown Isaac humanoid: {identifier}") from error

    def _set_robot_root(self, state: RobotState, position: np.ndarray, orientation: np.ndarray) -> None:
        state.desired_position = np.asarray(position, dtype=np.float64).copy()
        state.desired_orientation = np.asarray(
            normalize_wxyz(orientation), dtype=np.float64,
        )
        self._write_robot_root(state)

    @staticmethod
    def _write_robot_root(state: RobotState) -> None:
        state.root_write_count += 1
        state.robot.set_world_pose(
            position=np.asarray(state.desired_position, dtype=np.float32),
            orientation=np.asarray(state.desired_orientation, dtype=np.float32),
        )
        zero = np.zeros(3, dtype=np.float32)
        if hasattr(state.robot, "set_linear_velocity"):
            state.robot.set_linear_velocity(zero)
        if hasattr(state.robot, "set_angular_velocity"):
            state.robot.set_angular_velocity(zero)

    def _set_robot_qpos(
        self,
        state: RobotState,
        qpos: np.ndarray,
        *,
        position: np.ndarray | None = None,
        orientation: np.ndarray | None = None,
        joint_velocities: np.ndarray | None = None,
    ) -> None:
        source_values = np.asarray(qpos[7:], dtype=np.float32)
        if source_values.shape != (len(state.robot_joint_indices),):
            raise ValueError(
                f"clip has {len(source_values)} joints but articulation mapping has "
                f"{len(state.robot_joint_indices)}"
            )
        # A clip can animate a subset (for example, a body with articulated fingers).
        if state.desired_qpos is None:
            values = np.asarray(state.robot.get_joint_positions(), dtype=np.float32).copy()
        else:
            values = state.desired_qpos.copy()
        values[state.robot_joint_indices] = source_values
        state.desired_qpos = values.copy()
        if state.config.get("execution_mode", "kinematic_replay") == "position_target":
            from isaacsim.core.utils.types import ArticulationAction

            state.robot.get_articulation_controller().apply_action(
                ArticulationAction(
                    joint_positions=values,
                    joint_velocities=(
                        np.asarray(joint_velocities, dtype=np.float32)
                        if joint_velocities is not None else None
                    ),
                )
            )
            state.joint_target_commands += 1
        else:
            state.robot.set_joint_positions(values)
            if position is not None and orientation is not None:
                self._set_robot_root(state, position, orientation)

    @staticmethod
    def _control_pose(state: RobotState) -> tuple[np.ndarray, np.ndarray]:
        """Return the commanded pose for kinematic control without PhysX drift."""
        if (
            state.config.get("execution_mode", "kinematic_replay") == "kinematic_replay"
            and state.desired_position is not None
            and state.desired_orientation is not None
        ):
            return state.desired_position.copy(), state.desired_orientation.copy()
        position, orientation = state.robot.get_world_pose()
        return np.asarray(position, dtype=np.float64), normalize_wxyz(orientation)

    def _sync_kinematic_transforms(self) -> None:
        """Publish directly written replay poses before rendering, without stepping.

        Scalar joint/root readback alone does not prove that rendered links are
        current. CPU/USD output can retain the preceding physics step until the
        PhysX transform cache is explicitly refreshed after teleporting joints.
        """
        if not any(
            state.config.get("execution_mode", "kinematic_replay") == "kinematic_replay"
            for state in self.humanoids.values()
        ):
            return
        self._publish_articulation_transforms()

    def _publish_articulation_transforms(self) -> None:
        self.world.physics_sim_view.update_articulations_kinematic()
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(True, True)

    def _reapply_kinematic_states(self) -> None:
        for state in self.humanoids.values():
            if state.config.get("execution_mode", "kinematic_replay") != "kinematic_replay":
                continue
            if state.desired_qpos is not None:
                state.robot.set_joint_positions(state.desired_qpos)
                if hasattr(state.robot, "set_joint_velocities"):
                    state.robot.set_joint_velocities(
                        np.zeros_like(state.desired_qpos, dtype=np.float32)
                    )
            if state.desired_position is not None and state.desired_orientation is not None:
                self._write_robot_root(state)

    @staticmethod
    def _sensor_pose(value: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        pose = value or {}
        position = np.asarray((
            float(pose.get("x", 0.0)), float(pose.get("y", 0.0)),
            float(pose.get("z", 0.0)),
        ), dtype=np.float64) / 100.0
        orientation = unreal_camera_rotator_to_wxyz({
            "Pitch": float(pose.get("pitch", 0.0)),
            "Yaw": float(pose.get("yaw", 0.0)),
            "Roll": float(pose.get("roll", 0.0)),
        })
        return position, np.asarray(orientation, dtype=np.float64)

    def spawn_sensor(self, payload: dict[str, Any]) -> dict[str, Any]:
        from moveanyx.backend.isaac.capture.sensor_channels import CAMERA_CHANNELS, SENSOR_CHANNELS, SPATIAL_CHANNELS

        config = dict(payload["config"])
        channels = tuple(str(item) for item in config.get("channels", ()))
        if not channels or set(channels) - SENSOR_CHANNELS.keys():
            raise NotImplementedError(f"Unknown Isaac sensor channels: {channels}")
        identifier = uuid.uuid4().hex
        name = _sanitize_prim_name(str(config.get("name") or "sensor"))
        prim_path = f"/World/Sensors/{name}_{identifier[:8]}"
        position, orientation = self._sensor_pose(config.get("pose") or {})
        state = SensorState(identifier, prim_path, None, config)
        for channel in channels:
            if channel in SPATIAL_CHANNELS:
                from moveanyx.backend.isaac.capture.spatial_sensors import SpatialSensor
                state.spatial[channel] = SpatialSensor({**config, "channels": [channel]})
        if "vertex" in channels:
            from moveanyx.backend.isaac.capture.point_tracking import PointTracker
            state.point_tracker = PointTracker()
        camera_channels = tuple(channel for channel in channels if channel in CAMERA_CHANNELS)
        if camera_channels:
            from moveanyx.backend.isaac.capture.camera_channels import CameraChannels
            state.camera = self._create_sensor_camera(state, position, orientation)
            state.camera_channels = CameraChannels(state.camera, camera_channels, self._sensor_instance_ids)
        else:
            from isaacsim.core.prims import SingleXFormPrim
            from pxr import UsdGeom
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            UsdGeom.Xform.Define(stage, prim_path)
            state.xform = SingleXFormPrim(prim_path, position=position, orientation=orientation)
        self.sensors[identifier] = state
        if self.running:
            try:
                self._initialize_sensor(state)
            except BaseException as error:
                from moveanyx._cleanup import cleanup_all
                cleanup_all(lambda: self.destroy_sensor({"identifier": identifier}), primary=error)
                raise
        return {"identifier": identifier, "prim_path": prim_path}

    def _create_sensor_camera(self, state: SensorState, position: Any, orientation: Any) -> Any:
        from isaacsim.sensors.camera import Camera
        from moveanyx.backend.isaac.capture.camera_lens import configure_lens

        config = state.config
        camera = Camera(
            prim_path=state.prim_path,
            name="sensor_" + state.identifier,
            resolution=(int(config["width"]), int(config["height"])),
            position=position,
            orientation=orientation,
        )
        # USD's camera fallback is a 1-stage-unit near plane. Our stage is
        # metre-based: that clips nearby hands/objects and can remove the floor
        # during a head-mounted camera's crouch. Use a 1 cm near plane instead.
        previous_clip = camera.get_clipping_range()
        camera.set_clipping_range(near_distance=0.01)
        print(f"[moveanyx.isaac] camera_clipping_range_m {state.prim_path} "
              f"previous={previous_clip} effective={camera.get_clipping_range()}", flush=True)
        aperture = 20.955
        camera.set_horizontal_aperture(aperture)
        camera.set_focal_length(aperture / (2.0 * tan(radians(float(config["fov"])) / 2.0)))
        configure_lens(camera, config.get("lens"), int(config["width"]), int(config["height"]))
        self.world.scene.add(camera)
        return camera

    def _initialize_sensors(self) -> None:
        for state in self.sensors.values():
            self._initialize_sensor(state)

    def _initialize_sensor(self, state: SensorState) -> None:
        state.reset_history()
        camera = state.camera
        if camera is not None and not getattr(camera, "_is_initialized", False):
            camera.initialize(attach_rgb_annotator="rgb" in state.config["channels"])
        if state.parent_humanoid is None:
            position, orientation = self._sensor_pose(state.config.get("pose") or {})
            state.set_world_pose(position, orientation)
        if camera is None:
            return
        self._last_sensor_render_physics_frame = -1
        self._restore_camera_annotators(state)
        camera.resume()
        state.camera_channels.attach()
        actual_position, actual_orientation = state.get_world_pose()
        print(
            "[moveanyx.isaac] camera_pose "
            f"{state.identifier} position={np.asarray(actual_position).tolist()} "
            f"orientation={np.asarray(actual_orientation).tolist()}",
            flush=True,
        )

    def _sensor(self, payload: dict[str, Any]) -> SensorState:
        identifier = str(payload["identifier"])
        try:
            return self.sensors[identifier]
        except KeyError as error:
            raise KeyError(f"unknown Isaac sensor: {identifier}") from error

    def set_sensor_pose(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._sensor(payload)
        position, orientation = self._sensor_pose(payload.get("pose") or {})
        if bool(payload.get("relative", False)) and state.parent_humanoid:
            parent = self.humanoids[state.parent_humanoid]
            parent_position, parent_orientation = self._control_pose(parent)
            state.relative_pose = dict(payload.get("pose") or {})
            position = np.asarray(parent_position) + rotate_vector_wxyz(parent_orientation, position)
            orientation = multiply_wxyz(parent_orientation, orientation)
        state.set_world_pose(position, orientation)
        if state.camera is not None:
            self._last_sensor_render_physics_frame = -1
        return {"position_m": position.tolist(), "orientation_wxyz": orientation.tolist()}

    def attach_sensor(self, payload: dict[str, Any]) -> dict[str, Any]:
        if (payload.get("component_name") or payload.get("socket_name") or payload.get("view")
                or payload.get("tracking", "socket") != "socket"
                or payload.get("apply_smpl_axis_correction") or payload.get("use_head_eye_midpoint")):
            raise NotImplementedError("Isaac generic sensor mounts support only humanoid roots")
        state = self._sensor(payload)
        target = dict(payload.get("target") or {})
        if target.get("kind") != "humanoid":
            raise NotImplementedError("generic Isaac sensor attachment currently supports humanoid roots")
        identifier = str(target["identifier"])
        if identifier not in self.humanoids:
            raise KeyError(f"unknown sensor mount humanoid: {identifier}")
        self._clear_sensor_mount(state.identifier)
        state.parent_humanoid = identifier
        state.relative_pose = dict(payload.get("pose") or {})
        self._update_sensor_mounts()
        if state.camera is not None:
            self._last_sensor_render_physics_frame = -1
        return {"attached": True, "target": identifier}

    def _clear_sensor_mount(self, sensor_id: str) -> None:
        state = self.sensors[sensor_id]
        state.parent_humanoid = None
        state.reset_history()
        for replay in self.replays.values():
            replay.sensor_mounts.pop(sensor_id, None)
        self.mesh_runtime.mounts.pop(sensor_id, None)
        for replay in self.mesh_runtime.replays.values():
            replay.mounts[:] = [mount for mount in replay.mounts if mount[0] != sensor_id]

    def _update_sensor_mounts(self) -> None:
        for state in self.sensors.values():
            if not state.parent_humanoid:
                continue
            parent = self.humanoids[state.parent_humanoid]
            parent_position, parent_orientation = self._control_pose(parent)
            relative_position, relative_orientation = self._sensor_pose(state.relative_pose)
            state.set_world_pose(
                parent_position + rotate_vector_wxyz(parent_orientation, relative_position),
                multiply_wxyz(parent_orientation, relative_orientation),
            )

    def _sample_spatial_sensor_poses(self) -> None:
        timestamp = float(self.world.current_time)
        for state in self.sensors.values():
            if state.spatial:
                position, orientation = state.get_world_pose()
                for sensor in state.spatial.values():
                    sensor.sample_pose(position, orientation, timestamp)

    @staticmethod
    def _encoded_array(value: Any, *, transport: str = 'base64') -> dict[str, Any]:
        array = np.ascontiguousarray(np.asarray(value))
        result = {
            "dtype": array.dtype.str,
            "shape": list(array.shape),
        }
        if transport == 'binary':
            result['data_bytes'] = array.tobytes()
        elif transport == 'base64':
            result['data_base64'] = base64.b64encode(array.tobytes()).decode('ascii')
        else:
            raise ValueError('Unknown Isaac sensor array transport')
        return result

    def capture_sensor(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._sensor(payload)
        # Public World.step captures before advancing physics. Publish external
        # replay poses before sampling the render geometry or the physics scene.
        self._sync_kinematic_transforms()
        arrays: dict[str, Any] = {}
        position, orientation = state.get_world_pose()
        physics_frame = int(self.world.current_time_step_index)
        timestamp = float(self.world.current_time)
        playing_capture = self._get_playing_camera_capture() if state.camera is not None else None
        receipt = {
            "frame": physics_frame, "timestamp": timestamp,
            "position_m": np.asarray(position).tolist(),
            "orientation_wxyz": np.asarray(orientation).tolist(),
            "pose_frame": "isaac_world_x_forward_y_left_z_up",
        }
        paused_for_render = (state.camera is not None and playing_capture is None and bool(self.world.is_playing())
                             and self._last_sensor_render_physics_frame != physics_frame)
        if paused_for_render:
            self.world.pause()
        try:
            if state.camera is not None:
                camera_arrays, metadata = self._capture_camera(
                    state, physics_frame, position, orientation, playing_capture,
                )
                arrays.update(camera_arrays)
                receipt.update(metadata)
            if state.spatial:
                parent = self.humanoids.get(state.parent_humanoid)
                spatial_metadata = {}
                for channel, sensor in state.spatial.items():
                    arrays[channel], spatial_metadata[channel] = sensor.capture(
                        position, orientation, timestamp, self.control_dt,
                        ignore_path=parent.prim_path if parent else None,
                        physics_view=self.world.physics_sim_view,
                    )
                receipt["spatial_sensors"] = spatial_metadata
        finally:
            if paused_for_render:
                self.world.play()
        physics_frame_after = int(self.world.current_time_step_index)
        if physics_frame_after != physics_frame or float(self.world.current_time) != timestamp:
            raise RuntimeError(
                "Isaac capture advanced PhysX while sampling: "
                f"{physics_frame} -> {physics_frame_after}"
            )
        state.capture_receipts.append(
            {key: value for key, value in receipt.items() if key != "instance_id_to_prim_path"},
        )
        transport = self.config.get("sensor_array_transport", "base64")
        return {
            "arrays": {key: self._encoded_array(data, transport=transport) for key, data in arrays.items()},
            **receipt,
        }

    def _get_playing_camera_capture(self) -> Any:
        # Only enable calibrated native flow on the runtime whose RTX output
        # was checked against known camera and object displacements.
        if not self._isaac_version.startswith("6.0.1") or not self.world.is_playing():
            return None
        cameras = {
            identifier: state.camera_channels for identifier, state in self.sensors.items()
            if state.camera_channels is not None
        }
        if not any(camera.native_flow for camera in cameras.values()):
            return None
        if self._playing_capture_keys != tuple(cameras):
            import carb.settings
            import omni.usd
            from pxr import UsdGeom, UsdSkel
            from moveanyx.backend.isaac.capture.playing_camera_capture import PlayingCameraCapture

            self._close_playing_camera_capture()
            capture = PlayingCameraCapture()
            settings = carb.settings.get_settings()
            physics_setting = "/app/player/playSimulations"
            was_simulating = settings.get_as_bool(physics_setting)
            settings.set_bool(physics_setting, False)
            try:
                for identifier in cameras:
                    state = self.sensors[identifier]
                    state.camera.pause()
                    state.camera_writer_owned = True
                capture.start(cameras)
            finally:
                settings.set_bool(physics_setting, was_simulating)
            self._playing_camera_capture = capture
            self._playing_capture_keys = tuple(cameras)
            stage = omni.usd.get_context().get_stage()
            self._playing_camera_time_sampled_stage = any(
                attribute.ValueMightBeTimeVarying()
                for prim in stage.Traverse()
                if prim.IsA(UsdGeom.Xformable) or prim.IsA(UsdSkel.Animation)
                for attribute in prim.GetAuthoredAttributes()
            )
            self._last_sensor_render_physics_frame = -1
            for camera in cameras.values():
                camera.reset_history()
        return self._playing_camera_capture

    def _close_playing_camera_capture(self) -> None:
        capture = self._playing_camera_capture
        if capture is not None:
            capture.close(render_update=self.world.render)
            self._last_sensor_render_physics_frame = -1
        self._playing_camera_capture = None
        self._playing_capture_keys = ()
        self._playing_camera_frame = None
        self._playing_camera_history_aligned = False
        self._playing_camera_drain_updates = 0

    @staticmethod
    def _restore_camera_annotators(state: SensorState) -> None:
        if not state.camera_writer_owned:
            return
        # Camera's RGB/depth callbacks share Replicator nodes with the writer.
        # Reattach the legacy readers after the writer releases the products.
        camera = state.camera
        channels = state.camera_channels
        channels.detach()
        if "rgb" in channels.channels:
            camera.remove_rgb_from_frame()
            camera.add_rgb_to_frame()
        if "depth" in channels.channels:
            camera.remove_distance_to_image_plane_from_frame()
        channels.attach()
        camera.resume()
        state.camera_writer_owned = False

    def _read_playing_cameras(self, capture: Any, physics_frame: int) -> Any:
        if self._last_sensor_render_physics_frame != physics_frame or self._playing_camera_frame is None:
            import omni.replicator.core as rep
            import omni.timeline

            previous_frame = self._playing_camera_frame
            previous_sequence = previous_frame.sequence if previous_frame else capture.sequence
            timeline = omni.timeline.get_timeline_interface()
            # World.render disables PhysX without pausing the RTX timeline.
            # Wait for this submission's stamp because Kit can deliver the
            # camera writer payload several render updates after submission.
            before_time = timeline.get_current_time()
            self.world.render()
            timeline_time = timeline.get_current_time()
            schedule = rep.orchestrator.get_sim_times_to_write()
            numerator, denominator = schedule[-1] if schedule else (0, 0)
            submitted_time = numerator / denominator if denominator > 0 else timeline_time
            for updates in range(30):
                frame = capture.first_at_or_after(submitted_time, sequence=previous_sequence)
                if frame is not None:
                    if previous_frame and frame.reference_time_s > submitted_time + 1e-5:
                        raise RuntimeError(
                            "Isaac writer skipped the submitted sensor render "
                            f"(frame={physics_frame}, timeline before={before_time}, "
                            f"after={timeline_time}, scheduled={submitted_time}, "
                            f"received={frame.reference_time_s}, updates={updates})"
                        )
                    self._playing_camera_frame = frame
                    self._collection_render_group += 1
                    self._last_sensor_render_physics_frame = physics_frame
                    self._playing_camera_history_aligned = previous_frame is not None and (
                        not self._playing_camera_time_sampled_stage or self._playing_camera_drain_updates == 0
                    )
                    self._playing_camera_drain_updates = updates
                    break
                self.world.render()
            else:
                latest_time = frame.reference_time_s if frame is not None else None
                raise RuntimeError(
                    "Isaac writer did not produce a synchronized camera frame "
                    f"(submitted={submitted_time}, latest={latest_time}, missing={capture.incomplete})"
                )
        return self._playing_camera_frame

    def _read_paused_camera(self, state: SensorState, physics_frame: int) -> dict[str, Any]:
        import omni.replicator.core as rep

        self._restore_camera_annotators(state)
        # Replicator renders every active camera product together. Extra
        # renders for shader startup invalidate the temporal correspondence.
        if self._last_sensor_render_physics_frame != physics_frame:
            rep.orchestrator.step()
            self._collection_render_group += 1
            self._last_sensor_render_physics_frame = physics_frame
        raw = state.camera_channels.read_raw()
        if raw is None:
            was_playing = bool(self.world.is_playing())
            if was_playing:
                self.world.pause()
            try:
                for _ in range(30):
                    rep.orchestrator.step()
                    self._collection_render_group += 1
                    raw = state.camera_channels.read_raw()
                    if raw is not None:
                        break
            finally:
                if was_playing:
                    self.world.play()
        if raw is None:
            raise RuntimeError(f"Isaac camera annotators did not produce data for {state.prim_path}")
        return raw

    def _capture_camera(
        self, state: SensorState, physics_frame: int, position: Any, orientation: Any, playing_capture: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from moveanyx.backend.isaac.capture.camera_lens import read_calibration
        from moveanyx.calibration import camera_extrinsics

        writer_frame = None
        if playing_capture is None:
            raw = self._read_paused_camera(state, physics_frame)
        else:
            writer_frame = self._read_playing_cameras(playing_capture, physics_frame)
            raw = writer_frame.raw_by_sensor[state.identifier]
        arrays, metadata = state.camera_channels.process(
            raw, frame=physics_frame, render_group=self._collection_render_group,
            history_aligned=playing_capture is not None and self._playing_camera_history_aligned,
            native_to_backward_px=(1., 1.) if playing_capture is not None else None,
        )
        world_cv, cv_world = camera_extrinsics(position, orientation)
        calibration = read_calibration(state.camera)
        metadata.update(
            render_group=self._collection_render_group, calibration=calibration,
            T_world_camera_opencv=world_cv.tolist(), T_camera_opencv_world=cv_world.tolist(),
        )
        if writer_frame is not None:
            metadata.update(
                writer_sequence=writer_frame.sequence, writer_timestamp_s=writer_frame.reference_time_s,
                writer_drain_updates=self._playing_camera_drain_updates,
            )
        if state.point_tracker is not None:
            import omni.timeline
            import omni.usd

            stage = omni.usd.get_context().get_stage()
            timeline = omni.timeline.get_timeline_interface()
            render_time = timeline.get_current_time() if writer_frame is None else writer_frame.reference_time_s
            time_code = render_time * stage.GetTimeCodesPerSecond()
            point_arrays, point_metadata = state.point_tracker.capture(
                stage, time_code=time_code,
                calibration=calibration, T_camera_opencv_world=cv_world,
                depth_m=arrays["depth"], instance_ids=arrays["instance"],
                instance_paths=metadata["instance_id_to_prim_path"],
                clipping_range=state.camera.get_clipping_range(),
                live_body_pose=self._live_body_pose,
            )
            arrays.update(point_arrays)
            metadata.update(point_metadata)
            metadata["usd_time_code"] = time_code
        for private_channel in {"depth", "instance"} - set(state.config["channels"]):
            arrays.pop(private_channel, None)
        return arrays, metadata

    def destroy_sensor(self, payload: dict[str, Any]) -> dict[str, Any]:
        from isaacsim.core.utils.prims import delete_prim, is_prim_path_valid

        state = self._sensor(payload)
        self._clear_sensor_mount(state.identifier)
        if state.camera is not None:
            self._close_playing_camera_capture()
            state.camera_channels.detach()
            state.camera.destroy()
            self.world.scene.remove_object("sensor_" + state.identifier)
            self._last_sensor_render_physics_frame = -1
        if is_prim_path_valid(state.prim_path):
            delete_prim(state.prim_path)
        self.sensors.pop(state.identifier, None)
        return {"destroyed": True}

    def play_animation(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        self._set_animation_anchor(state)
        return state.scheduler.play(str(payload["action"]), loop=bool(payload.get("loop", False)))

    def schedule_animations(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        self._set_animation_anchor(state)
        return state.scheduler.schedule(list(payload.get("actions", ())))

    def animation_status(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        result = state.scheduler.status()
        position, orientation = self._control_pose(state)
        result["root_location"] = {
            axis: float(position[index] * 100.0)
            for index, axis in enumerate("XYZ")
        }
        result["root_rotation"] = wxyz_to_unreal_rotator(orientation)
        root_motion = state.scheduler.current_root_motion()
        if root_motion is not None:
            result["root_motion_translation"] = {
                axis: float(root_motion.translation[index] * 100.0)
                for index, axis in enumerate("XYZ")
            }
        return result

    def stop_animation(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._robot(payload).scheduler.stop()

    def _set_animation_anchor(self, state: RobotState) -> None:
        position, orientation = self._control_pose(state)
        state.animation_anchor_position = position
        state.animation_anchor_orientation = orientation
        state.active_animation_key = None
        state.animation_previous_root_translation = None
        state.animation_previous_root_orientation = None
        state.navigation = NavigationState()

    def _apply_animation(self, state: RobotState) -> None:
        sample = state.scheduler.tick(self.control_dt)
        clip = state.scheduler.current_clip
        request = state.scheduler.current_request
        root_motion = state.scheduler.current_root_motion()
        if sample is None or clip is None or request is None or root_motion is None:
            return
        key = (int(state.scheduler.status()["queue_index"]), str(request["action"]))
        if key != state.active_animation_key:
            position, orientation = self._control_pose(state)
            state.animation_anchor_position = position
            state.animation_anchor_orientation = orientation
            state.active_animation_key = key
            state.animation_previous_root_translation = root_motion.translation.copy()
            state.animation_previous_root_orientation = root_motion.orientation.copy()
        mode = str(request.get("root_motion_mode", "continue_root"))
        if (
            state.config.get("execution_mode") == "position_target"
            and state.config.get("navigation_controller") == "twist2_reference"
        ):
            from moveanyx.motion.articulation import root_motion_velocity

            if mode == "freeze_root" or state.animation_previous_root_translation is None:
                world_velocity = np.zeros(3, dtype=np.float64)
                yaw_rate = 0.0
            else:
                world_velocity, yaw_rate = root_motion_velocity(
                    state.animation_previous_root_translation,
                    state.animation_previous_root_orientation,
                    root_motion.translation,
                    root_motion.orientation,
                    self.control_dt,
                    anchor_yaw_radians=_quaternion_yaw(
                        state.animation_anchor_orientation
                    ),
                )
            state.animation_previous_root_translation = root_motion.translation.copy()
            state.animation_previous_root_orientation = root_motion.orientation.copy()
            self._apply_twist2_reference(
                state,
                sample,
                world_reference_velocity=world_velocity,
                yaw_rate_override=yaw_rate,
            )
            return

        if mode == "freeze_root":
            position = state.animation_anchor_position
            orientation = state.animation_anchor_orientation
        else:
            # RootMotionPose horizontal translation is already expressed in
            # first-frame heading space.  Apply only the destination heading to
            # XY, preserving world Z; applying the full tilted root quaternion
            # would turn pelvis pitch into artificial vertical drift.
            anchor_position = state.animation_anchor_position
            anchor_orientation = state.animation_anchor_orientation
            if mode == "force_origin":
                anchor_position = state.spawn_position
                anchor_orientation = state.spawn_orientation
            anchor_yaw = _quaternion_yaw(anchor_orientation)
            c, s = cos(anchor_yaw), sin(anchor_yaw)
            local = root_motion.translation
            position = anchor_position + np.asarray((
                c * local[0] - s * local[1],
                s * local[0] + c * local[1],
                local[2],
            ))
            # Continue heading, but use this clip's authored pitch/roll.
            # Never accumulate previous clips' pelvis tilt into the world root.
            orientation = state.scheduler.current_playback_root_orientation(anchor_yaw)
        self._set_robot_qpos(state, sample, position=position, orientation=orientation)

    def navigate_to(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        execution_mode = str(state.config.get("execution_mode", "kinematic_replay"))
        controller = str(state.config.get("navigation_controller", "reference_replay"))
        valid_pair = (
            execution_mode == "kinematic_replay" and controller == "reference_replay"
        ) or (
            execution_mode == "position_target" and controller == "joint_position_reference"
        ) or (
            execution_mode == "position_target" and controller == "velocity_policy"
        ) or (
            execution_mode == "position_target" and controller == "twist2_reference"
        )
        if not valid_pair:
            raise NotImplementedError(
                "Isaac navigation needs reference_replay+kinematic_replay or "
                "a joint_position_reference/velocity_policy/twist2_reference "
                "position_target controller"
            )
        if (
            controller not in {"velocity_policy"}
            and "walk_forward" not in state.config.get("animation_assets", {})
        ):
            raise ValueError("Isaac navigation requires animation_assets['walk_forward']")
        if controller == "velocity_policy" and state.locomotion_policy is None:
            raise RuntimeError("Isaac velocity locomotion policy was not initialized")
        if controller == "twist2_reference" and state.twist2_policy is None:
            raise RuntimeError("Isaac TWIST2 reference tracker was not initialized")
        current, orientation = self._control_pose(state)
        destination = np.asarray(payload["destination_m"], dtype=np.float64)
        state.scheduler.stop()
        planner = str(state.config.get("navigation_planner", "grid_aabb"))
        try:
            if planner == "direct":
                route = (np.asarray(current, dtype=float), destination.copy())
            elif planner == "grid_aabb":
                route = plan_grid_route(
                    current, destination, self._navigation_obstacles(
                        max_planar_area_m2=float(state.config.get(
                            "navigation_obstacle_max_planar_area_m2", 400.0,
                        )),
                        prediction_horizon_seconds=float(state.config.get(
                            "navigation_dynamic_prediction_horizon_seconds", 0.75,
                        )),
                        max_prediction_speed_m_s=float(state.config.get(
                            "navigation_dynamic_prediction_max_speed_m_s", 2.0,
                        )),
                    ),
                    grid_resolution_m=float(state.config.get(
                        "navigation_grid_resolution_m", 0.20,
                    )),
                    agent_radius_m=float(state.config.get(
                        "navigation_agent_radius_m", 0.35,
                    )),
                    clearance_weight=float(state.config.get(
                        "navigation_clearance_weight", 2.0,
                    )),
                    soft_clearance_m=float(state.config.get(
                        "navigation_soft_clearance_m", 0.60,
                    )),
                    start_yaw_radians=_quaternion_yaw(orientation),
                    heading_lead_m=float(state.config.get(
                        "navigation_heading_lead_m", 0.80,
                    )),
                )
            else:
                raise ValueError(f"unknown Isaac navigation planner: {planner}")
        except Exception as error:
            state.navigation = NavigationState(
                state="Failed", error=str(error), destination=destination,
                acceptance_radius=float(payload["acceptance_radius_m"]),
                speed=float(payload["speed_m_s"]),
                route_points=[np.asarray(current, dtype=float).tolist()],
            )
            return self._navigation_status(state)
        state.navigation = NavigationState(
            state="Moving",
            destination=destination,
            acceptance_radius=float(payload["acceptance_radius_m"]),
            speed=float(payload["speed_m_s"]),
            route_points=[np.asarray(point, dtype=float).tolist() for point in route],
            route_index=1 if len(route) > 1 else 0,
            root_write_count_at_start=state.root_write_count,
        )
        state.velocity_policy_command_speed = 0.0
        state.velocity_policy_turning_in_place = False
        state.twist2_command_speed = 0.0
        state.twist2_command_yaw_rate = 0.0
        if (
            execution_mode == "position_target"
            and controller == "joint_position_reference"
        ):
            self._initialize_navigation_root_drive(state)
            state.navigation_reference_root_position = np.asarray(
                current, dtype=np.float64,
            ).copy()
            state.navigation_reference_root_orientation = np.asarray(
                orientation, dtype=np.float64,
            ).copy()
            state.navigation_reference_world_velocity = np.zeros(
                3, dtype=np.float64,
            )
            state.navigation_reference_angular_velocity = np.zeros(
                3, dtype=np.float64,
            )
            state.navigation_root_drive_samples = 0
        return self._navigation_status(state)

    def _navigation_obstacles(
        self, *, max_planar_area_m2: float = 400.0,
        prediction_horizon_seconds: float = 0.0,
        max_prediction_speed_m_s: float = 2.0,
        separate_dynamic: bool = False,
    ) -> tuple[Any, ...] | tuple[tuple[Any, ...], tuple[tuple[Any, Any, np.ndarray], ...]]:
        """Project compact collision geometry at its live PhysX pose onto XY.

        AABB planning cannot represent large concave meshes.  Digital-twin
        shells commonly have sparse vertices hundreds of metres apart, so their
        aligned bounds look like solid boxes covering the complete task.  Keep
        those meshes in PhysX, but exclude their coarse AABBs from this simple
        reference planner.  Dynamic task obstacles are different: PhysX moves
        them in Fabric without necessarily authoring their settled pose back to
        USD.  Rebase their authored bounds from the USD rigid-body pose onto the
        live Fabric pose before planning.
        """
        import omni.usd
        from isaacsim.core.utils.xforms import get_world_pose
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        cache_key = (str(stage.GetRootLayer().identifier), float(max_planar_area_m2))
        if self._navigation_geometry_cache_key == cache_key:
            result = list(self._navigation_static_obstacles)
            dynamic_predictions: list[tuple[Any, Any, np.ndarray]] = []
            body_poses: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
            for spec in self._navigation_dynamic_specs:
                body_path = spec["rigid_body_path"]
                if body_path not in body_poses:
                    try:
                        translation, orientation = get_world_pose(body_path, fabric=True)
                        body_poses[body_path] = (
                            np.asarray(translation, dtype=np.float64),
                            normalize_wxyz(orientation),
                        )
                    except Exception:
                        body_poses[body_path] = None
                pose = body_poses[body_path]
                if pose is None:
                    result.append(spec["fallback_obstacle"])
                    continue
                translation, orientation = pose
                corners = np.asarray([
                    translation + rotate_vector_wxyz(orientation, point)
                    for point in spec["rigid_local_corners"]
                ], dtype=np.float64)
                minimum = corners.min(axis=0)
                maximum = corners.max(axis=0)
                vertical_extent = float(maximum[2] - minimum[2])
                planar_area = float(maximum[0] - minimum[0]) * float(
                    maximum[1] - minimum[1]
                )
                if (
                    is_ground_slab_obstacle(minimum, maximum)
                    or (maximum[2] <= 0.10 and vertical_extent <= 0.02)
                    or minimum[2] >= 1.80
                    or planar_area > max_planar_area_m2
                ):
                    continue
                try:
                    obstacle = ConvexPolygonObstacle.from_points(corners[:, :2])
                    predicted_obstacle = obstacle
                    is_moving = False
                    if prediction_horizon_seconds > 0.0:
                        now = float(self.world.current_time)
                        previous = self._navigation_dynamic_pose_history.get(body_path)
                        velocity = np.zeros(2, dtype=np.float64)
                        if previous is not None:
                            previous_time, previous_translation = previous
                            elapsed = now - previous_time
                            if elapsed >= 0.02:
                                velocity = (translation[:2] - previous_translation[:2]) / elapsed
                                speed = float(np.linalg.norm(velocity))
                                if speed > max_prediction_speed_m_s * 3.0:
                                    # Ignore teleport/initial-placement deltas.
                                    velocity[:] = 0.0
                                elif speed > max_prediction_speed_m_s:
                                    velocity *= max_prediction_speed_m_s / speed
                        self._navigation_dynamic_pose_history[body_path] = (
                            now, translation.copy(),
                        )
                        if float(np.linalg.norm(velocity)) >= 0.08:
                            is_moving = True
                            predicted_obstacle = predict_swept_obstacle(
                                corners[:, :2], velocity,
                                prediction_horizon_seconds,
                            )
                    if separate_dynamic:
                        if is_moving:
                            dynamic_predictions.append((
                                obstacle, predicted_obstacle, velocity.copy(),
                            ))
                            # Keep moving bodies out of spatial A*. Their
                            # prediction is only a temporary yield trigger.
                        else:
                            # A dynamic rigid body at rest is just a static
                            # collider until a real velocity is observed.
                            result.append(obstacle)
                    else:
                        result.append(predicted_obstacle)
                except ValueError:
                    fallback = AxisAlignedObstacle(
                        float(minimum[0]), float(minimum[1]),
                        float(maximum[0]), float(maximum[1]),
                    )
                    if separate_dynamic:
                        result.append(fallback)
                    else:
                        result.append(fallback)
            if separate_dynamic:
                return tuple(result), tuple(dynamic_predictions)
            return tuple(result)

        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
            useExtentsHint=True,
        )
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        def live_bounds(prim, minimum: np.ndarray, maximum: np.ndarray):
            rigid_body = prim
            while rigid_body and rigid_body.IsValid():
                if rigid_body.HasAPI(UsdPhysics.RigidBodyAPI):
                    break
                rigid_body = rigid_body.GetParent()
            if not rigid_body or not rigid_body.IsValid():
                return minimum, maximum, None, None

            try:
                authored = xform_cache.GetLocalToWorldTransform(rigid_body)
                authored_translation = np.asarray(
                    authored.ExtractTranslation(), dtype=np.float64,
                )
                authored_quaternion = authored.ExtractRotationQuat()
                authored_orientation = normalize_wxyz((
                    authored_quaternion.GetReal(),
                    *authored_quaternion.GetImaginary(),
                ))
                live_translation, live_orientation = get_world_pose(
                    str(rigid_body.GetPath()), fabric=True,
                )
                live_translation = np.asarray(live_translation, dtype=np.float64)
                live_orientation = normalize_wxyz(live_orientation)
            except Exception:
                return minimum, maximum, None, None

            local_range = cache.ComputeLocalBound(prim).ComputeAlignedRange()
            local_minimum = np.asarray(local_range.GetMin(), dtype=np.float64)
            local_maximum = np.asarray(local_range.GetMax(), dtype=np.float64)
            local_corners = np.asarray([
                (x, y, z)
                for x in (local_minimum[0], local_maximum[0])
                for y in (local_minimum[1], local_maximum[1])
                for z in (local_minimum[2], local_maximum[2])
            ], dtype=np.float64)
            authored_prim = xform_cache.GetLocalToWorldTransform(prim)
            authored_world_corners = np.asarray([
                authored_prim.Transform(Gf.Vec3d(*corner))
                for corner in local_corners
            ], dtype=np.float64)
            rigid_local_corners = np.asarray([
                rotate_vector_wxyz(
                    inverse_wxyz(authored_orientation),
                    corner - authored_translation,
                )
                for corner in authored_world_corners
            ])
            live_corners = np.asarray([
                live_translation + rotate_vector_wxyz(live_orientation, corner)
                for corner in rigid_local_corners
            ])
            try:
                fallback_obstacle = ConvexPolygonObstacle.from_points(
                    live_corners[:, :2],
                )
            except ValueError:
                fallback_obstacle = AxisAlignedObstacle(
                    float(live_corners[:, 0].min()),
                    float(live_corners[:, 1].min()),
                    float(live_corners[:, 0].max()),
                    float(live_corners[:, 1].max()),
                )
            dynamic_spec = {
                "rigid_body_path": str(rigid_body.GetPath()),
                "rigid_local_corners": rigid_local_corners,
                "fallback_obstacle": fallback_obstacle,
                "live_translation": live_translation.copy(),
            }
            return (
                live_corners.min(axis=0), live_corners.max(axis=0),
                live_corners, dynamic_spec,
            )

        result = []
        static_obstacles = []
        dynamic_specs = []
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if any(part in path for part in ("/Humanoids/", "/HoiNav/", "/Sensors/")):
                continue
            if not prim.IsA(UsdGeom.Gprim) or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            minimum = np.asarray(bounds.GetMin(), dtype=float)
            maximum = np.asarray(bounds.GetMax(), dtype=float)
            minimum, maximum, live_corners, dynamic_spec = live_bounds(
                prim, minimum, maximum,
            )
            # Ignore flat floor slabs and overhead geometry that cannot block G1's
            # body.  A low object is not automatically floor: the HumanoidArena
            # room contains 6 cm-high baseboard strips that physically stop G1.
            # Keep those lips in the planner while excluding zero/thin floor slabs.
            vertical_extent = float(maximum[2] - minimum[2])
            if (
                is_ground_slab_obstacle(minimum, maximum)
                or (maximum[2] <= 0.10 and vertical_extent <= 0.02)
                or minimum[2] >= 1.80
            ):
                continue
            if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
                continue
            planar_area = float(
                max(0.0, maximum[0] - minimum[0])
                * max(0.0, maximum[1] - minimum[1])
            )
            if planar_area > max_planar_area_m2:
                continue
            if live_corners is not None:
                try:
                    obstacle = ConvexPolygonObstacle.from_points(
                        live_corners[:, :2],
                    )
                    result.append(obstacle)
                    if dynamic_spec is not None:
                        dynamic_spec["fallback_obstacle"] = obstacle
                        dynamic_specs.append(dynamic_spec)
                    else:
                        static_obstacles.append(obstacle)
                    continue
                except ValueError:
                    pass
            obstacle = AxisAlignedObstacle(
                float(minimum[0]), float(minimum[1]),
                float(maximum[0]), float(maximum[1]),
            )
            result.append(obstacle)
            if dynamic_spec is not None:
                dynamic_spec["fallback_obstacle"] = obstacle
                dynamic_specs.append(dynamic_spec)
            else:
                static_obstacles.append(obstacle)
        self._navigation_geometry_cache_key = cache_key
        self._navigation_static_obstacles = tuple(static_obstacles)
        self._navigation_dynamic_specs = tuple(dynamic_specs)
        current_time = float(self.world.current_time)
        for spec in dynamic_specs:
            self._navigation_dynamic_pose_history.setdefault(
                spec["rigid_body_path"],
                (
                    current_time,
                    np.asarray(spec["live_translation"], dtype=np.float64).copy(),
                ),
            )
        if separate_dynamic:
            # This first call establishes the geometry cache and seeds velocity
            # history. Dynamic predictions are available on the next poll.
            return tuple(static_obstacles), ()
        return tuple(result)

    def navigation_obstacle_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Internal diagnostic: read current or predicted collision footprints."""
        obstacles = self._navigation_obstacles(
            prediction_horizon_seconds=float(
                payload.get("prediction_horizon_seconds", 0.0),
            ),
            max_prediction_speed_m_s=float(
                payload.get("max_prediction_speed_m_s", 2.0),
            ),
        )
        footprints = []
        for obstacle in obstacles:
            if isinstance(obstacle, ConvexPolygonObstacle):
                vertices = obstacle.vertices
            else:
                vertices = (
                    (obstacle.minimum_x, obstacle.minimum_y),
                    (obstacle.maximum_x, obstacle.minimum_y),
                    (obstacle.maximum_x, obstacle.maximum_y),
                    (obstacle.minimum_x, obstacle.maximum_y),
                )
            footprints.append([[float(x), float(y)] for x, y in vertices])
        return {"footprints_m": footprints}

    def enable_automatic_locomotion(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        speed = float(payload.get("speed_cm_s", 55.0)) / 100.0
        if not np.isfinite(speed) or speed <= 0.0:
            raise ValueError("automatic locomotion speed must be finite and positive")
        state.locomotion_enabled = True
        state.locomotion_speed_m_s = speed
        state.locomotion_draw_debug = bool(payload.get("draw_debug", False))
        return self._locomotion_status(state)

    def disable_automatic_locomotion(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        state.locomotion_enabled = False
        state.locomotion_speed_m_s = 0.0
        state.locomotion_draw_debug = False
        return self._locomotion_status(state)

    def locomotion_status(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._locomotion_status(self._robot(payload))

    @staticmethod
    def _locomotion_status(state: RobotState) -> dict[str, Any]:
        moving = state.navigation.state == "Moving"
        playback = state.navigation.locomotion
        turning = moving and playback is not None and playback.stage != "walk"
        return {
            "enabled": bool(state.locomotion_enabled),
            "mode": 1 if state.locomotion_enabled else 0,
            "terrain": "StaticCollisionGrid",
            "stage": (
                "Navigating" if state.locomotion_enabled and moving
                else "Ready" if state.locomotion_enabled else "Disabled"
            ),
            "error": state.navigation.error if state.navigation.state == "Failed" else "",
            "requested_speed": state.locomotion_speed_m_s * 100.0,
            "applied_speed": state.navigation.speed * 100.0 if moving else 0.0,
            "animation": playback.action if turning else "walk_forward" if moving else "",
            "animation_time": playback.phase if turning else state.navigation.phase_distance,
        }

    def navigation_status(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        result = self._navigation_status(state)
        if payload.get("include_qpos", False):
            position, orientation = state.robot.get_world_pose()
            result["actual_qpos"] = np.r_[position, orientation,
                np.asarray(state.robot.get_joint_positions())[state.robot_joint_indices]].tolist()
        return result

    def cancel_navigation(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._robot(payload)
        state.navigation.state = "Cancelled"
        return self._navigation_status(state)

    def _navigation_status(self, state: RobotState) -> dict[str, Any]:
        position, orientation = self._control_pose(state)
        execution_mode = str(state.config.get("execution_mode", "kinematic_replay"))
        controller = str(state.config.get("navigation_controller", "reference_replay"))
        rotation = wxyz_to_unreal_rotator(orientation)
        linear_velocity = np.zeros(3, dtype=np.float64)
        if hasattr(state.robot, "get_linear_velocity"):
            raw_velocity = state.robot.get_linear_velocity()
            if raw_velocity is not None:
                linear_velocity = np.asarray(raw_velocity, dtype=np.float64)
        joint_error = 0.0
        actual_joints = state.robot.get_joint_positions()
        if actual_joints is not None and state.desired_qpos is not None:
            delta = np.asarray(actual_joints, dtype=np.float64) - state.desired_qpos
            joint_error = float(np.sqrt(np.mean(delta * delta)))
        route = [np.asarray(point, dtype=float) for point in state.navigation.route_points]
        if route and state.navigation.route_index < len(route):
            remaining = float(np.linalg.norm((route[state.navigation.route_index] - position)[:2]))
            remaining += sum(
                float(np.linalg.norm((b - a)[:2]))
                for a, b in zip(
                    route[state.navigation.route_index:],
                    route[state.navigation.route_index + 1:],
                )
            )
            delta = route[state.navigation.route_index] - position
        else:
            remaining = float(np.linalg.norm((state.navigation.destination - position)[:2]))
            delta = state.navigation.destination - position
        desired_yaw = atan2(delta[1], delta[0]) if np.linalg.norm(delta[:2]) > 1e-9 else _quaternion_yaw(orientation)
        yaw_error = abs((desired_yaw - _quaternion_yaw(orientation) + np.pi) % (2 * np.pi) - np.pi)
        return {
            "state": state.navigation.state,
            "error": state.navigation.error,
            "destination": dict(zip("XYZ", (state.navigation.destination * 100.0).tolist())),
            "current_location": dict(zip("XYZ", (np.asarray(position) * 100.0).tolist())),
            "remaining_distance": remaining * 100.0,
            "speed": state.navigation.speed * 100.0,
            "turning": bool(state.navigation.state == "Moving" and (
                (state.navigation.locomotion and state.navigation.locomotion.stage != "walk")
                or yaw_error > np.deg2rad(5.0))),
            "turn_count": int(state.navigation.locomotion.cycles if state.navigation.locomotion else state.twist2_turn_cycle_count),
            "turn_progress": (float(state.navigation.locomotion.progress)
                if state.navigation.locomotion and state.navigation.locomotion.stage != "walk"
                else max(0.0, 1.0 - yaw_error / np.pi)),
            "turn_target_angle": float(np.rad2deg(desired_yaw)),
            "route_points": [dict(zip("XYZ", (np.asarray(p) * 100.0).tolist()))
                             for p in state.navigation.route_points],
            "route_index": int(state.navigation.route_index),
            "replan_count": int(state.navigation.replan_count),
            "replan_failure_count": int(state.navigation.replan_failure_count),
            "last_replan_error": state.navigation.last_replan_error,
            "route_deviation_cm": float(state.navigation.route_deviation_m * 100.0),
            "nearest_obstacle_distance_cm": float(
                state.navigation.nearest_obstacle_distance_m * 100.0
                if np.isfinite(state.navigation.nearest_obstacle_distance_m)
                else 0.0
            ),
            "current_route_blocked": bool(state.navigation.current_route_blocked),
            "dynamic_waiting": bool(state.navigation.dynamic_waiting),
            "dynamic_evasion_active": bool(state.navigation.dynamic_evasion_active),
            "dynamic_obstacle_count": int(state.navigation.dynamic_obstacle_count),
            "dynamic_obstacle_max_speed_m_s": float(
                state.navigation.dynamic_obstacle_max_speed_m_s,
            ),
            "navmesh_samples": [dict(zip("XYZ", (np.asarray(p) * 100.0).tolist()))
                                for p in state.navigation.route_points],
            "locomotion_action": (
                f"{controller}:{state.navigation.locomotion.stage}:{state.navigation.locomotion.action}"
                if state.navigation.locomotion and state.navigation.locomotion.stage != "walk"
                else f"{controller}:walk_forward"
            ),
            "controller": controller,
            "execution_mode": execution_mode,
            "physically_closed_loop": controller in {
                "joint_position_reference", "velocity_policy", "twist2_reference",
            },
            "root_height_cm": float(position[2] * 100.0),
            "root_pitch_degrees": float(rotation["Pitch"]),
            "root_roll_degrees": float(rotation["Roll"]),
            "root_yaw_degrees": float(rotation["Yaw"]),
            "actual_speed": float(np.linalg.norm(linear_velocity[:2]) * 100.0),
            "joint_position_error_rms": joint_error,
            "fallen": bool(state.navigation.fallen),
            "elapsed_seconds": float(state.navigation.elapsed_seconds),
            "stalled_seconds": float(state.navigation.stalled_seconds),
            "root_writes_during_navigation": max(
                0, state.root_write_count - state.navigation.root_write_count_at_start,
            ),
            "joint_target_commands": int(state.joint_target_commands),
            "navigation_root_drive_enabled": bool(
                state.navigation_root_drive_enabled
            ),
            "navigation_root_drive_samples": int(
                state.navigation_root_drive_samples
            ),
            "navigation_root_drive_force_n": (
                state.navigation_root_drive_force_n.tolist()
            ),
            "navigation_root_drive_torque_nm": (
                state.navigation_root_drive_torque_nm.tolist()
            ),
            "reference_speed_cm_s": float(state.twist2_reference_speed * 100.0),
            "reference_yaw_rate_degrees_s": float(
                np.rad2deg(state.twist2_reference_yaw_rate)
            ),
            "reference_root_height_cm": float(state.twist2_reference_height * 100.0),
            "tracker_action_rms": float(state.twist2_action_rms),
            "reference_phase_seconds": float(state.navigation.phase_distance),
            "turn_clip_phase_seconds": float(state.navigation.locomotion.phase if state.navigation.locomotion else state.twist2_turn_phase_seconds),
            "turn_clip_action": (state.navigation.locomotion.action if state.navigation.locomotion and state.navigation.locomotion.stage != "walk" else state.twist2_turn_action),
            "turn_clip_cycle_count": int(state.navigation.locomotion.cycles if state.navigation.locomotion else state.twist2_turn_cycle_count),
        }

    def _apply_navigation(self, state: RobotState) -> None:
        nav = state.navigation
        if nav.state != "Moving":
            return
        position, orientation = self._control_pose(state)
        route = nav.route_points
        if not route or nav.route_index >= len(route):
            nav.state = "Succeeded"
            return
        target = np.asarray(route[nav.route_index], dtype=float)
        segment_start = np.asarray(route[max(0, nav.route_index - 1)], dtype=float)
        route_deviation = distance_to_segment_xy(position, segment_start, target)
        nav.route_deviation_m = route_deviation
        deviation_limit = float(state.config.get(
            "navigation_replan_deviation_m", 0.15,
        ))
        # Slow the physical solver before a large cross-track error becomes a
        # global replan. This gives TWIST2 time to turn back onto the path.
        tracking_speed = nav.speed * float(np.clip(
            1.0 - 0.8 * route_deviation / max(deviation_limit, 1e-3),
            0.20, 1.0,
        ))
        agent_radius_for_speed = float(state.config.get(
            "navigation_agent_radius_m", 0.35,
        ))
        if np.isfinite(nav.nearest_obstacle_distance_m):
            obstacle_margin = (
                nav.nearest_obstacle_distance_m - agent_radius_for_speed
            )
            clearance_speed_scale = float(np.clip(
                obstacle_margin / 0.50, 0.0, 1.0,
            ))
            tracking_speed *= clearance_speed_scale
            actual_velocity = np.asarray(
                state.robot.get_linear_velocity(), dtype=np.float64,
            )
            actual_speed = float(np.linalg.norm(actual_velocity[:2]))
            braking_acceleration = float(state.config.get(
                "navigation_braking_deceleration_m_s2",
                state.config.get("twist2_speed_acceleration_m_s2", 0.15),
            ))
            reaction_time = float(state.config.get(
                "navigation_replan_interval_seconds", 0.50,
            )) + self.control_dt
            # Preserve a low turning crawl so the body can rotate away from a
            # nearby obstacle; a hard zero here traps TWIST2 at its minimum yaw
            # rate and caused a safe but permanent stall in the live cube test.
            minimum_turning_speed = nav.speed * 0.20
            tracking_speed = min(
                tracking_speed,
                max(
                    minimum_turning_speed,
                    safe_speed_for_clearance(
                        obstacle_margin, actual_speed,
                        deceleration_m_s2=braking_acceleration,
                        reaction_time_s=reaction_time,
                    ),
                ),
            )
        final_waypoint = nav.route_index == len(route) - 1
        waypoint_radius = (
            nav.acceptance_radius if final_waypoint else
            float(state.config.get(
                "physical_navigation_waypoint_radius_m",
                max(0.06, min(0.14, float(state.config.get(
                    "navigation_grid_resolution_m", 0.20,
                )) * 0.7)),
            ))
        )
        if state.config.get("execution_mode") == "position_target":
            nav.elapsed_seconds += self.control_dt
            rotation = wxyz_to_unreal_rotator(orientation)
            fall_height = float(state.config.get(
                "physical_navigation_fall_height_m", 0.45,
            ))
            fall_tilt = float(state.config.get(
                "physical_navigation_fall_tilt_degrees", 60.0,
            ))
            if (
                float(position[2]) < fall_height
                or abs(float(rotation["Pitch"])) > fall_tilt
                or abs(float(rotation["Roll"])) > fall_tilt
            ):
                nav.state = "Failed"
                nav.fallen = True
                nav.error = (
                    "Physical articulation fell: "
                    f"height={float(position[2]):.3f}m "
                    f"pitch={float(rotation['Pitch']):.1f}deg "
                    f"roll={float(rotation['Roll']):.1f}deg"
                )
                return

            # Re-read live Fabric collision poses at a bounded rate.  Replan if
            # the physical robot has drifted away from its current route segment
            # or if a newly moved obstacle blocks that segment.  This is a
            # trigger-based global replan; the low-level tracker remains TWIST2.
            replan_interval = float(state.config.get(
                "navigation_replan_interval_seconds", 0.50,
            ))
            if nav.elapsed_seconds - nav.last_replan_seconds >= replan_interval:
                obstacle_limit = float(state.config.get(
                    "navigation_obstacle_max_planar_area_m2", 400.0,
                ))
                live_obstacles, dynamic_predictions = self._navigation_obstacles(
                    max_planar_area_m2=obstacle_limit,
                    # A short swept prediction is a yield trigger only. It is
                    # deliberately kept out of spatial A* because that planner
                    # loses occupancy timing and turns the sweep into a wall.
                    prediction_horizon_seconds=float(state.config.get(
                        "navigation_dynamic_prediction_horizon_seconds", 3.0,
                    )),
                    max_prediction_speed_m_s=float(state.config.get(
                        "navigation_dynamic_prediction_max_speed_m_s", 2.0,
                    )),
                    separate_dynamic=True,
                )
                current_dynamic = [item[0] for item in dynamic_predictions]
                nav.dynamic_obstacle_count = len(dynamic_predictions)
                nav.dynamic_obstacle_max_speed_m_s = max(
                    (float(np.linalg.norm(item[2])) for item in dynamic_predictions),
                    default=0.0,
                )
                all_live_obstacles = [*live_obstacles, *current_dynamic]
                if all_live_obstacles:
                    nav.nearest_obstacle_distance_m = min(
                        obstacle_bounds_distance_xy(position, obstacle)
                        for obstacle in all_live_obstacles
                    )
                else:
                    nav.nearest_obstacle_distance_m = float("inf")
                agent_radius = float(state.config.get(
                    "navigation_agent_radius_m", 0.35,
                ))
                grid_resolution = float(state.config.get(
                    "navigation_grid_resolution_m", 0.20,
                ))
                # Check the entire untraversed route against live collision poses.
                # A moving object can block a later leg before it blocks the
                # immediate waypoint segment, so checking only position->target
                # lets the humanoid keep committing to a route that is already stale.
                remaining_route = [position] + [
                    np.asarray(point, dtype=float)
                    for point in route[nav.route_index:]
                ]
                dynamic_route_conflict = moving_obstacle_conflicts_with_route(
                    remaining_route,
                    [(item[0], item[2]) for item in dynamic_predictions],
                    robot_speed_m_s=nav.speed,
                    horizon_seconds=float(state.config.get(
                        "navigation_dynamic_prediction_horizon_seconds", 3.0,
                    )),
                    clearance_m=agent_radius,
                    sample_interval_seconds=0.1,
                )
                dynamic_sweeps = [item[1] for item in dynamic_predictions]
                # A time conflict requires a detour only while the current
                # route also intersects that obstacle's swept footprint. Once
                # replanning has moved the route outside the sweep, continue
                # along it; treating the already-safe start clearance as a
                # fresh conflict would freeze the humanoid where the moving
                # body can still reach it.
                dynamic_sweep_blocks_route = (
                    dynamic_route_conflict
                    and route_intersects_obstacles(
                        remaining_route, dynamic_sweeps,
                        clearance_m=agent_radius,
                        sample_spacing_m=grid_resolution * 0.5,
                    )
                )
                nav.dynamic_waiting = dynamic_sweep_blocks_route
                if dynamic_route_conflict:
                    nav.dynamic_evasion_active = True
                elif not dynamic_predictions:
                    nav.dynamic_evasion_active = False
                planning_obstacles = list(live_obstacles)
                if dynamic_sweep_blocks_route:
                    planning_obstacles.extend(dynamic_sweeps)
                route_blocked = any(
                    not segment_is_clear_with_departure(
                        segment_start, segment_end, planning_obstacles,
                        clearance_m=agent_radius,
                        sample_spacing_m=grid_resolution * 0.5,
                    )
                    for segment_start, segment_end in zip(
                        remaining_route, remaining_route[1:],
                    )
                )
                nav.last_replan_seconds = nav.elapsed_seconds
                nav.current_route_blocked = route_blocked
                if route_deviation > deviation_limit or route_blocked:
                    nav.replan_trigger_count += 1
                else:
                    nav.replan_trigger_count = 0
                confirmations = int(state.config.get(
                    "navigation_replan_confirmations", 3,
                ))
                # A confirmed tracking deviation uses hysteresis, but a live
                # collider crossing any remaining leg is a safety trigger and
                # replans immediately instead of waiting another control cycle.
                if route_blocked or nav.replan_trigger_count >= confirmations:
                    nav.replan_trigger_count = 0
                    try:
                        replanned = plan_grid_route(
                            position, nav.destination, planning_obstacles,
                            grid_resolution_m=grid_resolution,
                            agent_radius_m=agent_radius,
                            clearance_weight=float(state.config.get(
                                "navigation_clearance_weight", 2.0,
                            )),
                            soft_clearance_m=float(state.config.get(
                                "navigation_soft_clearance_m", 0.60,
                            )),
                            start_yaw_radians=_quaternion_yaw(orientation),
                            heading_lead_m=float(state.config.get(
                                "navigation_heading_lead_m", 0.80,
                            )),
                        )
                    except ValueError as error:
                        # A conservative live footprint can temporarily close a
                        # narrow grid cell while the physical robot is still on a
                        # valid old segment.  Preserve that route and retry later;
                        # the stall/fall monitors remain responsible for declaring
                        # an actual execution failure.
                        nav.replan_failure_count += 1
                        nav.last_replan_error = str(error)
                        replanned = None
                    if replanned is None:
                        if route_blocked:
                            nav.state = "Failed"
                            reason = nav.last_replan_error or "no collision-free route found"
                            nav.error = (
                                "live obstacle blocks the remaining route; stopping "
                                f"instead of following the stale route: {reason}"
                            )
                            controller = state.config.get("navigation_controller")
                            if controller == "twist2_reference":
                                clip = ArticulationClip.load(
                                    state.config["animation_assets"]["walk_forward"]
                                )
                                self._apply_twist2_reference(
                                    state, clip.sample(nav.phase_distance),
                                    target=position,
                                    speed=0.0,
                                    world_reference_velocity=np.zeros(
                                        3, dtype=np.float64,
                                    ),
                                )
                            elif controller == "velocity_policy":
                                self._apply_velocity_policy(
                                    state, target=None, speed=0.0,
                                )
                            return
                        pass
                    else:
                        nav.route_points = [
                            np.asarray(point, dtype=float).tolist()
                            for point in replanned
                        ]
                        route = nav.route_points
                        nav.route_index = 1 if len(route) > 1 else 0
                        nav.replan_count += 1
                        nav.last_replan_error = ""
                        nav.current_route_blocked = False
                        nav.dynamic_waiting = False
                        nav.best_remaining = float("inf")
                        nav.best_heading_error = float("inf")
                        nav.stalled_seconds = 0.0
                        if nav.route_index >= len(route):
                            nav.state = "Succeeded"
                            return
                        target = np.asarray(route[nav.route_index], dtype=float)
                        final_waypoint = nav.route_index == len(route) - 1
                        waypoint_radius = (
                            nav.acceptance_radius if final_waypoint else
                            float(state.config.get(
                                "physical_navigation_waypoint_radius_m", 0.14,
                            ))
                        )

            actual_waypoint_distance = float(np.linalg.norm((target - position)[:2]))
            advanced_waypoint = False
            if actual_waypoint_distance <= waypoint_radius:
                nav.route_index += 1
                advanced_waypoint = True
                nav.best_remaining = float("inf")
                nav.best_heading_error = float("inf")
                nav.stalled_seconds = 0.0
                if nav.route_index >= len(route):
                    nav.state = "Succeeded"
                    return
                target = np.asarray(route[nav.route_index], dtype=float)
                actual_waypoint_distance = float(
                    np.linalg.norm((target - position)[:2])
                )

            heading_to_waypoint = atan2(
                target[1] - position[1], target[0] - position[0],
            )
            heading_error_to_waypoint = abs((
                heading_to_waypoint - _quaternion_yaw(orientation) + np.pi
            ) % (2.0 * np.pi) - np.pi)
            heading_progress = (
                state.twist2_turning_in_place
                and heading_error_to_waypoint + radians(1.0)
                < nav.best_heading_error
            )
            if actual_waypoint_distance + 0.005 < nav.best_remaining:
                nav.best_remaining = actual_waypoint_distance
                nav.stalled_seconds = 0.0
            elif heading_progress:
                nav.best_heading_error = heading_error_to_waypoint
                nav.stalled_seconds = 0.0
            else:
                nav.stalled_seconds += self.control_dt
            stall_timeout = float(state.config.get(
                "physical_navigation_stall_timeout_seconds", 4.0,
            ))
            if nav.stalled_seconds >= stall_timeout:
                nav.state = "Failed"
                nav.error = (
                    "Physical articulation made no navigation progress for "
                    f"{nav.stalled_seconds:.2f}s"
                )
                return

            if nav.dynamic_waiting:
                # Freezing a forward-walk clip on an arbitrary mid-stride frame
                # still lets the floating base drift and the hands sweep into a
                # crossing object. Yield with a neutral standing reference so
                # TWIST2 can balance and damp residual motion.
                acceleration = float(state.config.get(
                    "twist2_speed_acceleration_m_s2", 0.15,
                ))
                state.twist2_command_speed = max(
                    0.0,
                    state.twist2_command_speed - acceleration * self.control_dt,
                )
                state.twist2_command_yaw_rate = 0.0
                if state.config.get("navigation_controller") == "twist2_reference":
                    self._apply_twist2_reference(
                        state, None, target=None, speed=0.0,
                        world_reference_velocity=np.zeros(3, dtype=np.float64),
                    )
                    return
                if state.config.get("navigation_controller") == "velocity_policy":
                    self._apply_velocity_policy(state, target=None, speed=0.0)
                    return

            if state.config.get("navigation_controller") == "velocity_policy":
                self._apply_velocity_policy(state, target=target, speed=tracking_speed)
                nav.phase_distance += self.control_dt
                return

            if state.config.get("navigation_controller") == "twist2_reference":
                clip = ArticulationClip.load(
                    state.config["animation_assets"]["walk_forward"]
                )
                steering_target = route_lookahead_point(
                    position, route, nav.route_index,
                    lookahead_m=float(state.config.get(
                        "physical_navigation_lookahead_m", 0.60,
                    )),
                )
                desired_yaw = atan2(
                    steering_target[1] - position[1],
                    steering_target[0] - position[0],
                )
                yaw_error = (
                    desired_yaw - _quaternion_yaw(orientation) + np.pi
                ) % (2.0 * np.pi) - np.pi
                turn_threshold = radians(float(state.config.get(
                    "twist2_turn_in_place_threshold_degrees", 20.0,
                )))
                resume_threshold = radians(float(state.config.get(
                    "twist2_turn_resume_threshold_degrees", 15.0,
                )))
                # TWIST2 does not reliably complete a large stationary yaw while
                # tracking a forward gait.  Use a separate standing-reference turn
                # state, then resume the preserved walk phase after heading settles.
                state.twist2_braking_for_turn = False
                root_distance = float(np.linalg.norm(
                    clip.qpos[-1, :2] - clip.qpos[0, :2]
                ))
                acceleration = float(state.config.get(
                    "twist2_speed_acceleration_m_s2", 0.15,
                ))
                arc_speed = min(nav.speed, float(state.config.get(
                    "twist2_arc_turn_speed_m_s", 0.10,
                )))
                if advanced_waypoint:
                    # A route vertex changes the requested heading discontinuously.
                    # Enter the new leg at the low arc speed instead of carrying the
                    # full straight-line command into the corner.
                    state.twist2_command_speed = min(
                        state.twist2_command_speed, arc_speed,
                    )
                    if bool(state.config.get(
                        "twist2_reset_history_at_waypoints", False,
                    )):
                        # Keep the physical pose and clip phase, but begin the
                        # solver context for the new route leg from the current
                        # proprioception instead of stale pre-corner recurrence.
                        state.twist2_history.fill(0.0)
                        state.twist2_last_action.fill(0.0)
                        state.twist2_command_yaw_rate = 0.0
                yaw_magnitude = abs(yaw_error)
                use_turn_state = bool(state.config.get(
                    "twist2_turn_state_enabled", False,
                ))
                if use_turn_state and state.twist2_turning_in_place:
                    action_side = 1.0 if "_left_" in state.twist2_turn_action else -1.0
                    reversed_target = (
                        yaw_magnitude >= turn_threshold
                        and yaw_error * action_side < 0.0
                    )
                    if yaw_magnitude <= resume_threshold or reversed_target:
                        state.twist2_turning_in_place = False
                        state.twist2_command_yaw_rate = 0.0
                        state.twist2_turn_action = ""
                        state.twist2_turn_transition_reference = None
                elif use_turn_state and yaw_magnitude >= turn_threshold:
                    side = "left" if yaw_error > 0.0 else "right"
                    action = f"turn_{side}_90"
                    if action not in state.config.get("animation_assets", {}):
                        action = f"turn_{side}_180"
                    if action in state.config.get("animation_assets", {}):
                        state.twist2_turning_in_place = True
                        state.twist2_turn_action = action
                        state.twist2_turn_phase_seconds = 0.0
                        state.twist2_turn_transition_reference = clip.sample(
                            nav.phase_distance
                        )
                        state.twist2_turn_cycle_count = 0
                else:
                    if use_turn_state:
                        state.twist2_turning_in_place = False
                    elif state.twist2_turning_in_place:
                        state.twist2_turning_in_place = (
                            yaw_magnitude > resume_threshold
                        )
                    else:
                        state.twist2_turning_in_place = (
                            yaw_magnitude >= turn_threshold
                        )
                if state.twist2_turning_in_place and not use_turn_state:
                    if nav.dynamic_evasion_active:
                        # A moving collider can reach a stationary turning G1.
                        # During a predicted dynamic conflict, keep the walk
                        # reference moving along the collision-free detour while
                        # allowing the larger yaw rate needed to align with it.
                        self._apply_twist2_reference(
                            state, clip.sample(nav.phase_distance),
                            target=steering_target, speed=tracking_speed,
                            in_place_turn=True,
                        )
                        nav.phase_distance += self.control_dt
                        return
                    state.twist2_command_speed = max(
                        0.0,
                        state.twist2_command_speed - acceleration * self.control_dt,
                    )
                    # Without a turn clip, use TWIST2's neutral standing reference
                    # and bounded in-place yaw command.  Continuing the forward
                    # gait at near-zero speed caps yaw too tightly and can leave
                    # the humanoid facing an obstacle indefinitely.
                    self._apply_twist2_reference(
                        state, None, target=steering_target, speed=0.0,
                        world_reference_velocity=np.zeros(3, dtype=np.float64),
                        in_place_turn=True,
                    )
                    return
                if use_turn_state and state.twist2_turning_in_place:
                    state.twist2_command_speed = max(
                        0.0,
                        state.twist2_command_speed - acceleration * self.control_dt,
                    )
                    turn_clip = ArticulationClip.load(
                        state.config["animation_assets"][state.twist2_turn_action]
                    )
                    transition_reference = state.twist2_turn_transition_reference
                    if transition_reference is None:
                        transition_reference = clip.sample(nav.phase_distance)
                    if state.twist2_turn_phase_seconds >= turn_clip.duration_seconds:
                        side = "left" if yaw_error > 0.0 else "right"
                        next_angle = (
                            180 if state.twist2_turn_action.endswith("_90") else 90
                        )
                        next_action = f"turn_{side}_{next_angle}"
                        if (
                            state.twist2_turn_action == f"turn_{side}_{90 if next_angle == 180 else 180}"
                            and next_action in state.config.get("animation_assets", {})
                            and yaw_magnitude > resume_threshold
                        ):
                            transition_reference = turn_clip.sample(
                                turn_clip.duration_seconds
                            )
                            state.twist2_turn_action = next_action
                            state.twist2_turn_phase_seconds = 0.0
                            state.twist2_turn_transition_reference = transition_reference
                            state.twist2_turn_cycle_count += 1
                            if state.twist2_turn_cycle_count > 8:
                                nav.state = "Failed"
                                nav.error = "turn reference exhausted before heading aligned"
                                return
                            turn_clip = ArticulationClip.load(
                                state.config["animation_assets"][next_action]
                            )
                    playback_rate = float(state.config.get(
                        "twist2_turn_clip_playback_rate", 0.5,
                    ))
                    previous_turn_phase = state.twist2_turn_phase_seconds
                    state.twist2_turn_phase_seconds = min(
                        turn_clip.duration_seconds,
                        state.twist2_turn_phase_seconds + playback_rate * self.control_dt,
                    )
                    reference = turn_clip.sample(state.twist2_turn_phase_seconds)
                    source_yaw_rate = None
                    if bool(state.config.get("twist2_turn_use_source_yaw_rate", False)):
                        previous_reference = turn_clip.sample(previous_turn_phase)
                        source_yaw_delta = (
                            _quaternion_yaw(reference[3:7])
                            - _quaternion_yaw(previous_reference[3:7])
                            + np.pi
                        ) % (2.0 * np.pi) - np.pi
                        source_yaw_rate = float(np.clip(
                            source_yaw_delta / self.control_dt,
                            -radians(float(state.config.get(
                                "twist2_max_yaw_rate_degrees_per_second", 25.0,
                            ))),
                            radians(float(state.config.get(
                                "twist2_max_yaw_rate_degrees_per_second", 25.0,
                            ))),
                        ))
                    blend_seconds = float(state.config.get(
                        "twist2_turn_clip_blend_seconds", 0.3,
                    ))
                    blend = float(np.clip(
                        state.twist2_turn_phase_seconds / blend_seconds, 0.0, 1.0,
                    ))
                    if source_yaw_rate is not None:
                        source_yaw_rate = (
                            (1.0 - blend) * state.twist2_command_yaw_rate
                            + blend * source_yaw_rate
                        )
                    reference[2] = (
                        (1.0 - blend) * transition_reference[2] + blend * reference[2]
                    )
                    reference[7:] = (
                        (1.0 - blend) * transition_reference[7:] + blend * reference[7:]
                    )
                    self._apply_twist2_reference(
                        state, reference, target=steering_target, speed=0.0,
                        world_reference_velocity=np.zeros(3, dtype=np.float64),
                        in_place_turn=True,
                        yaw_rate_override=source_yaw_rate,
                    )
                    return
                if yaw_magnitude >= turn_threshold:
                    target_speed = arc_speed
                elif yaw_magnitude > resume_threshold:
                    blend = (
                        (yaw_magnitude - resume_threshold)
                        / max(turn_threshold - resume_threshold, 1e-6)
                    )
                    target_speed = tracking_speed + blend * (arc_speed - tracking_speed)
                else:
                    target_speed = tracking_speed
                if nav.route_index < len(route) - 1:
                    # Anticipate a non-straight route vertex.  The path remains the
                    # planner's collision-free polyline; only the approach speed is
                    # reduced so the physical robot can turn without overshooting it.
                    next_target = np.asarray(route[nav.route_index + 1], dtype=float)
                    incoming = target[:2] - position[:2]
                    outgoing = next_target[:2] - target[:2]
                    incoming_length = float(np.linalg.norm(incoming))
                    outgoing_length = float(np.linalg.norm(outgoing))
                    if incoming_length > 1e-8 and outgoing_length > 1e-8:
                        corner_cos = float(np.clip(
                            np.dot(incoming, outgoing)
                            / (incoming_length * outgoing_length),
                            -1.0, 1.0,
                        ))
                        corner_angle = float(np.arccos(corner_cos))
                        if corner_angle > radians(15.0):
                            corner_approach_distance = max(
                                waypoint_radius + 0.35, 0.50,
                            )
                            corner_blend = np.clip(
                                (actual_waypoint_distance - waypoint_radius)
                                / max(
                                    corner_approach_distance - waypoint_radius,
                                    1e-6,
                                ),
                                0.0, 1.0,
                            )
                            corner_speed = arc_speed + float(corner_blend) * (
                                nav.speed - arc_speed
                            )
                            target_speed = min(target_speed, corner_speed)
                speed_delta = np.clip(
                    target_speed - state.twist2_command_speed,
                    -acceleration * self.control_dt,
                    acceleration * self.control_dt,
                )
                state.twist2_command_speed += float(speed_delta)
                tracker_speed = state.twist2_command_speed
                if final_waypoint:
                    tracker_speed = min(
                        nav.speed,
                        max(0.04, 1.2 * max(0.0, actual_waypoint_distance - waypoint_radius)),
                    )
                previous_phase = nav.phase_distance
                nav.phase_distance = advance_walk_phase(
                    previous_phase,
                    clip_duration_seconds=clip.duration_seconds,
                    clip_root_distance_m=root_distance,
                    requested_speed_m_s=tracker_speed,
                    delta_seconds=self.control_dt,
                )
                # The reference clip is a forward gait.  Feed TWIST2 forward
                # velocity in the robot's current frame and use yaw-rate alone
                # to steer the body onto the next route segment.  Pointing the
                # velocity vector at the waypoint while the body still has a
                # large heading error produces a lateral command that conflicts
                # with the forward-walk joint reference and destabilizes G1.
                # Joint pose and phase come from the animation, while the solver's
                # task velocity must remain bounded by the navigation command.  A
                # frame derivative of the pelvis contains gait sway and can spike at
                # a loop boundary, which previously destabilized the physical G1.
                steering_delta = steering_target - position
                steering_distance = float(np.linalg.norm(steering_delta[:2]))
                world_reference_velocity = np.zeros(3, dtype=np.float64)
                if steering_distance > 1e-8:
                    world_reference_velocity[:2] = (
                        steering_delta[:2] * tracker_speed / steering_distance
                    )
                self._apply_twist2_reference(
                    state, clip.sample(nav.phase_distance), target=steering_target,
                    speed=tracker_speed,
                    world_reference_velocity=world_reference_velocity,
                )
                return

            desired_yaw = atan2(target[1] - position[1], target[0] - position[0])
            yaw_error = (
                desired_yaw - _quaternion_yaw(orientation) + np.pi
            ) % (2.0 * np.pi) - np.pi
            enter_turn = radians(float(state.config.get(
                "joint_reference_turn_in_place_threshold_degrees", 20.0,
            )))
            resume_walk = radians(float(state.config.get(
                "joint_reference_turn_resume_threshold_degrees", 8.0,
            )))
            if (
                not state.twist2_turning_in_place
                and abs(yaw_error) >= enter_turn
            ):
                state.twist2_turning_in_place = True
                side = "left" if yaw_error > 0.0 else "right"
                action = f"turn_{side}_90"
                if action not in state.config.get("animation_assets", {}):
                    action = ""
                state.twist2_turn_action = action
                state.twist2_turn_phase_seconds = 0.0
            elif (
                state.twist2_turning_in_place
                and abs(yaw_error) <= resume_walk
            ):
                state.twist2_turning_in_place = False
                state.twist2_turn_action = ""
                state.twist2_turn_phase_seconds = 0.0

            previous_phase = nav.phase_distance
            if state.twist2_turning_in_place and state.twist2_turn_action:
                clip = ArticulationClip.load(
                    state.config["animation_assets"][state.twist2_turn_action]
                )
                previous_phase = state.twist2_turn_phase_seconds
                state.twist2_turn_phase_seconds = min(
                    clip.duration_seconds,
                    previous_phase + float(state.config.get(
                        "joint_reference_turn_clip_playback_rate", 1.0,
                    )) * self.control_dt,
                )
                nav.phase_distance = state.twist2_turn_phase_seconds
                qpos = clip.sample(state.twist2_turn_phase_seconds)
                previous_qpos = clip.sample(previous_phase)
            else:
                clip = ArticulationClip.load(
                    state.config["animation_assets"]["walk_forward"]
                )
                root_distance = float(np.linalg.norm(
                    clip.qpos[-1, :2] - clip.qpos[0, :2]
                ))
                nav.phase_distance = advance_walk_phase(
                    previous_phase,
                    clip_duration_seconds=clip.duration_seconds,
                    clip_root_distance_m=root_distance,
                    requested_speed_m_s=nav.speed,
                    delta_seconds=self.control_dt,
                )
                previous_qpos = clip.sample(previous_phase)
                qpos = clip.sample(nav.phase_distance)
                # In the absence of a turn clip, the gait supplies the joint
                # targets while the bounded root reference below steers.

            current_yaw = _quaternion_yaw(orientation)
            maximum_yaw_step = radians(float(state.config.get(
                "turn_rate_degrees_per_second", 180.0,
            ))) * self.control_dt
            yaw_step = float(np.clip(
                yaw_error, -maximum_yaw_step, maximum_yaw_step,
            ))
            reference_yaw = current_yaw + yaw_step
            planar = target[:2] - position[:2]
            planar_distance = float(np.linalg.norm(planar))
            reference_velocity = np.zeros(3, dtype=np.float64)
            reference_position = np.asarray(position, dtype=np.float64).copy()
            reference_position[2] = float(state.spawn_position[2])
            if not state.twist2_turning_in_place and planar_distance > 1.0e-8:
                reference_velocity[:2] = planar / planar_distance * nav.speed
                reference_position[:2] += (
                    reference_velocity[:2] * self.control_dt
                )
            state.navigation_reference_root_position = reference_position
            state.navigation_reference_root_orientation = _yaw_quaternion(
                reference_yaw
            )
            state.navigation_reference_world_velocity = reference_velocity
            state.navigation_reference_angular_velocity = np.asarray(
                (0.0, 0.0, yaw_step / self.control_dt), dtype=np.float64,
            )

            canonical_velocity = (
                qpos[7:] - previous_qpos[7:]
            ) / self.control_dt
            target_velocity = np.zeros(len(state.robot.dof_names), dtype=np.float32)
            target_velocity[state.robot_joint_indices] = canonical_velocity.astype(
                np.float32
            )
            self._set_robot_qpos(
                state, qpos, joint_velocities=target_velocity,
            )
            return

        nav.elapsed_seconds += self.control_dt
        # Kinematic replay remains available for deterministic visual playback,
        # but a moved collider must not be ignored just because the root is
        # animation-driven. Recheck live PhysX footprints and replan before the
        # next root-pose write; otherwise a stale clip route can teleport through
        # a dynamic obstacle while contact forces are overwritten next frame.
        replan_interval = float(state.config.get(
            "navigation_replan_interval_seconds", 0.50,
        ))
        if nav.elapsed_seconds - nav.last_replan_seconds >= replan_interval:
            obstacle_limit = float(state.config.get(
                "navigation_obstacle_max_planar_area_m2", 400.0,
            ))
            live_obstacles, dynamic_predictions = self._navigation_obstacles(
                max_planar_area_m2=obstacle_limit,
                prediction_horizon_seconds=float(state.config.get(
                    "navigation_dynamic_prediction_horizon_seconds", 3.0,
                )),
                max_prediction_speed_m_s=float(state.config.get(
                    "navigation_dynamic_prediction_max_speed_m_s", 2.0,
                )),
                separate_dynamic=True,
            )
            current_dynamic = [item[0] for item in dynamic_predictions]
            nav.dynamic_obstacle_count = len(dynamic_predictions)
            nav.dynamic_obstacle_max_speed_m_s = max(
                (float(np.linalg.norm(item[2])) for item in dynamic_predictions),
                default=0.0,
            )
            all_live_obstacles = [*live_obstacles, *current_dynamic]
            nav.nearest_obstacle_distance_m = min((
                obstacle_bounds_distance_xy(position, obstacle)
                for obstacle in all_live_obstacles
            ), default=float("inf"))
            agent_radius = float(state.config.get(
                "navigation_agent_radius_m", 0.35,
            ))
            grid_resolution = float(state.config.get(
                "navigation_grid_resolution_m", 0.20,
            ))
            remaining_route = [position] + [
                np.asarray(point, dtype=float) for point in route[nav.route_index:]
            ]
            dynamic_route_conflict = moving_obstacle_conflicts_with_route(
                remaining_route,
                [(item[0], item[2]) for item in dynamic_predictions],
                robot_speed_m_s=nav.speed,
                horizon_seconds=float(state.config.get(
                    "navigation_dynamic_prediction_horizon_seconds", 3.0,
                )),
                clearance_m=agent_radius,
                sample_interval_seconds=0.1,
            )
            dynamic_sweeps = [item[1] for item in dynamic_predictions]
            dynamic_sweep_blocks_route = (
                dynamic_route_conflict
                and route_intersects_obstacles(
                    remaining_route, dynamic_sweeps,
                    clearance_m=agent_radius,
                    sample_spacing_m=grid_resolution * 0.5,
                )
            )
            nav.dynamic_waiting = dynamic_sweep_blocks_route
            nav.dynamic_evasion_active = bool(
                dynamic_route_conflict and dynamic_predictions
            )
            planning_obstacles = list(live_obstacles)
            if dynamic_sweep_blocks_route:
                planning_obstacles.extend(dynamic_sweeps)
            route_blocked = any(
                not segment_is_clear_with_departure(
                    segment_start, segment_end, planning_obstacles,
                    clearance_m=agent_radius,
                    sample_spacing_m=grid_resolution * 0.5,
                )
                for segment_start, segment_end in zip(
                    remaining_route, remaining_route[1:],
                )
            )
            nav.last_replan_seconds = nav.elapsed_seconds
            nav.current_route_blocked = route_blocked
            if route_blocked:
                try:
                    replanned = plan_grid_route(
                        position, nav.destination, planning_obstacles,
                        grid_resolution_m=grid_resolution,
                        agent_radius_m=agent_radius,
                        clearance_weight=float(state.config.get(
                            "navigation_clearance_weight", 2.0,
                        )),
                        soft_clearance_m=float(state.config.get(
                            "navigation_soft_clearance_m", 0.60,
                        )),
                        start_yaw_radians=_quaternion_yaw(orientation),
                        heading_lead_m=float(state.config.get(
                            "navigation_heading_lead_m", 0.80,
                        )),
                    )
                except ValueError as error:
                    nav.replan_failure_count += 1
                    nav.last_replan_error = str(error)
                    replanned = None
                if replanned is None:
                    nav.state = "Failed"
                    reason = nav.last_replan_error or "no collision-free route found"
                    nav.error = (
                        "live obstacle blocks the kinematic route; stopping "
                        f"instead of writing a colliding root pose: {reason}"
                    )
                    return
                nav.route_points = [
                    np.asarray(point, dtype=float).tolist() for point in replanned
                ]
                route = nav.route_points
                nav.route_index = 1 if len(route) > 1 else 0
                nav.replan_count += 1
                nav.last_replan_error = ""
                nav.current_route_blocked = False
                nav.dynamic_waiting = False
                if nav.route_index >= len(route):
                    nav.state = "Succeeded"
                    return
                target = np.asarray(route[nav.route_index], dtype=float)
                waypoint_radius = float(state.config.get(
                    "physical_navigation_waypoint_radius_m", 0.14,
                ))

        if nav.locomotion is None:
            from moveanyx.backend.isaac.locomotion import ReplayLocomotion
            nav.locomotion = ReplayLocomotion(
                state.config["animation_assets"],
                blend_seconds=float(state.config.get("anim_transition", 0.5)),
                max_yaw_rate=float(state.config.get("turn_rate_degrees_per_second", 180.0)),
            )
            nav.locomotion.remember(np.r_[position, orientation,
                np.asarray(state.robot.get_joint_positions())[state.robot_joint_indices]])
        locomotion = nav.locomotion
        spawn_clip = ArticulationClip.load(next(iter(state.config["animation_assets"].values())))
        turn = locomotion.step(position, orientation, target,
            ground_height=float(state.spawn_position[2] - spawn_clip.qpos[0, 2]),
            dt=self.control_dt)
        if turn is not None:
            self._set_robot_qpos(state, turn.qpos,
                position=turn.qpos[:3], orientation=turn.qpos[3:7])
            if locomotion.stage == "walk" and locomotion.resume_phase is not None:
                nav.phase_distance = locomotion.resume_phase
            return
        # Turn at the route vertex instead of cutting the corner by 14 cm.
        if locomotion.enabled and not final_waypoint:
            waypoint_radius = 0.01
        navigation_step = advance_reference_navigation(
            position,
            _quaternion_yaw(orientation),
            target,
            speed_m_s=nav.speed,
            acceptance_radius_m=waypoint_radius,
            turn_rate_degrees_per_second=float(state.config.get(
                "turn_rate_degrees_per_second", 180.0
            )),
            delta_seconds=self.control_dt,
        )
        if navigation_step.reached:
            nav.route_index += 1
            if nav.route_index >= len(route):
                nav.state = "Succeeded"
        new_position = navigation_step.position

        clip = ArticulationClip.load(state.config["animation_assets"]["walk_forward"])
        root_distance = float(np.linalg.norm((clip.qpos[-1, :2] - clip.qpos[0, :2])))
        nav.phase_distance = advance_walk_phase(
            nav.phase_distance,
            clip_duration_seconds=clip.duration_seconds,
            clip_root_distance_m=root_distance,
            requested_speed_m_s=nav.speed,
            delta_seconds=self.control_dt,
        )
        qpos = clip.sample(nav.phase_distance)
        # Root Z, pitch and roll are part of the authored gait, not navigation
        # displacement. Removing them makes the same joints float or penetrate.
        spawn_clip = ArticulationClip.load(next(iter(state.config["animation_assets"].values())))
        root_pose = clip.navigation_root_pose(
            nav.phase_distance, new_position,
            yaw_radians=navigation_step.yaw_radians,
            ground_height_m=float(state.spawn_position[2] - spawn_clip.qpos[0, 2]),
        )
        self._set_robot_qpos(state, qpos, position=root_pose.translation, orientation=root_pose.orientation)
        locomotion.remember(np.r_[root_pose.translation, root_pose.orientation, qpos[7:]])

    def _apply_velocity_policy(
        self,
        state: RobotState,
        *,
        target: np.ndarray | None = None,
        speed: float = 0.0,
    ) -> None:
        """Run one closed-loop policy inference and issue body joint targets."""
        if state.locomotion_policy is None:
            raise RuntimeError("G1 velocity locomotion policy is not initialized")
        import torch
        from isaacsim.core.utils.types import ArticulationAction

        position, orientation = state.robot.get_world_pose()
        position = np.asarray(position, dtype=np.float64)
        orientation = normalize_wxyz(orientation)
        linear_velocity = np.asarray(
            state.robot.get_linear_velocity(), dtype=np.float64,
        )
        angular_velocity = np.asarray(
            state.robot.get_angular_velocity(), dtype=np.float64,
        )
        local_linear = _rotate_inverse_wxyz(orientation, linear_velocity)
        local_angular = _rotate_inverse_wxyz(orientation, angular_velocity)
        local_gravity = _rotate_inverse_wxyz(
            orientation, np.asarray((0.0, 0.0, -1.0), dtype=np.float64),
        )

        command = np.zeros(3, dtype=np.float32)
        if target is not None:
            delta = np.asarray(target, dtype=np.float64) - position
            planar = float(np.linalg.norm(delta[:2]))
            if planar > 1e-8:
                desired_yaw = atan2(delta[1], delta[0])
                yaw_error = (
                    desired_yaw - _quaternion_yaw(orientation) + np.pi
                ) % (2.0 * np.pi) - np.pi
                enter_turn = radians(float(state.config.get(
                    "velocity_policy_turn_in_place_threshold_degrees", 25.0,
                )))
                resume_walk = radians(float(state.config.get(
                    "velocity_policy_turn_resume_threshold_degrees", 10.0,
                )))
                if (
                    not state.velocity_policy_turning_in_place
                    and abs(yaw_error) >= enter_turn
                ):
                    state.velocity_policy_turning_in_place = True
                elif (
                    state.velocity_policy_turning_in_place
                    and abs(yaw_error) <= resume_walk
                ):
                    state.velocity_policy_turning_in_place = False

                if state.velocity_policy_turning_in_place:
                    state.velocity_policy_command_speed = 0.0
                else:
                    acceleration = float(state.config.get(
                        "velocity_policy_speed_acceleration_m_s2", 0.30,
                    ))
                    state.velocity_policy_command_speed = min(
                        speed,
                        state.velocity_policy_command_speed
                        + acceleration * self.control_dt,
                    )
                    world_velocity = np.asarray(
                        (
                            delta[0] * state.velocity_policy_command_speed / planar,
                            delta[1] * state.velocity_policy_command_speed / planar,
                            0.0,
                        ),
                        dtype=np.float64,
                    )
                    command[:2] = _rotate_inverse_wxyz(
                        orientation, world_velocity,
                    )[:2].astype(np.float32)
                max_yaw_rate = float(state.config.get(
                    "velocity_policy_max_yaw_rate_rad_s", 0.35,
                ))
                command[2] = float(np.clip(
                    2.0 * yaw_error, -max_yaw_rate, max_yaw_rate,
                ))
        else:
            state.velocity_policy_command_speed = 0.0
            state.velocity_policy_turning_in_place = False

        actual = np.asarray(state.robot.get_joint_positions(), dtype=np.float32)
        actual_velocity = np.asarray(
            state.robot.get_joint_velocities(), dtype=np.float32,
        )
        policy_position = state.policy_nominal.copy()
        policy_velocity = np.zeros_like(state.policy_nominal)
        present = state.policy_to_robot_indices >= 0
        policy_position[present] = actual[state.policy_to_robot_indices[present]]
        policy_velocity[present] = actual_velocity[
            state.policy_to_robot_indices[present]
        ]
        observation = np.concatenate((
            local_linear.astype(np.float32),
            local_angular.astype(np.float32),
            local_gravity.astype(np.float32),
            command,
            policy_position - state.policy_nominal,
            policy_velocity,
            state.policy_previous_action,
        )).astype(np.float32)
        with torch.no_grad():
            action = state.locomotion_policy(
                torch.tensor(
                    observation.tolist(), dtype=torch.float32,
                ).unsqueeze(0)
            ).detach().cpu().tolist()[0]
        action = np.asarray(action, dtype=np.float32)
        if not np.isfinite(action).all():
            raise RuntimeError("G1 velocity locomotion policy produced non-finite actions")
        target_policy = (
            state.policy_nominal + state.policy_action_scale * action
        )
        target_robot = state.policy_robot_nominal.copy()
        controlled = state.robot_to_policy_indices >= 0
        target_robot[controlled] = target_policy[
            state.robot_to_policy_indices[controlled]
        ]
        state.robot.get_articulation_controller().apply_action(
            ArticulationAction(joint_positions=target_robot)
        )
        state.desired_qpos = target_robot.copy()
        state.policy_previous_action = action
        state.joint_target_commands += 1

    def _apply_twist2_reference(
        self,
        state: RobotState,
        reference_qpos: np.ndarray | None = None,
        *,
        target: np.ndarray | None = None,
        speed: float = 0.0,
        world_reference_velocity: np.ndarray | None = None,
        in_place_turn: bool = False,
        yaw_rate_override: float | None = None,
    ) -> None:
        """Track one qpos phase using TWIST2 without writing the floating root."""
        if state.twist2_policy is None:
            raise RuntimeError("TWIST2 reference tracker is not initialized")
        from isaacsim.core.utils.types import ArticulationAction

        position, orientation = state.robot.get_world_pose()
        position = np.asarray(position, dtype=np.float64)
        orientation = normalize_wxyz(orientation)
        angular_velocity = np.asarray(
            state.robot.get_angular_velocity(), dtype=np.float64,
        )
        local_angular = _rotate_inverse_wxyz(orientation, angular_velocity)
        local_velocity = np.zeros(2, dtype=np.float32)
        yaw_rate = 0.0
        if target is not None:
            delta = np.asarray(target, dtype=np.float64) - position
            planar = float(np.linalg.norm(delta[:2]))
            if planar > 1e-8:
                world_velocity = (
                    np.asarray(world_reference_velocity, dtype=np.float64)
                    if world_reference_velocity is not None
                    else np.asarray(
                        (delta[0] * speed / planar, delta[1] * speed / planar, 0.0),
                        dtype=np.float64,
                    )
                )
                local_velocity = _rotate_inverse_wxyz(
                    orientation, world_velocity,
                )[:2].astype(np.float32)
                desired_yaw = atan2(delta[1], delta[0])
                yaw_error = (
                    desired_yaw - _quaternion_yaw(orientation) + np.pi
                ) % (2.0 * np.pi) - np.pi
                max_yaw_rate = radians(float(state.config.get(
                    "twist2_max_yaw_rate_degrees_per_second", 60.0,
                )))
                # A forward gait cannot physically realize an arbitrary yaw
                # command at low speed.  Limit curvature so the requested motion
                # remains a walkable arc instead of a near-pivot with large
                # lateral momentum.
                if in_place_turn:
                    max_yaw_rate = min(max_yaw_rate, radians(float(
                        state.config.get(
                            "twist2_in_place_yaw_rate_degrees_per_second", 60.0,
                        )
                    )))
                else:
                    minimum_radius = float(state.config.get(
                        "twist2_min_turning_radius_m", 1.20,
                    ))
                    max_yaw_rate = min(
                        max_yaw_rate,
                        max(radians(4.0), abs(float(speed)) / minimum_radius),
                    )
                heading_gain = float(state.config.get("twist2_heading_gain", 0.8))
                requested_yaw_rate = float(np.clip(
                    heading_gain * yaw_error, -max_yaw_rate, max_yaw_rate,
                ))
                yaw_acceleration = radians(float(state.config.get(
                    "twist2_yaw_acceleration_degrees_per_second2", 120.0,
                )))
                yaw_delta = np.clip(
                    requested_yaw_rate - state.twist2_command_yaw_rate,
                    -yaw_acceleration * self.control_dt,
                    yaw_acceleration * self.control_dt,
                )
                state.twist2_command_yaw_rate += float(yaw_delta)
                yaw_rate = state.twist2_command_yaw_rate
        elif world_reference_velocity is not None:
            local_velocity = _rotate_inverse_wxyz(
                orientation, np.asarray(world_reference_velocity, dtype=np.float64),
            )[:2].astype(np.float32)

        if yaw_rate_override is not None:
            maximum_yaw_rate = radians(float(state.config.get(
                "twist2_max_yaw_rate_degrees_per_second", 60.0,
            )))
            yaw_acceleration = radians(float(state.config.get(
                "twist2_yaw_acceleration_degrees_per_second2", 120.0,
            )))
            max_yaw_delta = yaw_acceleration * self.control_dt
            yaw_rate = float(np.clip(
                np.clip(yaw_rate_override, -maximum_yaw_rate, maximum_yaw_rate),
                state.twist2_command_yaw_rate - max_yaw_delta,
                state.twist2_command_yaw_rate + max_yaw_delta,
            ))
            state.twist2_command_yaw_rate = yaw_rate

        if reference_qpos is None:
            root_height = 0.8
            root_roll_pitch = np.zeros(2, dtype=np.float32)
            reference_joints = TWIST2_DEFAULT_JOINT_POSITION_29
        else:
            root_height = float(reference_qpos[2])
            root_roll_pitch = quaternion_roll_pitch_wxyz(reference_qpos[3:7])
            reference_joints = np.asarray(reference_qpos[7:], dtype=np.float32)
        mimic = build_twist2_mimic_command(
            local_velocity, root_height, root_roll_pitch, yaw_rate,
            reference_joints,
        )
        actual = np.asarray(state.robot.get_joint_positions(), dtype=np.float32)
        actual_velocity = np.asarray(
            state.robot.get_joint_velocities(), dtype=np.float32,
        )
        canonical = actual[state.robot_joint_indices]
        canonical_velocity = actual_velocity[state.robot_joint_indices]
        observation, state.twist2_history = build_twist2_policy_observation(
            mimic, local_angular, orientation, canonical, canonical_velocity,
            state.twist2_last_action, state.twist2_history,
        )
        raw_action = np.clip(state.twist2_policy.infer(observation), -10.0, 10.0)
        target_canonical = (
            TWIST2_DEFAULT_JOINT_POSITION_29
            + float(state.config.get("twist2_action_scale", 0.5)) * raw_action
        )
        if (
            reference_qpos is not None
            and state.config.get(
                "twist2_hoi_output_mode", "full_body_policy",
            ) == "policy_lower_hoi_upper"
        ):
            target_canonical = compose_twist2_policy_lower_hoi_upper(
                target_canonical,
                reference_joints,
                float(state.config.get("twist2_hoi_upper_body_blend", 1.0)),
            )
        target_robot = np.zeros(29, dtype=np.float32)
        target_robot[state.robot_joint_indices] = target_canonical
        state.robot.get_articulation_controller().apply_action(
            ArticulationAction(joint_positions=target_robot)
        )
        state.desired_qpos = target_robot.copy()
        state.twist2_last_action = raw_action.astype(np.float32, copy=True)
        state.twist2_reference_speed = float(np.linalg.norm(local_velocity))
        state.twist2_reference_yaw_rate = yaw_rate
        state.twist2_reference_height = root_height
        state.twist2_action_rms = float(np.sqrt(np.mean(raw_action * raw_action)))
        state.joint_target_commands += 1

    def _control_tick(self) -> None:
        replay_by_robot = {
            replay.robot_state.identifier: replay
            for replay in self.replays.values()
        }
        for state in list(self.humanoids.values()):
            replay = replay_by_robot.get(state.identifier)
            if (
                replay is not None
                and state.config.get("navigation_controller") == "twist2_reference"
                and replay.pending_reference_qpos is not None
            ):
                reference_velocity = (
                    replay.pending_reference_world_velocity.copy()
                    if replay.pending_reference_world_velocity is not None
                    else np.zeros(3, dtype=np.float64)
                )
                yaw_rate = float(replay.pending_reference_yaw_rate)
                if (
                    replay.pending_reference_root_position is not None
                    and replay.reference_route_has_moved
                ):
                    actual_position, actual_orientation = state.robot.get_world_pose()
                    actual_position = np.asarray(actual_position, dtype=np.float64)
                    actual_orientation = normalize_wxyz(actual_orientation)
                    error = (
                        replay.pending_reference_root_position - actual_position
                    )
                    error[2] = 0.0
                    if float(np.linalg.norm(error[:2])) > float(state.config.get(
                        "twist2_reference_position_deadband_m", 0.12,
                    )):
                        reference_velocity += float(state.config.get(
                            "twist2_reference_position_gain", 0.8,
                        )) * error
                    planar_speed = float(np.linalg.norm(reference_velocity[:2]))
                    maximum_speed = float(state.config.get(
                        "twist2_reference_max_speed_m_s", 0.60,
                    ))
                    if planar_speed > maximum_speed:
                        reference_velocity[:2] *= maximum_speed / planar_speed
                    if replay.pending_reference_root_orientation is not None:
                        reference_yaw = _quaternion_yaw(
                            replay.pending_reference_root_orientation
                        )
                        actual_yaw = _quaternion_yaw(actual_orientation)
                        yaw_error = (
                            reference_yaw - actual_yaw + np.pi
                        ) % (2.0 * np.pi) - np.pi
                        yaw_rate += float(state.config.get(
                            "twist2_heading_gain", 0.8,
                        )) * yaw_error
                        maximum_yaw_rate = radians(float(state.config.get(
                            "twist2_max_yaw_rate_degrees_per_second", 60.0,
                        )))
                        yaw_rate = float(np.clip(
                            yaw_rate, -maximum_yaw_rate, maximum_yaw_rate,
                        ))
                self._apply_twist2_reference(
                    state,
                    replay.pending_reference_qpos,
                    world_reference_velocity=reference_velocity,
                    yaw_rate_override=yaw_rate,
                )
            elif state.navigation.state == "Moving":
                self._apply_navigation(state)
            elif state.config.get("navigation_controller") == "velocity_policy":
                self._apply_velocity_policy(state)
            elif state.config.get("navigation_controller") == "twist2_reference":
                if state.scheduler.status().get("state") in {
                    "Waiting", "Playing", "Paused",
                }:
                    self._apply_animation(state)
                else:
                    self._apply_twist2_reference(state)
            else:
                self._apply_animation(state)

    def close(self) -> None:
        self._close_playing_camera_capture()
        for state in self.humanoids.values():
            if state.twist2_policy is not None:
                state.twist2_policy.close()
                state.twist2_policy = None

    def spawn_hoi_nav_replay(self, payload: dict[str, Any]) -> dict[str, Any]:
        replay = ArticulatedHoiNavReplay(payload["replay"])
        object_physics = dict(payload.get("object_physics") or {"mode": "kinematic"})
        mode = str(object_physics.get("mode", "kinematic"))
        policy = replay.manifest.get("task_hand_pose_policy")
        contact_binding = None
        if replay.named_articulation:
            if mode != "kinematic":
                raise NotImplementedError("Named articulation replay currently supports kinematic props")
            if policy in {"ground_contact_position_v1", "object_relative_pose_v2"}:
                contact_binding = replay.manifest.get("articulation_contact")
                if not isinstance(contact_binding, dict):
                    raise ValueError("Named contact adaptation requires an articulation_contact binding")
            elif policy not in (None, "authored_animation_v1"):
                raise NotImplementedError(f"Unsupported named articulation hand pose policy: {policy}")
        if mode not in {
            "kinematic", "dynamic_pd", "dynamic_contact", "dynamic_grasp",
        }:
            raise ValueError(
                "HoiNav object physics mode must be kinematic, dynamic_pd, "
                "dynamic_contact, or dynamic_grasp"
            )
        defaults = {
            "mass_kg": 6.0,
            "position_stiffness_n_m": 900.0,
            "position_damping_n_s_m": 90.0,
            "rotation_stiffness_nm_rad": 120.0,
            "rotation_damping_nm_s_rad": 12.0,
            "max_force_n": 900.0,
            "max_torque_nm": 120.0,
            "max_tracking_error_cm": 35.0,
            "grasp_contact_tolerance_cm": 4.0,
            "grasp_break_force_n": 10000.0,
            "grasp_break_torque_nm": 2000.0,
            "grasp_secondary_break_force_n": 1200.0,
            "grasp_secondary_break_torque_nm": 150.0,
            "grasp_secondary_linear_limit_cm": 4.0,
            "grasp_secondary_angular_limit_degrees": 25.0,
            "grasp_secondary_linear_stiffness_n_m": 2000.0,
            "grasp_secondary_linear_damping_n_s_m": 120.0,
            "grasp_secondary_angular_stiffness_nm_deg": 2.0,
            "grasp_secondary_angular_damping_nm_s_deg": 0.2,
            "grasp_secondary_max_force_n": 300.0,
            "grasp_secondary_max_torque_nm": 50.0,
        }
        object_physics["mode"] = mode
        object_physics["collide_with_humanoid"] = bool(
            object_physics.get("collide_with_humanoid", False)
        )
        object_physics["hand_collision_only"] = bool(
            object_physics.get("hand_collision_only", True)
        )
        object_physics["grasp_secondary_hand_enabled"] = bool(
            object_physics.get("grasp_secondary_hand_enabled", True)
        )
        secondary_mode = str(object_physics.get(
            "grasp_secondary_mode", "fixed",
        ))
        if secondary_mode not in {"fixed", "compliant_d6"}:
            raise ValueError(
                "HoiNav object physics grasp_secondary_mode must be fixed "
                "or compliant_d6"
            )
        object_physics["grasp_secondary_mode"] = secondary_mode
        bilateral_frames = int(object_physics.get(
            "grasp_min_bilateral_frames", 2,
        ))
        if bilateral_frames < 1:
            raise ValueError(
                "HoiNav object physics grasp_min_bilateral_frames must be positive"
            )
        object_physics["grasp_min_bilateral_frames"] = bilateral_frames
        for key, default in defaults.items():
            value = float(object_physics.get(key, default))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"HoiNav object physics {key} must be positive and finite")
            object_physics[key] = value
        identifier = uuid.uuid4().hex
        robot_identifier = "replay_" + identifier
        replay_prim_name = f"Replay_{identifier[:8]}"
        prim_path = f"/World/HoiNav/{replay_prim_name}/G1"
        robot_config = dict(payload.get("humanoid_config") or {})
        if not robot_config:
            robot_config = {
                "robot": "unitree_g1_29dof",
                "usd_path": None,
                "animation_assets": {},
                "execution_mode": "kinematic_replay",
                "navigation_controller": "reference_replay",
                "ground_contact_clearance_cm": 0.0,
                "turn_rate_degrees_per_second": 180.0,
            }
        robot_config["name"] = robot_identifier
        robot_config["replay_joint_names"] = replay.clip.dof_names
        if replay.named_articulation:
            if (not robot_config.get("usd_path")
                    or robot_config.get("execution_mode") not in {"kinematic_replay", "position_target"}
                    or robot_config.get("navigation_controller") != "reference_replay"):
                raise ValueError("Named articulation replay requires a USD and reference joint playback")
            prim_path = f"/World/HoiNav/{replay_prim_name}/Articulation"
        execution_mode = str(robot_config.get(
            "execution_mode", "kinematic_replay",
        ))
        controller = str(robot_config.get(
            "navigation_controller", "reference_replay",
        ))
        if contact_binding is not None and execution_mode != "kinematic_replay":
            raise NotImplementedError("Named contact adaptation requires kinematic joint playback")
        if (replay.manifest.get("hoi_nav_interaction_type") in {"push", "pull", "drag", "shove"}
                and (mode != "kinematic" or execution_mode != "kinematic_replay")):
            raise NotImplementedError("Isaac ground push/pull currently requires kinematic object and humanoid replay")
        if (execution_mode, controller) not in {
            ("kinematic_replay", "reference_replay"),
            ("position_target", "reference_replay"),
            ("position_target", "twist2_reference"),
        }:
            raise ValueError(
                "Isaac HoiNav supports kinematic_replay+reference_replay or "
                "position_target with reference_replay or twist2_reference"
            )
        first = replay.clip.qpos[0]
        if execution_mode == "position_target" and controller == "reference_replay":
            # Direct dynamics starts from the authored qpos itself.  No TWIST,
            # SONIC, policy action, or policy nominal is involved.
            robot_config["position_target_initial_joint_positions"] = (
                np.asarray(first[7:], dtype=np.float32).tolist()
            )
        robot_state = self._create_robot(
            identifier=robot_identifier,
            name=robot_identifier,
            prim_path=prim_path,
            config=robot_config,
            position=np.asarray(first[:3]),
            orientation=np.asarray(first[3:7]),
        )
        replay_state = ReplayState(
            identifier, replay, robot_state, {}, object_physics=object_physics,
        )
        legacy_custom_prop = (not replay.named_articulation and execution_mode == "kinematic_replay"
                              and replay.manifest.get("task_object_mesh") and policy != "authored_animation_v1")
        if contact_binding is not None or legacy_custom_prop:
            try:
                if policy in {"ground_contact_position_v1", "object_relative_pose_v2"}:
                    from moveanyx.backend.isaac.replay.ground_contact import hand_geometry
                    geometry, wrists, paths = hand_geometry(self, replay_state, contact_binding)
                    replay_state.ground_hand_mesh_paths = paths
                    replay_state.ground_hand_wrist_paths = wrists
                if contact_binding is not None and policy == "object_relative_pose_v2":
                    from moveanyx.backend.isaac.replay.named_object_relative import NamedObjectRelativeContact
                    replay_state.arm_adapter = NamedObjectRelativeContact(replay, geometry, contact_binding)
                elif contact_binding is not None:
                    from moveanyx.contact.solvers.grounded import GroundNamedContact
                    replay_state.arm_adapter = GroundNamedContact(replay, geometry, contact_binding)
                elif policy == "object_relative_pose_v2":
                    from moveanyx.robots.g1.object_relative_contact import LegacyObjectRelativeContact
                    replay_state.arm_adapter = LegacyObjectRelativeContact(replay, geometry)
                elif policy == "ground_contact_position_v1":
                    from moveanyx.robots.g1.ground_contact import LegacyGroundContact
                    replay_state.arm_adapter = LegacyGroundContact(replay, geometry)
                else:
                    from moveanyx.robots.g1.kinematics import CustomObjectArmAdapter
                    replay_state.arm_adapter = CustomObjectArmAdapter(replay.manifest)
                if contact_binding is not None and contact_binding.get("foot_support") is not None:
                    from moveanyx.backend.isaac.replay.named_support import RenderedFootSupport
                    replay_state.foot_grounding_enabled = bool(payload.get("foot_grounding_enabled", True))
                    replay_state.foot_support = RenderedFootSupport(self, replay_state, contact_binding["foot_support"])
            except Exception:
                self.destroy_humanoid({"identifier": robot_identifier})
                raise
        if execution_mode == "position_target" and controller == "reference_replay":
            import omni.usd
            from pxr import PhysicsSchemaTools, Usd, UsdUtils

            stage = omni.usd.get_context().get_stage()
            replay_state.direct_root_drive_stage_id = int(
                UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
            )
            replay_state.direct_root_drive_body_id = int(
                PhysicsSchemaTools.sdfPathToInt(
                    robot_state.articulation_prim_path
                )
            )
            replay_state.direct_root_drive_enabled = True
            robot_root = stage.GetPrimAtPath(
                robot_state.prim_path
            )
            masses = []
            for prim in Usd.PrimRange(robot_root, Usd.TraverseInstanceProxies()):
                value = prim.GetAttribute("physics:mass").Get()
                if value is not None and np.isfinite(float(value)):
                    masses.append(float(value))
            replay_state.direct_root_drive_mass_kg = float(sum(masses))
            if replay_state.direct_root_drive_mass_kg <= 0.0:
                replay_state.direct_root_drive_mass_kg = 34.4
            print(
                "[moveanyx.isaac] direct_qpos_root_drive "
                f"body={robot_state.articulation_prim_path} "
                f"mass_kg={replay_state.direct_root_drive_mass_kg:.3f} "
                "policy_solver=none",
                flush=True,
            )
        self._create_replay_objects(replay_state)
        self.replays[identifier] = replay_state
        # The route planner supplies its world placement on the first
        # set-frame call. Do not consume the dynamic object's one permitted
        # initialization teleport using the manifest's comparison offset.
        self._apply_replay_sample(
            replay_state, replay.sample(0), initialize_dynamic=False,
        )
        return {
            "identifier": identifier,
            "frames": replay.frames,
            "fps": replay.fps,
            "representation": replay.representation,
            "object_physics": dict(object_physics),
        }

    def set_hoi_nav_object_appearance(self, payload):
        import omni.usd
        from moveanyx.backend.isaac.object_appearance import apply_appearance
        state = self._replay(payload)
        role = str(payload.get("role", "target_object"))
        if role not in state.object_prims:
            raise KeyError("Unknown replay object role: " + role)
        before = (int(self.world.current_time_step_index), float(self.world.current_time))
        result = apply_appearance(omni.usd.get_context().get_stage(),
            state.object_prims[role].prim_path, payload["appearance"])
        after = (int(self.world.current_time_step_index), float(self.world.current_time))
        if before != after:
            raise RuntimeError("Appearance update advanced the simulation")
        self._last_sensor_render_physics_frame = -1
        result.update(physics_frame=before[0], simulation_time_seconds=before[1], role=role)
        state.collection_appearance_receipt = result
        return result

    def _create_replay_objects(self, state: ReplayState) -> None:
        """Create only the manipulated object parts from the replay manifest."""
        import omni.usd
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        reflection = np.diag((1.0, -1.0, 1.0))
        for mesh_index in state.replay.object_indices:
            description = state.replay.meshes[mesh_index]
            role = str(description.get("role", f"object_{mesh_index}"))
            vertices = np.asarray(description["vertices"], dtype=np.float64)
            vertices = (vertices / 100.0) @ reflection
            triangles = np.asarray(description["triangles"], dtype=np.int64).reshape(-1, 3)
            # hiphi_replay swaps winding when reflecting into UE. Undo both.
            triangles = triangles[:, [0, 2, 1]]
            replay_prim_name = f"Replay_{state.identifier[:8]}"
            path = (
                f"/World/HoiNav/{replay_prim_name}/Objects/"
                f"{_sanitize_prim_name(role)}"
            )
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in vertices])
            mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
            mesh.CreateFaceVertexIndicesAttr(triangles.reshape(-1).tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            color = (0.25, 0.65, 0.95) if role == "target_object" else (0.95, 0.55, 0.2)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            physics_mode = str(state.object_physics.get("mode", "kinematic"))
            dynamic = (
                physics_mode in {
                    "dynamic_pd", "dynamic_contact", "dynamic_grasp",
                }
                and role == "target_object"
            )
            # ``source_object`` is an offset comparison copy from the UE
            # package. It must not become an invisible static obstacle in the
            # Isaac scene.  A kinematic target is only a visual reference: if
            # it had CollisionAPI while being moved by direct USD transforms,
            # PhysX would see a teleporting infinite-mass static collider and
            # spuriously push or trap the dynamically controlled humanoid.
            if role == "source_object" and role != getattr(state.arm_adapter, "object_role", None):
                mesh.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            elif dynamic:
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(
                    mesh.GetPrim()
                ).CreateApproximationAttr().Set("convexHull")
            xform = UsdGeom.Xformable(mesh.GetPrim())
            xform.ClearXformOpOrder()
            translate = xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            orient = xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            rigid_prim = None
            if dynamic:
                rigid_body = UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
                rigid_body.CreateKinematicEnabledAttr().Set(False)
                UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateMassAttr().Set(
                    float(state.object_physics["mass_kg"])
                )
                physx = PhysxSchema.PhysxRigidBodyAPI.Apply(mesh.GetPrim())
                physx.CreateLinearDampingAttr().Set(0.15)
                physx.CreateAngularDampingAttr().Set(0.25)
                physx.CreateSolverPositionIterationCountAttr().Set(16)
                physx.CreateSolverVelocityIterationCountAttr().Set(8)
                collision = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
                collision.CreateContactOffsetAttr().Set(0.01)
                collision.CreateRestOffsetAttr().Set(0.0)
                from isaacsim.core.experimental.prims import RigidPrim

                rigid_prim = RigidPrim(
                    path, masses=[float(state.object_physics["mass_kg"])],
                )
            filtered_humanoid_colliders = 0
            active_hand_colliders = 0
            hand_body_paths: dict[str, str] = {}
            hand_probe_paths: dict[str, list[str]] = {
                "left": [], "right": [],
            }
            if dynamic:
                robot_root = stage.GetPrimAtPath(state.robot_state.prim_path)
                filtered_pairs = UsdPhysics.FilteredPairsAPI.Apply(mesh.GetPrim())
                relation = filtered_pairs.CreateFilteredPairsRel()
                physical_contact_mode = physics_mode in {
                    "dynamic_contact", "dynamic_grasp",
                }
                for prim in Usd.PrimRange(
                    robot_root, Usd.TraverseInstanceProxies(),
                ):
                    path_text = str(prim.GetPath()).lower()
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        if prim.GetName() == "left_hand_palm_link":
                            hand_body_paths["left"] = str(prim.GetPath())
                        elif prim.GetName() == "right_hand_palm_link":
                            hand_body_paths["right"] = str(prim.GetPath())
                        if "left_hand_" in path_text:
                            hand_probe_paths["left"].append(str(prim.GetPath()))
                        elif "right_hand_" in path_text:
                            hand_probe_paths["right"].append(str(prim.GetPath()))
                    if not prim.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    is_hand = (
                        "left_hand_" in path_text or "right_hand_" in path_text
                        or "left_wrist_" in path_text or "right_wrist_" in path_text
                    )
                    should_filter = False
                    if physics_mode == "dynamic_pd":
                        should_filter = not bool(
                            state.object_physics.get("collide_with_humanoid", False)
                        )
                    elif physical_contact_mode and bool(
                        state.object_physics.get("hand_collision_only", True)
                    ):
                        should_filter = not is_hand
                    if should_filter:
                        relation.AddTarget(prim.GetPath())
                        filtered_humanoid_colliders += 1
                    elif is_hand:
                        active_hand_colliders += 1

            replay_object_state = ReplayObjectState(
                role=role, translate_op=translate, orient_op=orient,
                prim_path=path, rigid_prim=rigid_prim, dynamic=dynamic,
                filtered_humanoid_colliders=filtered_humanoid_colliders,
                active_hand_colliders=active_hand_colliders,
                hand_body_paths=hand_body_paths,
                hand_probe_paths={
                    side: tuple(paths) for side, paths in hand_probe_paths.items()
                },
                local_bounds_minimum=vertices.min(axis=0),
                local_bounds_maximum=vertices.max(axis=0),
            )
            if dynamic and state.replay.transforms is not None:
                source_z = np.asarray(
                    state.replay.transforms[:, mesh_index, 2], dtype=np.float64,
                ) / 100.0
                peak = int(np.argmax(source_z))
                lift_threshold = float(source_z[0] + 0.04)
                lift_candidates = np.flatnonzero(source_z[:peak + 1] >= lift_threshold)
                replay_object_state.lift_source_frame = int(
                    lift_candidates[0] if len(lift_candidates) else 0
                )
                release_threshold = float(source_z[-1] + 0.05)
                release_candidates = np.flatnonzero(
                    source_z[peak:] <= release_threshold
                )
                replay_object_state.release_source_frame = int(
                    peak + release_candidates[0]
                    if len(release_candidates) else len(source_z) - 1
                )
            if dynamic and physics_mode in {"dynamic_contact", "dynamic_grasp"}:
                import omni.kit.app

                extension_manager = omni.kit.app.get_app().get_extension_manager()
                extension_manager.set_extension_enabled_immediate(
                    "isaacsim.sensors.experimental.physics", True,
                )
                self.app.update()
                from isaacsim.sensors.experimental.physics import Contact, ContactSensor

                contact_path = path + "/ContactSensor"
                replay_object_state.contact_sensor = ContactSensor(Contact.create(
                    contact_path, min_threshold=0.0, radius=-1.0,
                ))
                replay_object_state.contact_sensor.add_raw_contact_data_to_frame()
            state.object_prims[role] = replay_object_state

    def _replay(self, payload: dict[str, Any]) -> ReplayState:
        identifier = str(payload["identifier"])
        try:
            return self.replays[identifier]
        except KeyError as error:
            raise KeyError(f"unknown Isaac HoiNav replay: {identifier}") from error

    def inspect_hoi_nav_replay_pose(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Read rendered-world link transforms for explicit playback diagnostics.

        This opt-in RPC does not advance time or write the pose. Call after a
        rendered step to compare Fabric transforms with independent reference FK.
        """
        import omni.usd
        from pxr import Usd, UsdPhysics

        state = self._replay(payload)
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath(state.robot_state.prim_path)
        requested = tuple(str(n) for n in payload["link_names"])
        candidates = {}
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.GetName() in requested and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                candidates.setdefault(prim.GetName(), []).append(str(prim.GetPath()))
        links = {}
        for name in requested:
            paths = candidates.get(name, [])
            if len(paths) != 1:
                raise ValueError(f"expected one live link {name!r}, found {paths}")
            position, orientation = self._live_body_pose(paths[0])
            links[name] = {"path": paths[0], "position_m": position.tolist(),
                           "orientation_wxyz": orientation.tolist()}
        return {"source": "isaac_fabric_world_transforms", "links": links}

    def set_hoi_nav_replay_offset(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._replay(payload)
        offset = np.asarray(payload["offset_cm"], dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("replay offset requires three finite centimetres")
        kind = str(payload["kind"])
        if kind not in {"task", "root"}:
            raise ValueError("replay offset kind must be task or root")
        if state.robot_state.config.get("execution_mode") != "kinematic_replay":
            raise NotImplementedError("independent task offsets require kinematic replay")
        setattr(state, f"{kind}_offset_cm", offset.copy())
        return {"kind": kind, "offset_cm": offset.tolist()}

    def set_hoi_nav_replay_frame(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._replay(payload)
        sample = state.replay.sample(float(payload["frame"]))
        return self._apply_replay_sample(state, sample, payload)

    def set_hoi_nav_replay_blend(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._replay(payload)
        sample = state.replay.sample(
            float(payload["frame_a"]), float(payload["frame_b"]),
            float(payload["blend_alpha"]),
        )
        return self._apply_replay_sample(state, sample, payload)

    def _apply_replay_sample(
        self,
        state: ReplayState,
        sample: dict[str, Any],
        placement: dict[str, Any] | None = None,
        *,
        initialize_dynamic: bool = True,
    ) -> dict[str, Any]:
        placement = placement or {}
        reflection = np.diag((1.0, -1.0, 1.0))
        public_location_cm = np.asarray(placement.get("location_cm", (0, 0, 0)), dtype=float)
        offset = (public_location_cm / 100.0) @ reflection
        public_target_offset_cm = np.asarray(state.replay.manifest.get("target_offset_cm", (0, 0, 0)), dtype=float)
        target_offset = (public_target_offset_cm / 100.0) @ reflection
        yaw = np.deg2rad(float(placement.get("yaw_degrees", 0.0)))
        qpos = np.asarray(sample["qpos"], dtype=np.float64)
        support_metrics = None
        state.support_lift_m = 0.
        if (state.foot_support is not None and state.foot_grounding_enabled
                and placement.get("foot_grounding_enabled", True)):
            state.support_lift_m, support_metrics = state.foot_support.correction(
                qpos, offset, target_offset + state.root_offset_cm / 100.0 @ reflection, -yaw)
            qpos = qpos.copy()
            qpos[2] += state.support_lift_m
        arm_metrics = {}
        if state.arm_adapter is not None:
            from scipy.spatial.transform import Rotation
            object_role = getattr(state.arm_adapter, "object_role", "target_object")
            target_object = next(item for item in sample["object_poses"] if item["role"] == object_role)
            object_position, object_orientation = ue_replay_xyzw_pose_to_isaac(target_object["pose"])
            qpos, arm_metrics = state.arm_adapter.adapt(
                qpos, object_position, Rotation.from_quat(object_orientation, scalar_first=True).as_matrix(),
                state.task_offset_cm * np.array((.01, -.01, .01)),
                state.root_offset_cm * np.array((.01, -.01, .01)),
                **({"source_frame":float(sample["sample_a"])*(1-float(sample["blend_alpha"]))+float(sample["sample_b"])*float(sample["blend_alpha"])}
                   if state.replay.manifest.get("task_hand_pose_policy") == "ground_contact_position_v1" else
                   {"source_frame":float(sample["sample_a"]),"source_frame_b":float(sample["sample_b"]),"source_blend_alpha":float(sample["blend_alpha"])}
                   if state.replay.manifest.get("task_hand_pose_policy")=="object_relative_pose_v2" else {}),
            )
        # HoiNav files are reflected into UE coordinates, so public UE yaw is
        # sign-inverted when mapped back to Isaac's right-handed basis.
        placement_rotation = _yaw_quaternion(-yaw)
        position = offset + rotate_vector_wxyz(
            placement_rotation, qpos[:3] + target_offset + (state.root_offset_cm / 100.0) @ reflection,
        )
        orientation = multiply_wxyz(placement_rotation, qpos[3:7])
        route_position = position.copy()
        if "route_location_cm" in placement:
            public_route_position = (
                np.asarray(placement["route_location_cm"], dtype=np.float64)
                / 100.0
            ) @ reflection
            if state.reference_route_origin_position is None:
                state.reference_route_origin_position = position.copy()
                state.reference_route_origin_public_m = public_route_position.copy()
            route_position = state.reference_route_origin_position + (
                public_route_position - state.reference_route_origin_public_m
            )
            route_position[2] = position[2]
        controller = str(state.robot_state.config.get(
            "navigation_controller", "reference_replay",
        ))
        execution_mode = str(state.robot_state.config.get(
            "execution_mode", "kinematic_replay",
        ))
        direct_qpos_pd = (
            execution_mode == "position_target"
            and controller == "reference_replay"
        )
        if direct_qpos_pd:
            previous_orientation = state.previous_reference_root_orientation
            if initialize_dynamic and not state.robot_reference_initialized:
                # One initial placement is permitted.  Every later root pose is
                # a PhysX result; only the 29 joint targets are replayed.
                self._set_robot_root(state.robot_state, position, orientation)
                state.robot_reference_initialized = True
                state.root_write_count_at_execution_start = (
                    state.robot_state.root_write_count
                )
                world_velocity = np.zeros(3, dtype=np.float64)
            else:
                previous_position = state.previous_reference_route_position
                world_velocity = (
                    np.zeros(3, dtype=np.float64)
                    if previous_position is None else
                    (route_position - previous_position)
                    / max(self.control_dt, 1.0e-6)
                )
                world_velocity[2] = 0.0
            reference_angular_velocity = np.zeros(3, dtype=np.float64)
            if previous_orientation is not None:
                delta = multiply_wxyz(
                    orientation, inverse_wxyz(previous_orientation),
                )
                if delta[0] < 0.0:
                    delta = -delta
                vector = delta[1:]
                norm = float(np.linalg.norm(vector))
                if norm >= 1.0e-9:
                    reference_angular_velocity = (
                        vector / norm * (2.0 * atan2(
                            norm, max(float(delta[0]), 1.0e-9),
                        ) / max(self.control_dt, 1.0e-6))
                    )
            state.pending_reference_qpos = qpos.copy()
            state.pending_reference_world_velocity = world_velocity
            state.pending_reference_yaw_rate = 0.0
            state.pending_reference_root_position = route_position.copy()
            state.pending_reference_root_orientation = orientation.copy()
            state.pending_reference_root_angular_velocity = (
                reference_angular_velocity
            )
            state.previous_reference_root_position = position.copy()
            state.previous_reference_root_orientation = orientation.copy()
            state.previous_reference_route_position = route_position.copy()
            self._set_robot_qpos(state.robot_state, qpos)
        elif controller == "twist2_reference":
            if initialize_dynamic:
                if not state.robot_reference_initialized:
                    # Initial world placement is allowed once, before the
                    # physical tracker starts. Subsequent HoiNav frames never
                    # write the floating base.
                    self._set_robot_root(state.robot_state, position, orientation)
                    state.robot_reference_initialized = True
                    state.root_write_count_at_execution_start = (
                        state.robot_state.root_write_count
                    )
                    world_velocity = np.zeros(3, dtype=np.float64)
                    yaw_rate = 0.0
                    state.reference_route_yaw_radians = _quaternion_yaw(orientation)
                else:
                    previous_position = state.previous_reference_route_position
                    world_velocity = (
                        np.zeros(3, dtype=np.float64)
                        if previous_position is None else
                        (route_position - previous_position)
                        / max(self.control_dt, 1.0e-6)
                    )
                    world_velocity[2] = 0.0
                    yaw_rate = 0.0
                    route_speed = float(np.linalg.norm(world_velocity[:2]))
                    if route_speed > 1.0e-3:
                        state.reference_route_has_moved = True
                locomotion_clip = ArticulationClip.load(
                    state.robot_state.config["animation_assets"]["walk_forward"]
                )
                tracker_velocity = world_velocity.copy()
                if state.reference_route_has_moved:
                    actual_position, _ = state.robot_state.robot.get_world_pose()
                    tracking_error = route_position - np.asarray(
                        actual_position, dtype=np.float64,
                    )
                    tracking_error[2] = 0.0
                    if float(np.linalg.norm(tracking_error[:2])) > float(
                        state.robot_state.config.get(
                            "twist2_reference_position_deadband_m", 0.12,
                        )
                    ):
                        tracker_velocity += float(state.robot_state.config.get(
                            "twist2_reference_position_gain", 0.8,
                        )) * tracking_error
                    tracker_speed = float(np.linalg.norm(tracker_velocity[:2]))
                    maximum_speed = float(state.robot_state.config.get(
                        "twist2_reference_max_speed_m_s", 0.60,
                    ))
                    if tracker_speed > maximum_speed:
                        tracker_velocity[:2] *= maximum_speed / tracker_speed
                route_speed = float(np.linalg.norm(tracker_velocity[:2]))
                if route_speed > 5.0e-2:
                    state.reference_route_yaw_radians = atan2(
                        tracker_velocity[1], tracker_velocity[0],
                    )
                locomotion_distance = float(np.linalg.norm(
                    locomotion_clip.qpos[-1, :2]
                    - locomotion_clip.qpos[0, :2]
                ))
                locomotion_native_speed = (
                    locomotion_distance
                    / max(locomotion_clip.duration_seconds, 1.0e-6)
                )
                if initialize_dynamic and state.robot_reference_initialized:
                    phase_scale = (
                        route_speed / max(locomotion_native_speed, 1.0e-6)
                    )
                    state.twist2_locomotion_phase_seconds += (
                        self.control_dt * phase_scale
                    )
                duration = max(locomotion_clip.duration_seconds, 1.0e-6)
                locomotion_phase = state.twist2_locomotion_phase_seconds % duration
                locomotion_qpos = locomotion_clip.sample(locomotion_phase)
                _, target_locomotion_blend = (
                    compose_hoi_locomotion_reference(
                        qpos, locomotion_qpos, route_speed,
                        full_blend_speed_m_s=float(
                            state.robot_state.config.get(
                                "twist2_locomotion_full_blend_speed_m_s", 0.30,
                            )
                        ),
                    )
                )
                maximum_blend_delta = float(
                    state.robot_state.config.get(
                        "twist2_locomotion_blend_rate_per_second", 2.0,
                    )
                ) * self.control_dt
                state.twist2_locomotion_blend += float(np.clip(
                    target_locomotion_blend - state.twist2_locomotion_blend,
                    -maximum_blend_delta, maximum_blend_delta,
                ))
                composed_qpos, locomotion_blend = (
                    compose_hoi_locomotion_reference(
                        qpos, locomotion_qpos, route_speed,
                        full_blend_speed_m_s=float(
                            state.robot_state.config.get(
                                "twist2_locomotion_full_blend_speed_m_s", 0.30,
                            )
                        ),
                        blend_weight=state.twist2_locomotion_blend,
                    )
                )
                state.pending_reference_qpos = composed_qpos
                state.twist2_locomotion_blend = locomotion_blend
                state.twist2_locomotion_native_speed_m_s = locomotion_native_speed
                state.pending_reference_world_velocity = world_velocity
                state.pending_reference_yaw_rate = yaw_rate
                state.pending_reference_root_position = route_position.copy()
                state.pending_reference_root_orientation = _yaw_quaternion(
                    state.reference_route_yaw_radians
                    if state.reference_route_yaw_radians is not None else
                    _quaternion_yaw(orientation)
                )
                state.previous_reference_root_position = position.copy()
                state.previous_reference_root_orientation = orientation.copy()
                state.previous_reference_route_position = route_position.copy()
        else:
            self._set_robot_qpos(
                state.robot_state, qpos,
                position=position, orientation=orientation,
            )
        objects = []
        for item in sample["object_poses"]:
            public_pose = np.asarray(item["pose"], dtype=float).copy()
            public_pose[:3] += public_target_offset_cm + state.task_offset_cm
            object_position, object_orientation = ue_replay_xyzw_pose_to_isaac(public_pose)
            object_position = offset + rotate_vector_wxyz(placement_rotation, object_position)
            object_orientation = multiply_wxyz(placement_rotation, object_orientation)
            object_root_compensation = np.zeros(3, dtype=np.float64)
            if (
                controller == "twist2_reference"
                and state.pending_reference_root_position is not None
                and state.reference_route_has_moved
            ):
                actual_robot_position, _ = state.robot_state.robot.get_world_pose()
                object_root_compensation = (
                    np.asarray(actual_robot_position, dtype=np.float64)
                    - state.pending_reference_root_position
                )
                filter_seconds = 0.35
                filter_alpha = 1.0 - np.exp(-self.control_dt / filter_seconds)
                state.filtered_object_root_compensation += filter_alpha * (
                    object_root_compensation
                    - state.filtered_object_root_compensation
                )
                object_root_compensation = (
                    state.filtered_object_root_compensation.copy()
                )
                object_position = object_position + object_root_compensation
            object_state = state.object_prims.get(str(item["role"]))
            actual_position = object_position
            actual_orientation = object_orientation
            physics_status: dict[str, Any] = {
                "mode": "kinematic", "dynamic_rigid_body": False,
            }
            if object_state is not None:
                actual_position, actual_orientation, physics_status = (
                    self._apply_replay_object_reference(
                        state, object_state, object_position, object_orientation,
                        source_frame=(
                            (1.0 - float(sample.get("blend_alpha", 0.0)))
                            * float(sample.get("sample_a", 0.0))
                            + float(sample.get("blend_alpha", 0.0))
                            * float(sample.get("sample_b", 0.0))
                        ),
                        initialize_dynamic=initialize_dynamic,
                    )
                )
            objects.append({
                "role": item["role"],
                "position_m": actual_position.tolist(),
                "orientation_wxyz": actual_orientation.tolist(),
                # Dense public-world pose for backend-neutral tracing. Keep the
                # native Isaac world pose above for independent diagnostics.
                "pose": np.r_[actual_position * np.array((100., -100., 100.)),
                    actual_orientation[[1, 2, 3, 0]] * np.array((-1., 1., -1., 1.))].tolist(),
                "reference_position_m": object_position.tolist(),
                "reference_orientation_wxyz": object_orientation.tolist(),
                "tracking_error_m": float(np.linalg.norm(
                    actual_position - object_position
                )),
                "g1_root_compensation_m": object_root_compensation.tolist(),
                **physics_status,
            })
        public_target_poses = []
        public_yaw = _yaw_quaternion(yaw)
        for part_index, raw_pose in enumerate(sample.get("target_poses", ())):
            pose = np.asarray(raw_pose, dtype=float).copy()
            position_cm = pose[:3] + public_target_offset_cm + (
                state.task_offset_cm if part_index in state.replay.object_indices
                else state.root_offset_cm
            )
            c, s = cos(yaw), sin(yaw)
            x, y = position_cm[:2]
            pose[:3] = public_location_cm + np.asarray(
                (c * x - s * y, s * x + c * y, position_cm[2]),
            )
            raw_wxyz = pose[[6, 3, 4, 5]]
            placed_wxyz = multiply_wxyz(public_yaw, raw_wxyz)
            pose[3:7] = placed_wxyz[[1, 2, 3, 0]]
            public_target_poses.append(pose.tolist())
        result = dict(sample)
        result.pop("qpos", None)
        result["object_poses"] = objects
        result["target_poses"] = public_target_poses
        result["source_visible"] = False
        result["target_visible"] = True
        result["ground_visible"] = False
        result["visible_part_roles"] = [
            str(item.get("role", "g1"))
            for item in state.replay.meshes
            if item.get("role") != "source_object" or item.get("role") == getattr(state.arm_adapter, "object_role", None)
        ]
        result["representation"] = state.replay.representation
        if state.replay.named_articulation:
            result["rendered_body_embodiment"] = state.replay.manifest.get("embodiment") or state.robot_state.config["robot"]
            if state.arm_adapter is not None:
                result["contact_object_role"] = state.arm_adapter.object_role
        if arm_metrics:
            # Verify the rendered articulation, not just the solver's own FK.
            self._sync_kinematic_transforms()
            if state.replay.named_articulation:
                if support_metrics is not None:
                    if support_metrics["available"]:
                        support_metrics["rendered_sole_gaps_m"] = state.foot_support.rendered_gaps()
                    result["foot_grounding"] = support_metrics
                state.diagnostic_wrist_paths = state.ground_hand_wrist_paths
            elif not state.diagnostic_wrist_paths:
                import omni.usd
                from pxr import Usd, UsdPhysics
                stage = omni.usd.get_context().get_stage()
                root = stage.GetPrimAtPath(state.robot_state.prim_path)
                for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                    for side in ("left", "right"):
                        if prim.GetName() == side + "_wrist_yaw_link" and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                            state.diagnostic_wrist_paths[side] = str(prim.GetPath())
                if set(state.diagnostic_wrist_paths) != {"left", "right"}:
                    raise RuntimeError("custom G1 replay needs both wrist links for contact readback")
            for side, metric in arm_metrics.items():
                wrist_position, wrist_orientation = self._live_body_pose(state.diagnostic_wrist_paths[side])
                if state.replay.named_articulation:
                    actual_point = wrist_position
                    metric["actual_wrist_world_m"] = actual_point.tolist()
                    reference_wrist = multiply_wxyz(placement_rotation, metric["reference_wrist_wxyz"])
                    metric["reference_wrist_world_wxyz"] = reference_wrist.tolist()
                    metric["actual_wrist_world_wxyz"] = wrist_orientation.tolist()
                else:
                    pad_local = (0.1057, -0.0303 if side == "left" else 0.0303, 0.0)
                    actual_point = wrist_position + rotate_vector_wxyz(wrist_orientation, pad_local)
                    metric["actual_palm_world_m"] = actual_point.tolist()
                target = offset + rotate_vector_wxyz(placement_rotation,
                    np.asarray(metric["target_m"]) + target_offset)
                surface = offset + rotate_vector_wxyz(placement_rotation,
                    np.asarray(metric["surface_m"]) + target_offset)
                metric.update(target_world_m=target.tolist(), surface_world_m=surface.tolist(),
                    live_target_error_cm=100.0 * float(np.linalg.norm(actual_point-target)),
                    live_surface_gap_cm=100.0 * float(np.linalg.norm(actual_point-surface)))
            if state.replay.manifest.get("task_hand_pose_policy") in {"ground_contact_position_v1","object_relative_pose_v2"}:
                from moveanyx.backend.isaac.replay.ground_contact import live_hand_audit
                result.update(live_hand_audit(self,state,state.ground_hand_mesh_paths,objects,arm_metrics))
                result["ground_contact_readback"]=arm_metrics
                for side in ("left","right"):
                    result["target_"+side+"_hand_contact_alpha"]=arm_metrics[side]["alpha"]
            result["kinematic_arm_adaptation"] = arm_metrics
            result["kinematic_arm_diagnostic_source"] = (
                "isaac_rendered_hand_mesh_and_bound_wrist" if state.replay.named_articulation
                else "isaac_fabric_wrist_plus_model_palm_pad"
            )
        result["target_navigation_root_offset_actor"] = state.root_offset_cm.tolist()
        result["task_object_offset_actor_cm"] = state.task_offset_cm.tolist()
        actual_root_position, actual_root_orientation = (
            state.robot_state.robot.get_world_pose()
        )
        actual_root_position = np.asarray(actual_root_position, dtype=np.float64)
        actual_root_orientation = normalize_wxyz(actual_root_orientation)
        root_roll_pitch = quaternion_roll_pitch_wxyz(actual_root_orientation)
        result["g1_execution_mode"] = str(state.robot_state.config.get(
            "execution_mode", "kinematic_replay",
        ))
        result["g1_controller"] = controller
        result["g1_policy_solver_used"] = bool(
            controller in {"twist2_reference", "velocity_policy"}
        )
        result["g1_reference_root_position_m"] = (
            state.pending_reference_root_position.tolist()
            if state.pending_reference_root_position is not None else
            position.tolist()
        )
        result["g1_actual_root_position_m"] = actual_root_position.tolist()
        result["actual_root_orientation_wxyz"] = actual_root_orientation.tolist()
        reference_root_position = (
            state.pending_reference_root_position
            if state.pending_reference_root_position is not None else
            position
        )
        result["g1_root_tracking_error_m"] = float(np.linalg.norm(
            actual_root_position - reference_root_position
        ))
        result["g1_root_height_m"] = float(actual_root_position[2])
        actual_root_velocity = np.asarray(
            state.robot_state.robot.get_linear_velocity(), dtype=np.float64,
        )
        result["g1_actual_root_velocity_m_s"] = actual_root_velocity.tolist()
        result["g1_reference_root_velocity_m_s"] = (
            state.pending_reference_world_velocity.tolist()
            if state.pending_reference_world_velocity is not None else
            [0.0, 0.0, 0.0]
        )
        result["g1_reference_yaw_rate_rad_s"] = float(
            state.pending_reference_yaw_rate
        )
        result["g1_root_tilt_degrees"] = float(np.degrees(
            np.linalg.norm(root_roll_pitch)
        ))
        result["g1_actual_root_yaw_degrees"] = float(np.degrees(
            _quaternion_yaw(actual_root_orientation)
        ))
        result["g1_reference_root_yaw_degrees"] = float(np.degrees(
            state.reference_route_yaw_radians
            if state.reference_route_yaw_radians is not None else
            _quaternion_yaw(orientation)
        ))
        # A direct state replay is an animation-fidelity check.  Height and
        # tilt thresholds describe dynamics stability and have no meaning when
        # the authored floating root is written kinematically every frame.
        result["g1_fall_check_applicable"] = execution_mode == "position_target"
        result["g1_fallen"] = bool(
            result["g1_fall_check_applicable"]
            and (
                actual_root_position[2] < float(state.robot_state.config.get(
                    "physical_navigation_fall_height_m", 0.45,
                ))
                or np.linalg.norm(root_roll_pitch) > np.radians(float(
                    state.robot_state.config.get(
                        "physical_navigation_fall_tilt_degrees", 60.0,
                    )
                ))
            )
        )
        actual_joint_positions = np.asarray(
            state.robot_state.robot.get_joint_positions(), dtype=np.float64,
        )
        if state.replay.manifest.get("task_hand_pose_policy") == "authored_animation_v1":
            indices = state.robot_state.robot_joint_indices
            result["authored_pose_fidelity"] = dict(
                kind="named_joint_angles" if state.replay.named_articulation else "g1_joint_angles",
                joint_names=list(state.replay.clip.dof_names),
                expected_joint_radians=list(sample["qpos"][7:]),
                actual_joint_radians=actual_joint_positions[indices].tolist())
        if state.replay.manifest.get("task_hand_pose_policy") in {"ground_contact_position_v1","object_relative_pose_v2"}:
            if state.replay.named_articulation and state.replay.manifest["task_hand_pose_policy"] == "object_relative_pose_v2":
                reference = np.asarray(sample["qpos"])
                actual = reference.copy()
                actual[:3] += rotate_vector_wxyz(inverse_wxyz(placement_rotation), actual_root_position-position)
                actual[3:7] = multiply_wxyz(inverse_wxyz(placement_rotation), actual_root_orientation)
                actual[7:] = actual_joint_positions[state.robot_state.robot_joint_indices]
                pose = state.arm_adapter.pose_audit(reference, actual, state.replay.clip.dof_names)
                pose.update(reference_root_world_m=position.tolist(), actual_root_world_m=actual_root_position.tolist())
                result["ground_contact_pose_audit"] = pose
                result["object_relative_native_contacts"] = state.arm_adapter.calibration
            elif state.replay.named_articulation:
                result["ground_contact_pose_audit"] = dict(
                    kind="named_joint_position_contact", joint_names=list(state.replay.clip.dof_names),
                    adjustable_joint_indices=state.arm_adapter.fk.active.tolist(),
                    reference_positions=list(sample["qpos"][7:]),
                    actual_positions=actual_joint_positions[state.robot_state.robot_joint_indices].tolist())
            else:
                indices = [list(state.robot_state.robot.dof_names).index(name) for name in G1_JOINT_NAMES_29]
                result["ground_contact_pose_audit"]=dict(kind="g1_joint_position_contact",
                    reference_qpos=list(sample["qpos"]),actual_joint_radians=actual_joint_positions[indices].tolist())
        result["grounded_object_interaction"] = state.replay.manifest.get("hoi_nav_interaction_type") in {"push", "pull", "drag", "shove"}
        result["task_hand_pose_policy"] = state.replay.manifest.get("task_hand_pose_policy")
        result["task_object_hand_driven"] = False if state.replay.manifest.get("task_hand_pose_policy") == "authored_animation_v1" else bool(state.arm_adapter)
        target_joint_positions = (
            None if state.robot_state.desired_qpos is None else
            np.asarray(state.robot_state.desired_qpos, dtype=np.float64)
        )
        if (
            target_joint_positions is not None
            and actual_joint_positions.shape == target_joint_positions.shape
            and actual_joint_positions.size > 0
        ):
            joint_error = actual_joint_positions - target_joint_positions
            result["g1_joint_target_rms_error_rad"] = float(
                np.sqrt(np.mean(np.square(joint_error)))
            )
            result["g1_joint_target_max_error_rad"] = float(
                np.max(np.abs(joint_error))
            )
        else:
            result["g1_joint_target_rms_error_rad"] = None
            result["g1_joint_target_max_error_rad"] = None
        result["g1_joint_target_commands"] = int(
            state.robot_state.joint_target_commands
        )
        result["g1_direct_root_drive_enabled"] = bool(
            direct_qpos_pd and state.direct_root_drive_enabled
        )
        result["g1_direct_root_drive_mass_kg"] = float(
            state.direct_root_drive_mass_kg
        )
        result["g1_direct_root_drive_force_n"] = (
            state.direct_root_drive_force_n.tolist()
        )
        result["g1_direct_root_drive_torque_nm"] = (
            state.direct_root_drive_torque_nm.tolist()
        )
        result["g1_direct_root_drive_samples"] = int(
            state.direct_root_drive_samples
        )
        result["g1_twist2_action_rms"] = float(
            state.robot_state.twist2_action_rms
        )
        result["g1_twist2_locomotion_blend"] = float(
            state.twist2_locomotion_blend
        )
        twist2_hoi_output_mode = str(state.robot_state.config.get(
            "twist2_hoi_output_mode", "full_body_policy",
        ))
        result["g1_twist2_hoi_output_mode"] = twist2_hoi_output_mode
        result["g1_twist2_hoi_upper_body_blend"] = (
            float(state.robot_state.config.get(
                "twist2_hoi_upper_body_blend", 1.0,
            ))
            if twist2_hoi_output_mode == "policy_lower_hoi_upper" else 0.0
        )
        result["g1_twist2_locomotion_phase_seconds"] = float(
            state.twist2_locomotion_phase_seconds
        )
        result["g1_twist2_locomotion_native_speed_m_s"] = float(
            state.twist2_locomotion_native_speed_m_s
        )
        result["g1_root_writes_during_replay"] = max(
            0,
            state.robot_state.root_write_count
            - state.root_write_count_at_execution_start,
        )
        result["object_physics"] = dict(state.object_physics)
        result["object_reference_root_compensated"] = bool(
            controller == "twist2_reference"
        )
        result["object_physics_summary"] = {
            role: {
                "dynamic_rigid_body": item.dynamic,
                "max_tracking_error_m": item.max_tracking_error_m,
                "applied_force_samples": item.applied_force_samples,
                "teleport_count": item.teleport_count,
                "filtered_humanoid_colliders": item.filtered_humanoid_colliders,
                "active_hand_colliders": item.active_hand_colliders,
                "left_contact_frames": item.left_contact_frames,
                "right_contact_frames": item.right_contact_frames,
                "bilateral_contact_frames": item.bilateral_contact_frames,
                "grasp_acquired_count": item.grasp_acquired_count,
                "grasp_released_count": item.grasp_released_count,
                "grasp_broken_count": item.grasp_broken_count,
                "grasp_active": item.grasp_active,
                "grasp_secondary_active": item.grasp_secondary_active,
                "grasp_secondary_acquired_count": (
                    item.grasp_secondary_acquired_count
                ),
                "grasp_secondary_released_count": (
                    item.grasp_secondary_released_count
                ),
                "grasp_primary_anchor_body_path": item.grasp_anchor_body_path,
                "grasp_secondary_anchor_body_path": (
                    item.grasp_secondary_anchor_body_path
                ),
                "grasp_acquisition_kind": item.grasp_acquisition_kind,
                "grasp_acquired_source_frame": item.grasp_acquired_source_frame,
                "grasp_released_source_frame": item.grasp_released_source_frame,
                "lift_source_frame": item.lift_source_frame,
                "release_source_frame": item.release_source_frame,
                "grasp_lift_height_cm": (
                    0.0 if item.initial_position_m is None else
                    100.0 * max(
                        0.0,
                        item.maximum_position_z_m - item.initial_position_m[2],
                    )
                ),
            }
            for role, item in state.object_prims.items()
        }
        self._update_replay_sensor_mounts(state, sample, public_location_cm, yaw)
        # An externally applied pose changes the image even when all cameras
        # are fixed and no physics tick has elapsed between captures.
        self._last_sensor_render_physics_frame = -1
        result["camera_mount_sources"] = {
            mount.view: self.sensors[sensor_id].config.get(
                "hoi_nav_mount_source", "unresolved",
            )
            for sensor_id, mount in state.sensor_mounts.items()
        }
        return result

    @staticmethod
    def _surface_distance_to_oriented_bounds(
        point_world: np.ndarray, object_position: np.ndarray,
        object_orientation: np.ndarray, minimum: np.ndarray, maximum: np.ndarray,
    ) -> float:
        local = _rotate_inverse_wxyz(
            object_orientation, np.asarray(point_world, dtype=np.float64)
            - np.asarray(object_position, dtype=np.float64),
        )
        outside = np.maximum(
            np.maximum(np.asarray(minimum) - local, local - np.asarray(maximum)),
            0.0,
        )
        return float(np.linalg.norm(outside))

    @staticmethod
    def _live_body_pose(path: str) -> tuple[np.ndarray, np.ndarray]:
        from isaacsim.core.utils.xforms import get_world_pose

        position, orientation = get_world_pose(path, fabric=True)
        return (
            np.asarray(position, dtype=np.float64),
            normalize_wxyz(np.asarray(orientation, dtype=np.float64)),
        )

    def _sample_replay_object_hand_contacts(
        self, replay: ReplayState, state: ReplayObjectState,
        object_position: np.ndarray, object_orientation: np.ndarray,
    ) -> None:
        frame: dict[str, Any] = {}
        if state.contact_sensor is not None:
            try:
                frame = dict(state.contact_sensor.get_data())
            except Exception as error:
                print(
                    "[moveanyx.isaac] object_contact_sensor_error "
                    f"role={state.role} error={error}", flush=True,
                )
        contacts = tuple(frame.get("contacts", ()))
        raw = {"left": False, "right": False}
        for contact in contacts:
            paths = (
                str(contact.get("body0", "")).lower(),
                str(contact.get("body1", "")).lower(),
            )
            raw["left"] |= any(
                "left_hand_" in path or "left_wrist_" in path for path in paths
            )
            raw["right"] |= any(
                "right_hand_" in path or "right_wrist_" in path for path in paths
            )
        state.left_hand_raw_contact = bool(raw["left"])
        state.right_hand_raw_contact = bool(raw["right"])
        state.contact_force_n = float(frame.get("force", 0.0) or 0.0)
        state.contact_count = int(frame.get("number_of_contacts", len(contacts)) or 0)

        distances = {"left": float("inf"), "right": float("inf")}
        for side in ("left", "right"):
            probe_paths = state.hand_probe_paths.get(side, ())
            if not probe_paths and side in state.hand_body_paths:
                probe_paths = (state.hand_body_paths[side],)
            for body_path in probe_paths:
                try:
                    probe_position, _ = self._live_body_pose(body_path)
                except Exception:
                    continue
                distances[side] = min(
                    distances[side],
                    self._surface_distance_to_oriented_bounds(
                        probe_position, object_position, object_orientation,
                        state.local_bounds_minimum, state.local_bounds_maximum,
                    ),
                )
        state.left_hand_surface_distance_m = float(distances["left"])
        state.right_hand_surface_distance_m = float(distances["right"])
        tolerance = float(
            replay.object_physics["grasp_contact_tolerance_cm"]
        ) / 100.0
        state.left_hand_contact = bool(
            raw["left"] or distances["left"] <= tolerance
        )
        state.right_hand_contact = bool(
            raw["right"] or distances["right"] <= tolerance
        )
        state.left_contact_frames += int(state.left_hand_contact)
        state.right_contact_frames += int(state.right_hand_contact)
        bilateral = state.left_hand_contact and state.right_hand_contact
        state.bilateral_contact_frames += int(bilateral)
        state.bilateral_contact_streak = (
            state.bilateral_contact_streak + 1 if bilateral else 0
        )

    def _acquire_replay_object_grasp(
        self, replay: ReplayState, state: ReplayObjectState,
        object_position: np.ndarray, object_orientation: np.ndarray,
        source_frame: float,
    ) -> None:
        if state.grasp_active or not state.hand_body_paths:
            return
        side = min(
            state.hand_body_paths,
            key=lambda value: (
                state.left_hand_surface_distance_m
                if value == "left" else state.right_hand_surface_distance_m
            ),
        )
        anchor_path = state.hand_body_paths[side]
        anchor_position, anchor_orientation = self._live_body_pose(anchor_path)

        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        replay_root = state.prim_path.split("/Objects/", 1)[0]
        UsdGeom.Scope.Define(stage, replay_root + "/Joints")
        def define_fixed_joint(
            joint_path: str, body_path: str, body_position: np.ndarray,
            body_orientation: np.ndarray, break_force_n: float,
            break_torque_nm: float,
        ) -> None:
            body_relative_position = _rotate_inverse_wxyz(
                body_orientation, object_position - body_position,
            )
            body_relative_orientation = multiply_wxyz(
                inverse_wxyz(body_orientation), object_orientation,
            )
            if stage.GetPrimAtPath(joint_path).IsValid():
                stage.RemovePrim(joint_path)
            joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
            joint.CreateBody0Rel().SetTargets([Sdf.Path(body_path)])
            joint.CreateBody1Rel().SetTargets([Sdf.Path(state.prim_path)])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(
                *map(float, body_relative_position)
            ))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(
                float(body_relative_orientation[0]),
                Gf.Vec3f(*map(float, body_relative_orientation[1:])),
            ))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateCollisionEnabledAttr().Set(False)
            joint.CreateBreakForceAttr().Set(float(break_force_n))
            joint.CreateBreakTorqueAttr().Set(float(break_torque_nm))

        def define_compliant_joint(
            joint_path: str, body_path: str, body_position: np.ndarray,
            body_orientation: np.ndarray,
        ) -> None:
            body_relative_position = _rotate_inverse_wxyz(
                body_orientation, object_position - body_position,
            )
            body_relative_orientation = multiply_wxyz(
                inverse_wxyz(body_orientation), object_orientation,
            )
            if stage.GetPrimAtPath(joint_path).IsValid():
                stage.RemovePrim(joint_path)
            joint = UsdPhysics.Joint.Define(stage, joint_path)
            joint.CreateBody0Rel().SetTargets([Sdf.Path(body_path)])
            joint.CreateBody1Rel().SetTargets([Sdf.Path(state.prim_path)])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(
                *map(float, body_relative_position)
            ))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(
                float(body_relative_orientation[0]),
                Gf.Vec3f(*map(float, body_relative_orientation[1:])),
            ))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateCollisionEnabledAttr().Set(False)
            joint.CreateBreakForceAttr().Set(float(
                replay.object_physics["grasp_secondary_break_force_n"]
            ))
            joint.CreateBreakTorqueAttr().Set(float(
                replay.object_physics["grasp_secondary_break_torque_nm"]
            ))
            prim = joint.GetPrim()
            linear_limit_m = float(
                replay.object_physics["grasp_secondary_linear_limit_cm"]
            ) / 100.0
            angular_limit_deg = float(
                replay.object_physics[
                    "grasp_secondary_angular_limit_degrees"
                ]
            )
            for axis in ("transX", "transY", "transZ"):
                limit = UsdPhysics.LimitAPI.Apply(prim, axis)
                limit.CreateLowAttr().Set(-linear_limit_m)
                limit.CreateHighAttr().Set(linear_limit_m)
                drive = UsdPhysics.DriveAPI.Apply(prim, axis)
                drive.CreateTypeAttr().Set("force")
                drive.CreateTargetPositionAttr().Set(0.0)
                drive.CreateStiffnessAttr().Set(float(
                    replay.object_physics[
                        "grasp_secondary_linear_stiffness_n_m"
                    ]
                ))
                drive.CreateDampingAttr().Set(float(
                    replay.object_physics[
                        "grasp_secondary_linear_damping_n_s_m"
                    ]
                ))
                drive.CreateMaxForceAttr().Set(float(
                    replay.object_physics["grasp_secondary_max_force_n"]
                ))
            for axis in ("rotX", "rotY", "rotZ"):
                limit = UsdPhysics.LimitAPI.Apply(prim, axis)
                limit.CreateLowAttr().Set(-angular_limit_deg)
                limit.CreateHighAttr().Set(angular_limit_deg)
                drive = UsdPhysics.DriveAPI.Apply(prim, axis)
                drive.CreateTypeAttr().Set("force")
                drive.CreateTargetPositionAttr().Set(0.0)
                drive.CreateStiffnessAttr().Set(float(
                    replay.object_physics[
                        "grasp_secondary_angular_stiffness_nm_deg"
                    ]
                ))
                drive.CreateDampingAttr().Set(float(
                    replay.object_physics[
                        "grasp_secondary_angular_damping_nm_s_deg"
                    ]
                ))
                drive.CreateMaxForceAttr().Set(float(
                    replay.object_physics["grasp_secondary_max_torque_nm"]
                ))

        joint_path = replay_root + "/Joints/target_object_grasp_primary"
        define_fixed_joint(
            joint_path, anchor_path, anchor_position, anchor_orientation,
            float(replay.object_physics["grasp_break_force_n"]),
            float(replay.object_physics["grasp_break_torque_nm"]),
        )
        state.grasp_joint_path = joint_path
        state.grasp_anchor_body_path = anchor_path
        state.grasp_active = True
        state.grasp_acquired_count += 1
        secondary_side = "left" if side == "right" else "right"
        if bool(replay.object_physics.get(
            "grasp_secondary_hand_enabled", True,
        )) and secondary_side in state.hand_body_paths:
            secondary_anchor_path = state.hand_body_paths[secondary_side]
            secondary_position, secondary_orientation = self._live_body_pose(
                secondary_anchor_path
            )
            secondary_joint_path = (
                replay_root + "/Joints/target_object_grasp_secondary"
            )
            if replay.object_physics.get(
                "grasp_secondary_mode", "fixed",
            ) == "compliant_d6":
                define_compliant_joint(
                    secondary_joint_path, secondary_anchor_path,
                    secondary_position, secondary_orientation,
                )
            else:
                define_fixed_joint(
                    secondary_joint_path, secondary_anchor_path,
                    secondary_position, secondary_orientation,
                    float(replay.object_physics[
                        "grasp_secondary_break_force_n"
                    ]),
                    float(replay.object_physics[
                        "grasp_secondary_break_torque_nm"
                    ]),
                )
            state.grasp_secondary_joint_path = secondary_joint_path
            state.grasp_secondary_anchor_body_path = secondary_anchor_path
            state.grasp_secondary_active = True
            state.grasp_secondary_acquired_count += 1
        state.grasp_acquired_source_frame = float(source_frame)
        state.grasp_acquisition_kind = (
            "bilateral_raw_contact"
            if state.left_hand_raw_contact and state.right_hand_raw_contact
            else "bilateral_contact_with_surface_tolerance"
        )
        print(
            "[moveanyx.isaac] physical_grasp_acquired "
            f"source_frame={source_frame:.2f} anchor={anchor_path} "
            f"secondary_anchor={state.grasp_secondary_anchor_body_path or 'none'} "
            f"kind={state.grasp_acquisition_kind}", flush=True,
        )

    def _release_replay_object_grasp(
        self, state: ReplayObjectState, source_frame: float,
    ) -> None:
        if not state.grasp_active:
            return
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if state.grasp_joint_path and stage.GetPrimAtPath(
            state.grasp_joint_path
        ).IsValid():
            stage.RemovePrim(state.grasp_joint_path)
        if state.grasp_secondary_joint_path and stage.GetPrimAtPath(
            state.grasp_secondary_joint_path
        ).IsValid():
            stage.RemovePrim(state.grasp_secondary_joint_path)
        state.grasp_active = False
        if state.grasp_secondary_active:
            state.grasp_secondary_released_count += 1
        state.grasp_secondary_active = False
        state.grasp_released_count += 1
        state.grasp_released_source_frame = float(source_frame)
        print(
            "[moveanyx.isaac] physical_grasp_released "
            f"source_frame={source_frame:.2f}", flush=True,
        )

    def _update_replay_object_physical_grasp(
        self, replay: ReplayState, state: ReplayObjectState,
        object_position: np.ndarray, object_orientation: np.ndarray,
        source_frame: float,
    ) -> None:
        self._sample_replay_object_hand_contacts(
            replay, state, object_position, object_orientation,
        )
        if state.initial_position_m is None:
            state.initial_position_m = object_position.copy()
        state.maximum_position_z_m = max(
            state.maximum_position_z_m, float(object_position[2]),
        )
        if source_frame >= float(state.release_source_frame):
            self._release_replay_object_grasp(state, source_frame)
            return
        if replay.object_physics.get("mode") != "dynamic_grasp":
            return
        acquisition_armed = source_frame >= max(
            0.0, float(state.lift_source_frame) - 8.0,
        )
        if (
            acquisition_armed
            and not state.grasp_active
            and state.grasp_acquired_count == 0
            and state.bilateral_contact_streak >= int(
                replay.object_physics["grasp_min_bilateral_frames"]
            )
        ):
            self._acquire_replay_object_grasp(
                replay, state, object_position, object_orientation, source_frame,
            )

    @staticmethod
    def _physical_grasp_status(
        mode: str, state: ReplayObjectState,
    ) -> dict[str, Any]:
        lift_m = (
            0.0 if state.initial_position_m is None else
            max(0.0, state.maximum_position_z_m - state.initial_position_m[2])
        )
        return {
            "mode": mode,
            "dynamic_rigid_body": True,
            "initial_placement": False,
            "linear_velocity_m_s": [],
            "angular_velocity_rad_s": [],
            "force_n": [0.0, 0.0, 0.0],
            "torque_nm": [0.0, 0.0, 0.0],
            "reference_drive_enabled": False,
            "gravity_enabled": True,
            "left_hand_contact": state.left_hand_contact,
            "right_hand_contact": state.right_hand_contact,
            "left_hand_raw_contact": state.left_hand_raw_contact,
            "right_hand_raw_contact": state.right_hand_raw_contact,
            "left_hand_surface_distance_cm": (
                100.0 * state.left_hand_surface_distance_m
            ),
            "right_hand_surface_distance_cm": (
                100.0 * state.right_hand_surface_distance_m
            ),
            "contact_force_n": state.contact_force_n,
            "contact_count": state.contact_count,
            "grasp_active": state.grasp_active,
            "grasp_secondary_active": state.grasp_secondary_active,
            "grasp_primary_anchor_body_path": state.grasp_anchor_body_path,
            "grasp_secondary_anchor_body_path": (
                state.grasp_secondary_anchor_body_path
            ),
            "grasp_acquisition_kind": state.grasp_acquisition_kind,
            "grasp_lift_height_cm": 100.0 * lift_m,
        }

    def _apply_replay_object_reference(
        self, replay: ReplayState, state: ReplayObjectState,
        reference_position: np.ndarray, reference_orientation: np.ndarray,
        *, source_frame: float = 0.0, initialize_dynamic: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Apply one HOI object reference without per-frame rigid-body teleporting."""
        from pxr import Gf

        if not state.dynamic or state.rigid_prim is None:
            state.translate_op.Set(Gf.Vec3d(*map(float, reference_position)))
            state.orient_op.Set(Gf.Quatd(
                float(reference_orientation[0]),
                Gf.Vec3d(*map(float, reference_orientation[1:])),
            ))
            state.reference_position = reference_position.copy()
            state.reference_orientation = reference_orientation.copy()
            state.reference_linear_velocity = np.zeros(3, dtype=np.float64)
            state.reference_angular_velocity = np.zeros(3, dtype=np.float64)
            return reference_position, reference_orientation, {
                "mode": "kinematic", "dynamic_rigid_body": False,
            }

        prim = state.rigid_prim
        mode = str(replay.object_physics.get("mode", "dynamic_pd"))
        if not state.initialized and not initialize_dynamic:
            # Author a preview pose but leave the PhysX handle uninitialized.
            # The first route-positioned frame below sets the authoritative
            # pose and zero velocities exactly once.
            state.translate_op.Set(Gf.Vec3d(*map(float, reference_position)))
            state.orient_op.Set(Gf.Quatd(
                float(reference_orientation[0]),
                Gf.Vec3d(*map(float, reference_orientation[1:])),
            ))
            state.reference_position = reference_position.copy()
            state.reference_orientation = reference_orientation.copy()
            state.reference_linear_velocity = np.zeros(3, dtype=np.float64)
            state.reference_angular_velocity = np.zeros(3, dtype=np.float64)
            return reference_position, reference_orientation, {
                "mode": mode, "dynamic_rigid_body": True,
                "initial_placement": False, "initialization_deferred": True,
                "force_n": [0.0, 0.0, 0.0],
                "torque_nm": [0.0, 0.0, 0.0],
            }
        if not state.initialized:
            # PhysX initializes its rigid-body buffers from the authored USD
            # transform on the first simulation step. Keep that source of
            # truth in sync with the authoritative route placement as well as
            # writing the live RigidPrim pose.
            state.translate_op.Set(Gf.Vec3d(*map(float, reference_position)))
            state.orient_op.Set(Gf.Quatd(
                float(reference_orientation[0]),
                Gf.Vec3d(*map(float, reference_orientation[1:])),
            ))
            prim.set_world_poses(
                positions=reference_position.reshape(1, 3).astype(np.float32),
                orientations=reference_orientation.reshape(1, 4).astype(np.float32),
            )
            prim.set_velocities(
                linear_velocities=np.zeros((1, 3), dtype=np.float32),
                angular_velocities=np.zeros((1, 3), dtype=np.float32),
            )
            state.initialized = True
            state.teleport_count = 1
            state.reference_position = reference_position.copy()
            state.reference_orientation = reference_orientation.copy()
            state.reference_linear_velocity = np.zeros(3, dtype=np.float64)
            state.reference_angular_velocity = np.zeros(3, dtype=np.float64)
            state.initial_position_m = reference_position.copy()
            state.maximum_position_z_m = float(reference_position[2])
            return reference_position, reference_orientation, {
                "mode": mode, "dynamic_rigid_body": True,
                "initial_placement": True, "force_n": [0.0, 0.0, 0.0],
                "torque_nm": [0.0, 0.0, 0.0],
                "reference_drive_enabled": mode == "dynamic_pd",
                "gravity_enabled": True,
                "left_hand_contact": False,
                "right_hand_contact": False,
                "grasp_active": False,
                "grasp_lift_height_cm": 0.0,
            }

        positions, orientations = prim.get_world_poses()
        linear, angular = prim.get_velocities()
        arrays = []
        for value in (positions, orientations, linear, angular):
            if hasattr(value, "numpy"):
                value = value.numpy()
            arrays.append(np.asarray(value, dtype=np.float64))
        actual_position = arrays[0].reshape(-1, 3)[0]
        actual_orientation = normalize_wxyz(arrays[1].reshape(-1, 4)[0])
        actual_linear = arrays[2].reshape(-1, 3)[0]
        actual_angular = arrays[3].reshape(-1, 3)[0]
        if mode in {"dynamic_contact", "dynamic_grasp"}:
            self._update_replay_object_physical_grasp(
                replay, state, actual_position, actual_orientation, source_frame,
            )
            state.reference_position = reference_position.copy()
            state.reference_orientation = reference_orientation.copy()
            state.reference_linear_velocity = np.zeros(3, dtype=np.float64)
            state.reference_angular_velocity = np.zeros(3, dtype=np.float64)
            tracking_error = float(np.linalg.norm(
                reference_position - actual_position
            ))
            state.max_tracking_error_m = max(
                state.max_tracking_error_m, tracking_error,
            )
            status = self._physical_grasp_status(mode, state)
            status["linear_velocity_m_s"] = actual_linear.tolist()
            status["angular_velocity_rad_s"] = actual_angular.tolist()
            return actual_position, actual_orientation, status
        dt = max(float(self.control_dt), 1.0e-6)
        previous_position = (
            reference_position if state.reference_position is None
            else state.reference_position
        )
        reference_linear = (reference_position - previous_position) / dt
        position_error = reference_position - actual_position

        previous_orientation = (
            reference_orientation if state.reference_orientation is None
            else state.reference_orientation
        )
        reference_delta = multiply_wxyz(
            reference_orientation, inverse_wxyz(previous_orientation),
        )
        if reference_delta[0] < 0.0:
            reference_delta = -reference_delta
        reference_vector = reference_delta[1:]
        reference_norm = float(np.linalg.norm(reference_vector))
        reference_angular = (
            np.zeros(3, dtype=np.float64)
            if reference_norm < 1.0e-9 else
            reference_vector / reference_norm
            * (2.0 * atan2(reference_norm, max(reference_delta[0], 1.0e-9)) / dt)
        )

        orientation_delta = multiply_wxyz(
            reference_orientation, inverse_wxyz(actual_orientation),
        )
        if orientation_delta[0] < 0.0:
            orientation_delta = -orientation_delta
        orientation_vector = orientation_delta[1:]
        orientation_norm = float(np.linalg.norm(orientation_vector))
        rotation_error = (
            np.zeros(3, dtype=np.float64)
            if orientation_norm < 1.0e-9 else
            orientation_vector / orientation_norm
            * (2.0 * atan2(orientation_norm, max(orientation_delta[0], 1.0e-9)))
        )

        config = replay.object_physics
        mass = float(config["mass_kg"])
        force = (
            float(config["position_stiffness_n_m"]) * position_error
            + float(config["position_damping_n_s_m"])
            * (reference_linear - actual_linear)
            + np.asarray((0.0, 0.0, mass * 9.81), dtype=np.float64)
        )
        torque = (
            float(config["rotation_stiffness_nm_rad"]) * rotation_error
            + float(config["rotation_damping_nm_s_rad"])
            * (reference_angular - actual_angular)
        )

        def limited(value: np.ndarray, maximum: float) -> np.ndarray:
            norm = float(np.linalg.norm(value))
            return value if norm <= maximum else value * (maximum / norm)

        force = limited(force, float(config["max_force_n"]))
        torque = limited(torque, float(config["max_torque_nm"]))
        state.pending_force_n = force.copy()
        state.pending_torque_nm = torque.copy()
        prim.apply_forces_and_torques_at_pos(
            forces=force.reshape(1, 3).astype(np.float32),
            torques=torque.reshape(1, 3).astype(np.float32),
        )
        state.reference_position = reference_position.copy()
        state.reference_orientation = reference_orientation.copy()
        state.reference_linear_velocity = reference_linear.copy()
        state.reference_angular_velocity = reference_angular.copy()
        tracking_error = float(np.linalg.norm(position_error))
        state.max_tracking_error_m = max(state.max_tracking_error_m, tracking_error)
        state.applied_force_samples += 1
        return actual_position, actual_orientation, {
            "mode": "dynamic_pd", "dynamic_rigid_body": True,
            "initial_placement": False,
            "linear_velocity_m_s": actual_linear.tolist(),
            "angular_velocity_rad_s": actual_angular.tolist(),
            "force_n": force.tolist(), "torque_nm": torque.tolist(),
        }

    def destroy_hoi_nav_replay(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = self._replay(payload)
        self.replays.pop(state.identifier, None)
        self.destroy_humanoid({"identifier": state.robot_state.identifier})
        return {"destroyed": True}

    def attach_hoi_nav_replay_sensor(self, payload: dict[str, Any]) -> dict[str, Any]:
        replay = self._replay(payload)
        sensor_id = str(payload["sensor"])
        if sensor_id not in self.sensors:
            raise KeyError(f"unknown Isaac sensor: {sensor_id}")
        view = str(payload["view"])
        if view not in {"first_person", "third_person"}:
            raise ValueError("HoiNav camera view must be first_person or third_person")
        from moveanyx.replay.tracks import paired_replay_embodiments, replay_camera_channel
        package = replay.replay
        if package.named_articulation:
            owner = payload.get("embodiment") or package.manifest.get("embodiment")
        else:
            owner = paired_replay_embodiments(package.manifest)[1]
        channel = replay_camera_channel(package.camera_mount_names, owner, view)
        if package.named_articulation and (channel is None or package.camera_mounts is None):
            raise ValueError(f"Replay package has no recorded {view} camera track for {owner}")
        self._clear_sensor_mount(sensor_id)
        replay.sensor_mounts[sensor_id] = ReplayCameraMount(view, channel, dict(payload.get("pose") or {}))
        return {"attached": True, "view": view}

    def _update_replay_sensor_mounts(
        self,
        replay: ReplayState,
        sample: dict[str, Any],
        public_location_cm: np.ndarray,
        public_yaw_radians: float,
    ) -> None:
        for sensor_id, mount in replay.sensor_mounts.items():
            relative = mount.offset
            physical_tracker = (
                replay.robot_state.config.get("execution_mode")
                == "position_target"
            )
            raw = sample.get("camera_mounts", {}).get(mount.channel)
            if raw is None and replay.replay.named_articulation:
                raise ValueError(f"Replay sample is missing its bound camera track {mount.channel!r}")
            if raw is not None and physical_tracker:
                # Both sampled poses are in the recording's coordinates. Remove
                # its root before applying the measured PhysX root at render time.
                camera_p, camera_q = ue_replay_xyzw_pose_to_isaac(raw)
                root = np.asarray(sample["qpos"], dtype=np.float64)
                offset_cm = np.asarray(replay.replay.manifest.get("target_offset_cm", (0., 0., 0.)))
                root_p = root[:3] + offset_cm * np.array((.01, -.01, .01))
                position = _rotate_inverse_wxyz(root[3:7], camera_p - root_p)
                orientation = multiply_wxyz(inverse_wxyz(root[3:7]), camera_q)
                mount_source = "replay_mount_on_tracked_root"
            elif raw is not None:
                public_pose = np.asarray(raw, dtype=np.float64).copy()
                public_pose[:3] += replay.root_offset_cm
                if mount.view == "first_person":
                    public_pose[2] += replay.support_lift_m * 100.
                x, y = public_pose[:2]
                c, s = cos(public_yaw_radians), sin(public_yaw_radians)
                public_pose[:3] = public_location_cm + np.asarray((
                    c * x - s * y, s * x + c * y, public_pose[2],
                ))
                yaw_wxyz = _yaw_quaternion(public_yaw_radians)
                mount_wxyz = multiply_wxyz(yaw_wxyz, public_pose[[6, 3, 4, 5]])
                public_pose[3:7] = mount_wxyz[[1, 2, 3, 0]]
                position, orientation = ue_replay_xyzw_pose_to_isaac(public_pose)
                mount_source = "authoritative_replay"
            else:
                position, orientation = self._fallback_g1_camera_pose(
                    replay.robot_state, mount.view,
                )
                mount_source = "g1_root_fallback"
            relative_position = np.asarray((
                float(relative.get("location_cm", (0, 0, 0))[0]),
                -float(relative.get("location_cm", (0, 0, 0))[1]),
                float(relative.get("location_cm", (0, 0, 0))[2]),
            )) / 100.0
            rotation_degrees = relative.get("rotation_degrees", (0, 0, 0))
            relative_public = unreal_camera_rotator_to_wxyz({
                "Pitch": float(rotation_degrees[0]),
                "Yaw": float(rotation_degrees[1]),
                "Roll": float(rotation_degrees[2]),
            })
            _, relative_orientation = ue_replay_xyzw_pose_to_isaac((
                0, 0, 0, relative_public[1], relative_public[2],
                relative_public[3], relative_public[0],
            ))
            sensor = self.sensors[sensor_id]
            sensor_p = position + rotate_vector_wxyz(orientation, relative_position)
            sensor_q = multiply_wxyz(orientation, relative_orientation)
            if raw is not None and physical_tracker:
                mount.pose_in_root = sensor_p, sensor_q
            else:
                mount.pose_in_root = None
                sensor.set_world_pose(sensor_p, sensor_q)
            sensor.config["hoi_nav_mount_source"] = mount_source
        if replay.sensor_mounts:
            self._refresh_tracked_replay_cameras(replay)
            self._last_sensor_render_physics_frame = -1

    def _refresh_tracked_replay_cameras(self, replay: ReplayState) -> None:
        root_pose = None
        for sensor_id, mount in replay.sensor_mounts.items():
            if mount.pose_in_root is None:
                continue
            if root_pose is None:
                root_pose = self._control_pose(replay.robot_state)
            root_p, root_q = root_pose
            local_p, local_q = mount.pose_in_root
            self.sensors[sensor_id].set_world_pose(
                root_p + rotate_vector_wxyz(root_q, local_p),
                multiply_wxyz(root_q, local_q),
            )

    @staticmethod
    def _fallback_g1_camera_pose(
        state: RobotState, view: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Derive stable camera poses for old replays without mount tracks."""
        root_position, root_orientation = IsaacRuntime._control_pose(state)
        if view == "first_person":
            position = root_position + rotate_vector_wxyz(
                root_orientation, (0.10, 0.0, 0.68),
            )
            target = position + rotate_vector_wxyz(
                root_orientation, (0.8, 0.0, -0.55),
            )
        else:
            position = root_position + rotate_vector_wxyz(
                root_orientation, (-2.5, -1.5, 1.45),
            )
            target = root_position + rotate_vector_wxyz(
                root_orientation, (0.0, 0.0, 0.45),
            )
        direction = target - position
        horizontal = float(np.linalg.norm(direction[:2]))
        orientation = unreal_rotator_to_wxyz({
            "Pitch": float(-np.degrees(atan2(direction[2], horizontal))),
            "Yaw": float(np.degrees(atan2(direction[1], direction[0]))),
            "Roll": 0.0,
        })
        return np.asarray(position, dtype=np.float64), np.asarray(orientation, dtype=np.float64)

    def collection_scene_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        from moveanyx.backend.isaac.replay.collection_runtime import scene_snapshot
        return scene_snapshot(self, payload)

    def collection_capture_receipts(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {s.config["name"]: list(s.capture_receipts) for s in self.sensors.values()}

    def collection_replay_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        from moveanyx.backend.isaac.replay.collection_runtime import replay_snapshot
        return replay_snapshot(self, payload)

    def dispatch(self, command: str, payload: dict[str, Any]) -> dict[str, Any]:
        handled, result = self.mesh_runtime.dispatch(command, payload)
        if handled:
            return result
        handler = getattr(self, command, None)
        if handler is None or command.startswith("_"):
            raise KeyError(f"unknown Isaac command: {command}")
        result = handler(payload)
        return result if isinstance(result, dict) else {}


def _response(request_id: int, *, result: dict[str, Any] | None = None,
              error: BaseException | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {
        "protocol": PROTOCOL_NAME,
        "version": PROTOCOL_VERSION,
        "id": request_id,
        "ok": error is None,
    }
    if error is None:
        value["result"] = result or {}
    else:
        value["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    return value


def main() -> int:
    args = _arguments()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    isaac_root = Path(config["isaac_root"]).resolve()
    try:
        from isaacsim import SimulationApp

        extension_args = [
            argument
            for directory in ("extsDeprecated", "extsInternal")
            if (isaac_root / directory).is_dir()
            for argument in ("--ext-folder", str(isaac_root / directory))
        ]
        app_config = {
            "headless": bool(config.get("headless", True)),
            # Headless cameras still need an RTX renderer. "Minimal" is valid
            # for physics-only jobs but produces no reliable Replicator RGB.
            "renderer": "RaytracedLighting",
            "active_gpu": 0,
            "physics_gpu": 0,
            # Replicator render products receive NEW_FRAME events through the
            # rendering loop even when no OS window is shown.
            "disable_viewport_updates": False,
            "multi_gpu": False,
            "extra_args": [
                *extension_args,
                "--/app/settings/fabricDefaultStageFrameHistoryCount=3",
            ],
        }
        experience = config.get("experience")
        app = SimulationApp(app_config, experience=experience or "")
    except Exception:
        traceback.print_exc()
        return 2

    print("[moveanyx.isaac] simulation_app_ready", flush=True)

    # Isaac's bundled NumPy and Python extension paths become available only
    # after SimulationApp initializes Kit.  Import all numeric/runtime modules
    # here, never at file import time.
    global np, AnimationScheduler, ArticulationClip, G1_JOINT_NAMES_29
    global articulation_joint_indices
    global inverse_wxyz, multiply_wxyz, normalize_wxyz, rotate_vector_wxyz
    global ue_replay_xyzw_pose_to_isaac, unreal_camera_rotator_to_wxyz
    global unreal_rotator_to_wxyz
    global wxyz_to_unreal_rotator, ArticulatedHoiNavReplay
    global PROTOCOL_NAME, PROTOCOL_VERSION, receive_message, send_message, validate_envelope
    print("[moveanyx.isaac] importing_runtime_modules", flush=True)
    import numpy as np
    from moveanyx.backend.isaac.animation import AnimationScheduler
    from moveanyx.motion.articulation import ArticulationClip, articulation_joint_indices
    from moveanyx.robots.g1 import G1_JOINT_NAMES_29
    from moveanyx.backend.isaac.conversion import (
        inverse_wxyz, multiply_wxyz, normalize_wxyz, rotate_vector_wxyz,
        ue_replay_xyzw_pose_to_isaac, unreal_camera_rotator_to_wxyz,
        unreal_rotator_to_wxyz,
        wxyz_to_unreal_rotator,
    )
    from moveanyx.replay.tracks import ArticulatedHoiNavReplay
    global AxisAlignedObstacle, ConvexPolygonObstacle, is_ground_slab_obstacle
    global advance_reference_navigation, advance_walk_phase, plan_grid_route
    global distance_to_segment_xy, obstacle_bounds_distance_xy
    global safe_speed_for_clearance
    global route_lookahead_point, segment_is_clear
    global segment_is_clear_with_departure
    global route_intersects_obstacles, moving_obstacle_conflicts_with_route
    global predict_swept_obstacle
    global TWIST2_DEFAULT_JOINT_POSITION_29, build_twist2_mimic_command
    global build_twist2_policy_observation, quaternion_roll_pitch_wxyz
    global compose_hoi_locomotion_reference
    global compose_twist2_policy_lower_hoi_upper
    from moveanyx.backend.isaac.navigation import (
        AxisAlignedObstacle, ConvexPolygonObstacle, advance_reference_navigation,
        is_ground_slab_obstacle,
        advance_walk_phase, distance_to_segment_xy, plan_grid_route,
        obstacle_bounds_distance_xy, safe_speed_for_clearance,
        predict_swept_obstacle,
        route_lookahead_point, segment_is_clear,
        segment_is_clear_with_departure, route_intersects_obstacles,
        moving_obstacle_conflicts_with_route,
    )
    from moveanyx.backend.isaac.twist2 import (
        TWIST2_DEFAULT_JOINT_POSITION_29, build_twist2_mimic_command,
        build_twist2_policy_observation, compose_hoi_locomotion_reference,
        compose_twist2_policy_lower_hoi_upper,
        quaternion_roll_pitch_wxyz,
    )
    from moveanyx.backend.isaac.protocol import (
        PROTOCOL_NAME, PROTOCOL_VERSION, receive_message, send_message,
        validate_envelope,
    )
    print("[moveanyx.isaac] runtime_modules_ready", flush=True)

    server: socket.socket | None = None
    connection: socket.socket | None = None
    try:
        print("[moveanyx.isaac] creating_runtime", flush=True)
        runtime = IsaacRuntime(config, app)
        print("[moveanyx.isaac] runtime_ready", flush=True)
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(f"[moveanyx.isaac] listening {args.host}:{args.port}", flush=True)
        connection, _ = server.accept()
        print("[moveanyx.isaac] client_accepted", flush=True)
        authenticated = False
        while True:
            try:
                print("[moveanyx.isaac] waiting_for_request", flush=True)
                request = receive_message(connection)
                print(
                    f"[moveanyx.isaac] request {request.get('id')} "
                    f"{request.get('command')}",
                    flush=True,
                )
                validate_envelope(request)
                request_id = int(request.get("id", -1))
                command = str(request.get("command", ""))
                payload = request.get("payload") or {}
                if not isinstance(payload, dict):
                    raise ValueError("request payload must be an object")
                if command == "hello":
                    if payload.get("token") != args.token:
                        raise PermissionError("invalid Isaac worker token")
                    authenticated = True
                    result = {
                        "protocol": PROTOCOL_NAME,
                        "version": PROTOCOL_VERSION,
                        "backend": "isaac-sim",
                    }
                elif not authenticated:
                    raise PermissionError("Isaac worker has not authenticated")
                elif command == "shutdown":
                    send_message(connection, _response(request_id, result={"shutdown": True}))
                    break
                else:
                    result = runtime.dispatch(command, payload)
                send_message(connection, _response(request_id, result=result))
                print(f"[moveanyx.isaac] response {request_id}", flush=True)
            except EOFError:
                break
            except Exception as error:
                traceback.print_exc()
                request_id = int(locals().get("request", {}).get("id", -1))
                send_message(connection, _response(request_id, error=error))
        return 0
    finally:
        if connection is not None:
            connection.close()
        if server is not None:
            server.close()
        if "runtime" in locals():
            runtime.close()
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
