from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import json
import base64

import numpy as np

from moveanyx.robots.g1 import G1_JOINT_NAMES_29
from moveanyx.backend.isaac.animation import AnimationScheduler
from moveanyx.motion.articulation import (
    ArticulationClip, _quaternion_yaw, _yaw_quaternion, articulation_joint_indices, root_motion_velocity,
)
from moveanyx.quaternions import multiply_wxyz
from moveanyx.backend.isaac.backend import IsaacBackend, _navigation_status
from moveanyx.backend.isaac.config import IsaacBackendConfig, IsaacHumanoidConfig
from moveanyx.backend.isaac.conversion import (
    rotate_vector_wxyz,
    unreal_camera_rotator_to_wxyz,
    unreal_rotator_to_wxyz,
    vector_cm_to_m,
    vector_m_to_cm,
    wxyz_to_unreal_rotator,
)
from moveanyx.backend.isaac.protocol import (
    make_request,
    receive_message,
    send_message,
    validate_envelope,
)
from moveanyx.replay.tracks import ArticulatedHoiNavReplay
from moveanyx.hoi.pipeline import HoiNavObjectPhysics
from moveanyx.backend.isaac.navigation import (
    AxisAlignedObstacle,
    ConvexPolygonObstacle,
    advance_reference_navigation,
    advance_walk_phase,
    distance_to_segment_xy,
    obstacle_bounds_distance_xy,
    plan_grid_route,
    is_ground_slab_obstacle,
    predict_swept_obstacle,
    route_intersects_obstacles,
    moving_obstacle_conflicts_with_route,
    route_lookahead_point,
    safe_speed_for_clearance,
    segment_is_clear,
    segment_is_clear_with_departure,
)
from moveanyx.backend.isaac.twist2 import (
    TWIST2_DEFAULT_JOINT_POSITION_29,
    build_twist2_mimic_command,
    build_twist2_policy_observation,
    compose_hoi_locomotion_reference,
    compose_twist2_policy_lower_hoi_upper,
)
from moveanyx.sensor import SensorConfig


class _FakeClient:
    def __init__(self):
        self.calls = []

    def request(self, command, payload):
        self.calls.append((command, payload))
        if command == "load_world":
            return {"world": payload["world"]}
        if command == "spawn_humanoid":
            return {"identifier": "g1-1", "prim_path": "/World/Humanoids/g1"}
        if command == "play_animation":
            return {
                "state": "Playing", "action": payload["action"], "error": "",
                "queue_index": 0, "queue_length": 1, "repeats_remaining": 1,
                "playback_position_seconds": 0.0,
            }
        if command == "navigate_to":
            destination = {axis: payload["destination_m"][i] * 100.0
                           for i, axis in enumerate("XYZ")}
            return {
                "state": "Moving", "error": "", "destination": destination,
                "current_location": {axis: 0.0 for axis in "XYZ"},
                "remaining_distance": 100.0, "speed": payload["speed_m_s"] * 100.0,
                "route_points": [{axis: 0.0 for axis in "XYZ"}, destination],
            }
        if command == "enable_automatic_locomotion":
            return {
                "enabled": True, "mode": 1, "terrain": "StaticCollisionGrid",
                "stage": "Ready", "requested_speed": payload["speed_cm_s"],
            }
        if command == "disable_automatic_locomotion":
            return {"enabled": False, "mode": 0, "stage": "Disabled"}
        if command == "locomotion_status":
            return {"enabled": True, "mode": 1, "stage": "Ready"}
        if command == "spawn_sensor":
            return {"identifier": "camera-1", "prim_path": "/World/Sensors/camera"}
        if command == "spawn_hoi_nav_replay":
            return {"identifier": "hoi-nav-1"}
        if command == "capture_sensor":
            image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
            return {
                "frame": 5, "timestamp": 0.25,
                "arrays": {"rgb": {
                    "dtype": image.dtype.str, "shape": list(image.shape),
                    "data_base64": base64.b64encode(image.tobytes()).decode("ascii"),
                }},
            }
        return {}


class _MemorySocket:
    def __init__(self):
        self.buffer = bytearray()

    def sendall(self, value):
        self.buffer.extend(value)

    def recv(self, size):
        value = bytes(self.buffer[:size])
        del self.buffer[:size]
        return value


class IsaacCoreTests(unittest.TestCase):
    def test_twist2_rejects_incompatible_training_layout_before_applying_drives(self):
        from unittest.mock import patch
        from moveanyx.backend.isaac import runtime_worker as worker

        runtime = worker.IsaacRuntime.__new__(worker.IsaacRuntime)
        state = SimpleNamespace(config={}, robot_joint_indices=np.arange(29),
                                scheduler=SimpleNamespace(reference_dof_names=G1_JOINT_NAMES_29[::-1]))
        with patch.object(worker, "G1_JOINT_NAMES_29", G1_JOINT_NAMES_29, create=True):
            with self.assertRaisesRegex(ValueError, "complete G1"):
                runtime._initialize_twist2_reference_control(state, ("waist",))
            with self.assertRaisesRegex(ValueError, "reference joints"):
                runtime._initialize_twist2_reference_control(state, G1_JOINT_NAMES_29[::-1])
            with self.assertRaisesRegex(ValueError, "gait clips"):
                runtime._initialize_twist2_reference_control(state, G1_JOINT_NAMES_29)
            with self.assertRaisesRegex(ValueError, "trained leg joints on the articulation"):
                runtime._initialize_velocity_policy_control(state, ("slider",))

    def test_position_reference_turn_with_partial_named_gait(self):
        from unittest.mock import Mock, patch
        from moveanyx.backend.isaac import runtime_worker as worker
        from moveanyx.backend.isaac.conversion import normalize_wxyz

        runtime = worker.IsaacRuntime.__new__(worker.IsaacRuntime)
        runtime.control_dt = 1 / 30
        runtime._set_robot_qpos = Mock()
        position, orientation = np.array([0., 0., 1.]), np.array([1., 0., 0., 0.])
        robot = SimpleNamespace(dof_names=("b", "spare1", "a", "spare2"),
                                get_world_pose=lambda: (position, orientation))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "walk.npz"
            qpos = np.zeros((10, 9))
            qpos[:, 3] = 1.
            qpos[:, 0] = np.arange(10) * .02
            qpos[:, 7:] = np.arange(10)[:, None] * np.array([.03, -.01])
            np.savez(path, qpos=qpos, fps=30., dof_names=["a", "b"])
            state = SimpleNamespace(
                navigation=worker.NavigationState(destination=np.array([0., 1., 1.]), state="Moving",
                    route_points=[[0., 0., 1.], [0., 1., 1.]], route_index=1, speed=.3, last_replan_seconds=0.),
                config=dict(execution_mode="position_target", navigation_controller="reference_replay",
                            animation_assets={"walk_forward": str(path)}),
                robot=robot, robot_joint_indices=np.array([2, 0]), spawn_position=position,
                twist2_turning_in_place=False)
            with patch.multiple(worker, create=True, np=np, ArticulationClip=ArticulationClip,
                                normalize_wxyz=normalize_wxyz, wxyz_to_unreal_rotator=wxyz_to_unreal_rotator,
                                advance_walk_phase=advance_walk_phase, distance_to_segment_xy=distance_to_segment_xy):
                runtime._apply_navigation(state)
            clip = ArticulationClip.load(path)
            sampled = clip.sample(state.navigation.phase_distance)
            delta = (sampled[7:] - clip.sample(0.)[7:]) / runtime.control_dt
            np.testing.assert_allclose(runtime._set_robot_qpos.call_args.args[1], sampled)
            np.testing.assert_allclose(runtime._set_robot_qpos.call_args.kwargs["joint_velocities"],
                                       [delta[1], 0., delta[0], 0.])
            self.assertGreater(state.navigation_reference_angular_velocity[2], 0.)

    def test_replay_sensor_rebind_uses_recorded_body_track(self):
        from moveanyx.backend.isaac.runtime_worker import IsaacRuntime, SensorState
        from moveanyx.backend.isaac.replay.mesh_runtime import MeshRuntime

        runtime = IsaacRuntime.__new__(IsaacRuntime)
        package = SimpleNamespace(named_articulation=True, manifest={"embodiment": "custom"},
                                  camera_mount_names=("first_person", "Custom:first_person"),
                                  camera_mounts=np.zeros((2, 2, 7)))
        active = SimpleNamespace(replay=package, sensor_mounts={})
        previous = SimpleNamespace(sensor_mounts={"cam": object()})
        runtime.replays = {"active": active, "previous": previous}
        runtime.sensors = {"cam": SensorState("cam", "/World/Camera", None, {},
                                             parent_humanoid="previous_parent")}
        runtime.mesh_runtime = MeshRuntime(runtime)
        mesh_actor = SimpleNamespace(sampler=SimpleNamespace(camera_mount_names=("capture:first_person",)),
                                     mounts=[("cam", "capture:first_person", {})])
        runtime.mesh_runtime.replays["mesh"] = mesh_actor
        request = {"identifier": "active", "sensor": "cam", "view": "first_person"}
        runtime.attach_hoi_nav_replay_sensor(request)
        self.assertEqual(active.sensor_mounts["cam"].channel, "Custom:first_person")
        self.assertNotIn("cam", previous.sensor_mounts)
        self.assertEqual(mesh_actor.mounts, [])
        self.assertIsNone(runtime.sensors["cam"].parent_humanoid)
        with self.assertRaisesRegex(ValueError, "no recorded third_person"):
            runtime.attach_hoi_nav_replay_sensor(dict(request, view="third_person"))
        self.assertEqual(active.sensor_mounts["cam"].channel, "Custom:first_person")

        mesh_request = dict(request, identifier="mesh", embodiment="capture", pose={})
        for _ in range(2):
            runtime.mesh_runtime.dispatch("attach_hoi_nav_replay_sensor", mesh_request)
        self.assertEqual(mesh_actor.mounts, [("cam", "capture:first_person", {})])
        self.assertNotIn("cam", active.sensor_mounts)

    def test_root_motion_velocity_is_world_rotated_and_differentiated(self):
        previous_orientation = np.asarray((1.0, 0.0, 0.0, 0.0))
        current_orientation = np.asarray((np.cos(0.1), 0.0, 0.0, np.sin(0.1)))
        velocity, yaw_rate = root_motion_velocity(
            (0.0, 0.0, 0.0), previous_orientation,
            (1.0, 0.0, 0.0), current_orientation, 0.5,
            anchor_yaw_radians=np.pi / 2.0,
        )
        np.testing.assert_allclose(velocity, (0.0, 2.0, 0.0), atol=1e-6)
        self.assertAlmostEqual(yaw_rate, 0.4, places=6)
        reverse_velocity, reverse_yaw_rate = root_motion_velocity(
            (1.0, 0.0, 0.0), current_orientation,
            (0.0, 0.0, 0.0), previous_orientation, 0.5,
            anchor_yaw_radians=np.pi / 2.0,
        )
        np.testing.assert_allclose(reverse_velocity, (0.0, -2.0, 0.0), atol=1e-6)
        self.assertAlmostEqual(reverse_yaw_rate, -0.4, places=6)

    def test_navigation_status_preserves_dynamic_wait_state(self):
        status = _navigation_status({
            "state": "Moving",
            "current_route_blocked": False,
            "dynamic_waiting": True,
            "dynamic_obstacle_count": 1,
            "dynamic_obstacle_max_speed_m_s": 0.5,
        })
        self.assertTrue(status.dynamic_waiting)
        self.assertEqual(status.dynamic_obstacle_count, 1)
        self.assertEqual(status.dynamic_obstacle_max_speed_m_s, 0.5)

    def test_navigation_status_normalizes_backend_success(self):
        self.assertEqual(_navigation_status({"state": "Succeeded"}).state, "Reached")

    def _clip(
        self, root: Path, *, frames: int = 5, fps: float = 4.0,
        name: str = "walk.npz",
    ) -> Path:
        qpos = np.zeros((frames, 36), dtype=np.float32)
        qpos[:, 0] = np.linspace(0.0, 1.0, frames)
        qpos[:, 2] = 0.82
        qpos[:, 3] = 1.0
        qpos[:, 7:] = np.linspace(0.0, 0.4, frames)[:, None]
        path = root / name
        np.savez_compressed(
            path, qpos=qpos, fps=np.asarray(fps),
            dof_names=np.asarray(G1_JOINT_NAMES_29),
        )
        return path

    def test_config_preserves_g1_physical_and_allows_generic_replay(self):
        config = IsaacBackendConfig(physics_delta_time=1 / 120, control_delta_time=1 / 30)
        config.validate(require_runtime=False)
        with self.assertRaises(ValueError):
            IsaacBackendConfig(
                physics_delta_time=1 / 120, control_delta_time=1 / 100
            ).validate(require_runtime=False)
        with self.assertRaises(ValueError):
            IsaacHumanoidConfig(robot="smplx").validate()
        with tempfile.TemporaryDirectory() as temporary:
            usd = Path(temporary) / "robot.usda"
            usd.write_text("#usda 1.0\n", encoding="utf-8")
            generic = IsaacHumanoidConfig(
                robot="fourier_gr3", usd_path=usd,
                joint_aliases={"source_waist": "usd_waist"},
            )
            generic.validate()
            self.assertEqual(
                generic.to_worker_payload()["joint_aliases"],
                {"source_waist": "usd_waist"},
            )
            IsaacHumanoidConfig(
                robot="fourier_gr3", usd_path=usd, execution_mode="position_target",
                navigation_controller="joint_position_reference",
            ).validate()
            with self.assertRaisesRegex(ValueError, "twist2_policy_path"):
                IsaacHumanoidConfig(
                    robot="fourier_gr3", usd_path=usd, execution_mode="position_target",
                    navigation_controller="twist2_reference",
                ).validate()
        physical = IsaacHumanoidConfig(
            execution_mode="position_target",
            navigation_controller="joint_position_reference",
            position_target_kp_scale=1.25,
            position_target_kd_scale=0.75,
        )
        physical.validate()
        payload = physical.to_worker_payload()
        self.assertEqual(payload["execution_mode"], "position_target")
        self.assertEqual(payload["navigation_controller"], "joint_position_reference")
        self.assertEqual(payload["position_target_kp_scale"], 1.25)
        self.assertEqual(payload["position_target_kd_scale"], 0.75)
        direct_qpos = IsaacHumanoidConfig(
            execution_mode="position_target",
            navigation_controller="reference_replay",
        )
        direct_qpos.validate()
        direct_payload = direct_qpos.to_worker_payload()
        self.assertEqual(direct_payload["execution_mode"], "position_target")
        self.assertEqual(
            direct_payload["navigation_controller"], "reference_replay",
        )
        self.assertIsNone(direct_payload["twist2_policy_path"])
        self.assertIsNone(direct_payload["locomotion_policy_path"])
        kinematic_qpos = IsaacHumanoidConfig(
            execution_mode="kinematic_replay",
            navigation_controller="reference_replay",
        )
        kinematic_qpos.validate()
        kinematic_payload = kinematic_qpos.to_worker_payload()
        self.assertEqual(
            kinematic_payload["execution_mode"], "kinematic_replay",
        )
        self.assertEqual(
            kinematic_payload["navigation_controller"], "reference_replay",
        )
        self.assertIsNone(kinematic_payload["twist2_policy_path"])
        self.assertIsNone(kinematic_payload["locomotion_policy_path"])
        with self.assertRaises(ValueError):
            IsaacHumanoidConfig(position_target_kp_scale=0.0).validate()
        with self.assertRaises(ValueError):
            IsaacHumanoidConfig(
                execution_mode="position_target",
                navigation_controller="velocity_policy",
            ).validate()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = root / "policy.pt"
            policy_config = root / "policy.yaml"
            policy.write_bytes(b"test")
            policy_config.write_text("num_dofs: 29\n", encoding="utf-8")
            velocity = IsaacHumanoidConfig(
                execution_mode="position_target",
                navigation_controller="velocity_policy",
                locomotion_policy_path=policy,
                locomotion_policy_config_path=policy_config,
            )
            velocity.validate()
            velocity_payload = velocity.to_worker_payload()
            self.assertEqual(velocity_payload["navigation_controller"], "velocity_policy")
            self.assertEqual(
                velocity_payload["locomotion_policy_path"], str(policy.resolve())
            )
            twist2_model = root / "twist2.onnx"
            twist2_model.write_bytes(b"test")
            walk = self._clip(root)
            twist2 = IsaacHumanoidConfig(
                robot="renamed_articulation", usd_path=policy.parent / "official.usda",
                execution_mode="position_target",
                navigation_controller="twist2_reference",
                animation_assets={"walk_forward": walk},
                twist2_policy_path=twist2_model,
                twist2_arc_turn_speed_m_s=0.12,
                twist2_hoi_output_mode="policy_lower_hoi_upper",
                twist2_hoi_upper_body_blend=0.75,
            )
            Path(twist2.usd_path).write_text("#usda 1.0\n", encoding="utf-8")
            twist2.validate()
            twist2_payload = twist2.to_worker_payload()
            self.assertEqual(twist2_payload["navigation_controller"], "twist2_reference")
            self.assertEqual(twist2_payload["twist2_action_scale"], 0.5)
            self.assertEqual(
                twist2_payload["twist2_hoi_output_mode"],
                "policy_lower_hoi_upper",
            )
            self.assertEqual(
                twist2_payload["twist2_hoi_upper_body_blend"], 0.75,
            )
            self.assertEqual(twist2_payload["twist2_arc_turn_speed_m_s"], 0.12)
            self.assertEqual(
                twist2_payload["twist2_locomotion_full_blend_speed_m_s"], 0.30,
            )
            self.assertEqual(
                twist2_payload["twist2_reference_position_deadband_m"], 0.12,
            )
            self.assertEqual(
                twist2_payload["twist2_locomotion_blend_rate_per_second"], 2.0,
            )
            self.assertEqual(
                twist2_payload["twist2_hoi_arrival_hold_seconds"], 4.0,
            )
            self.assertEqual(twist2_payload["navigation_replan_deviation_m"], 0.25)
            self.assertEqual(twist2_payload["navigation_replan_interval_seconds"], 0.2)
            self.assertEqual(
                twist2_payload["navigation_dynamic_prediction_horizon_seconds"], 0.75,
            )
            self.assertEqual(
                twist2_payload["navigation_dynamic_prediction_max_speed_m_s"], 2.0,
            )
            self.assertEqual(twist2_payload["navigation_replan_confirmations"], 2)
            self.assertEqual(twist2_payload["navigation_clearance_weight"], 2.0)
            self.assertEqual(twist2_payload["navigation_soft_clearance_m"], 0.6)
            self.assertEqual(twist2_payload["navigation_heading_lead_m"], 0.8)
            self.assertEqual(twist2_payload["physical_navigation_lookahead_m"], 0.6)
            self.assertEqual(twist2_payload["twist2_min_turning_radius_m"], 1.2)
            self.assertEqual(twist2_payload["twist2_max_yaw_rate_degrees_per_second"], 60.0)
            self.assertEqual(twist2_payload["twist2_yaw_acceleration_degrees_per_second2"], 120.0)
            self.assertEqual(
                twist2_payload["twist2_in_place_yaw_rate_degrees_per_second"], 60.0,
            )
            self.assertFalse(twist2_payload["twist2_turn_state_enabled"])
            self.assertFalse(twist2_payload["twist2_reset_history_at_waypoints"])

    def test_ground_slab_filter_ignores_thick_floor_but_keeps_narrow_baseboard(self):
        self.assertTrue(is_ground_slab_obstacle(
            (-4.5, -5.0, -0.10), (9.5, 5.0, 0.0),
        ))
        self.assertFalse(is_ground_slab_obstacle(
            (-10.0, -0.03, 0.0), (10.0, 0.03, 0.06),
        ))
        self.assertFalse(is_ground_slab_obstacle(
            (0.0, 0.0, 0.0), (2.0, 2.0, 0.20),
        ))

    def test_reactive_navigation_geometry(self):
        obstacle = AxisAlignedObstacle(0.8, -0.2, 1.2, 0.2)
        self.assertAlmostEqual(
            distance_to_segment_xy((1.0, 0.5), (0.0, 0.0), (2.0, 0.0)),
            0.5,
        )
        self.assertFalse(segment_is_clear(
            (0.0, 0.0), (2.0, 0.0), (obstacle,), sample_spacing_m=0.05,
        ))
        self.assertTrue(segment_is_clear(
            (0.0, 0.5), (2.0, 0.5), (obstacle,), sample_spacing_m=0.05,
        ))
        self.assertTrue(segment_is_clear_with_departure(
            (0.6, 0.5), (-0.5, 0.5), (obstacle,), clearance_m=0.3,
            sample_spacing_m=0.05,
        ))
        self.assertFalse(segment_is_clear_with_departure(
            (-0.1, 0.5), (1.5, 0.5), (obstacle,), clearance_m=0.3,
            sample_spacing_m=0.05,
        ))
        self.assertAlmostEqual(obstacle_bounds_distance_xy((0.0, 0.0), obstacle), 0.8)
        self.assertAlmostEqual(
            safe_speed_for_clearance(
                0.5, 0.2, deceleration_m_s2=0.5, reaction_time_s=0.2,
            ),
            np.sqrt(0.46),
        )
        self.assertEqual(
            safe_speed_for_clearance(
                0.01, 0.2, deceleration_m_s2=0.5, reaction_time_s=0.2,
            ),
            0.0,
        )
        fine_route = plan_grid_route(
            (0.0, 0.0, 0.8), (0.0, 5.0, 0.8),
            (
                AxisAlignedObstacle(-0.4, 2.0, 0.4, 3.0),
                AxisAlignedObstacle(-15.0, -15.0, -14.0, -14.0),
            ),
            grid_resolution_m=0.05, agent_radius_m=0.25,
            heading_lead_m=0.0,
        )
        self.assertGreater(len(fine_route), 2)
        facing_route = plan_grid_route(
            (0.0, 0.0, 0.8), (0.0, 3.0, 0.8),
            (AxisAlignedObstacle(-0.5, 0.2, 0.5, 0.8),),
            grid_resolution_m=0.1, agent_radius_m=0.2,
            heading_lead_m=0.8, start_yaw_radians=np.pi / 4.0,
        )
        first_delta = facing_route[1][:2] - facing_route[0][:2]
        self.assertGreater(float(np.dot(first_delta, (1.0, 1.0))), 0.0)
        for start, end in zip(fine_route, fine_route[1:]):
            self.assertTrue(segment_is_clear(
                start[:2], end[:2],
                (AxisAlignedObstacle(-0.65, 1.75, 0.65, 3.25),),
                sample_spacing_m=0.01,
            ))
        route = ((0.0, 0.0, 0.8), (1.0, 0.0, 0.8), (1.0, 1.0, 0.8))
        target = route_lookahead_point(
            (0.6, 0.1, 0.8), route, 1, lookahead_m=0.7,
        )
        np.testing.assert_allclose(target, (1.0, 0.3, 0.8), atol=1e-8)

    def test_moving_obstacle_prediction_covers_swept_footprint(self):
        obstacle = predict_swept_obstacle(
            ((-1.2, -0.1), (-1.0, -0.1), (-1.0, 0.1), (-1.2, 0.1)),
            (2.0, 0.0), 0.75,
        )
        self.assertTrue(obstacle.contains_xy((-1.1, 0.0)))
        self.assertTrue(obstacle.contains_xy((0.4, 0.0)))
        self.assertTrue(obstacle.contains_xy((-0.2, 0.0)))
        self.assertFalse(segment_is_clear(
            (-2.0, 0.0), (1.0, 0.0), (obstacle,), sample_spacing_m=0.02,
        ))
        self.assertTrue(segment_is_clear(
            (-2.0, 0.5), (1.0, 0.5), (obstacle,), sample_spacing_m=0.02,
        ))

    def test_dynamic_route_prediction_can_trigger_yield_without_detour(self):
        route = ((0.0, 0.0, 0.8), (3.0, 0.0, 0.8))
        crossing = predict_swept_obstacle(
            ((0.8, -1.0), (1.0, -1.0), (1.0, -0.8), (0.8, -0.8)),
            (0.0, 0.5), 4.0,
        )
        self.assertTrue(route_intersects_obstacles(
            route, (crossing,), clearance_m=0.35, sample_spacing_m=0.02,
        ))
        clear = predict_swept_obstacle(
            ((0.8, 1.5), (1.0, 1.5), (1.0, 1.7), (0.8, 1.7)),
            (0.0, 0.5), 1.0,
        )
        self.assertFalse(route_intersects_obstacles(
            route, (clear,), clearance_m=0.35, sample_spacing_m=0.02,
        ))

    def test_dynamic_yield_uses_synchronous_robot_and_obstacle_arrival(self):
        route = ((0.0, 0.0, 0.8), (3.0, 0.0, 0.8))
        crossing = ConvexPolygonObstacle.from_points((
            (0.8, -1.6), (1.0, -1.6), (1.0, -1.4), (0.8, -1.4),
        ))
        self.assertTrue(moving_obstacle_conflicts_with_route(
            route, ((crossing, (0.0, 0.5)),),
            robot_speed_m_s=0.3, horizon_seconds=4.0,
            clearance_m=0.6, sample_interval_seconds=0.05,
        ))
        departing = ConvexPolygonObstacle.from_points((
            (0.8, 1.4), (1.0, 1.4), (1.0, 1.6), (0.8, 1.6),
        ))
        self.assertFalse(moving_obstacle_conflicts_with_route(
            route, ((departing, (0.0, 0.5)),),
            robot_speed_m_s=0.3, horizon_seconds=4.0,
            clearance_m=0.6, sample_interval_seconds=0.05,
        ))

    def test_dynamic_conflict_can_replan_away_from_obstacle_sweep(self):
        # Reproduce the unsafe v87 case: merely waiting at this start point
        # lets a crossing 80 cm box sweep through the G1 collision envelope.
        start = (-0.22, 0.30, 0.78)
        goal = (3.0, 0.0, 0.78)
        direct_route = (start, (-0.02, 0.85, 0.78), goal)
        footprint = ConvexPolygonObstacle.from_points((
            (1.07, 0.48), (1.87, 0.48),
            (1.87, 1.28), (1.07, 1.28),
        ))
        sweep = predict_swept_obstacle(
            footprint.vertices, (-0.5, 0.0), 3.0,
        )
        self.assertTrue(route_intersects_obstacles(
            direct_route, (sweep,), clearance_m=0.6, sample_spacing_m=0.05,
        ))
        route = plan_grid_route(
            start, goal, (sweep,), grid_resolution_m=0.2,
            agent_radius_m=0.6, clearance_weight=2.0,
            soft_clearance_m=0.6, start_yaw_radians=np.pi / 2.0,
            heading_lead_m=0.8,
        )
        self.assertGreater(len(route), 2)
        self.assertFalse(route_intersects_obstacles(
            route, (sweep,), clearance_m=0.6, sample_spacing_m=0.05,
        ))
        # Synchronous prediction can still see a t=0 overlap because the
        # physically tracked root begins inside the conservative margin. A
        # spatially clear departure route must nevertheless be allowed to run.
        near_footprint = ConvexPolygonObstacle.from_points((
            (-0.32, 0.458), (0.48, 0.458),
            (0.48, 1.258), (-0.32, 1.258),
        ))
        self.assertTrue(moving_obstacle_conflicts_with_route(
            route, ((near_footprint, (-0.343, 0.096)),),
            robot_speed_m_s=0.45, horizon_seconds=3.0,
            clearance_m=0.6, sample_interval_seconds=0.1,
        ))

    def test_units_and_rotation_round_trip(self):
        metres = vector_cm_to_m({"X": 125.0, "Y": -30.0, "Z": 82.0})
        self.assertTrue(np.allclose(metres, [1.25, -0.3, 0.82]))
        self.assertEqual(vector_m_to_cm(metres), {"X": 125.0, "Y": -30.0, "Z": 82.0})
        source = {"Pitch": 12.0, "Yaw": -73.0, "Roll": 5.0}
        result = wxyz_to_unreal_rotator(unreal_rotator_to_wxyz(source))
        self.assertTrue(all(abs(result[key] - source[key]) < 1e-8 for key in source))

    def test_ue_negative_camera_pitch_looks_down_in_isaac_world_axes(self):
        orientation = unreal_camera_rotator_to_wxyz({
            "Pitch": -22.0, "Yaw": 0.0, "Roll": 0.0,
        })
        forward = rotate_vector_wxyz(orientation, (1.0, 0.0, 0.0))
        self.assertGreater(forward[0], 0.9)
        self.assertLess(forward[2], -0.3)

    def test_twist2_observation_matches_official_1432_contract(self):
        mimic = build_twist2_mimic_command(
            (0.4, -0.1), 0.79, (0.02, -0.03), 0.5,
            TWIST2_DEFAULT_JOINT_POSITION_29,
        )
        history = np.zeros((10, 127), dtype=np.float32)
        velocities = np.arange(29, dtype=np.float32)
        observation, updated = build_twist2_policy_observation(
            mimic, (0.1, 0.2, 0.3), (1.0, 0.0, 0.0, 0.0),
            TWIST2_DEFAULT_JOINT_POSITION_29, velocities,
            np.zeros(29, dtype=np.float32), history,
        )
        self.assertEqual(observation.shape, (1432,))
        self.assertEqual(updated.shape, (10, 127))
        np.testing.assert_allclose(observation[:35], mimic)
        np.testing.assert_allclose(observation[-35:], mimic)
        np.testing.assert_allclose(observation[127:127 + 1270], 0.0)
        # Current 127D observation is inserted only into the returned history.
        np.testing.assert_allclose(updated[-1], observation[:127])
        # Official TWIST2 convention zeros four ankle velocities.
        velocity_block = observation[35 + 3 + 2 + 29:35 + 3 + 2 + 29 + 29]
        np.testing.assert_allclose(velocity_block[[4, 5, 10, 11]], 0.0)

    def test_hoi_locomotion_composition_preserves_interaction_upper_body(self):
        hoi = np.linspace(-1.0, 1.0, 36, dtype=np.float64)
        locomotion = np.linspace(2.0, 3.0, 36, dtype=np.float64)
        hoi[3:7] = (1.0, 0.0, 0.0, 0.0)
        locomotion[3:7] = (1.0, 0.0, 0.0, 0.0)
        standing, standing_blend = compose_hoi_locomotion_reference(
            hoi, locomotion, 0.0,
        )
        np.testing.assert_allclose(standing[7:19], hoi[7:19])
        np.testing.assert_allclose(standing[:7], hoi[:7])
        np.testing.assert_allclose(standing[19:], hoi[19:])
        self.assertEqual(standing_blend, 0.0)

        walking, walking_blend = compose_hoi_locomotion_reference(
            hoi, locomotion, 0.30,
        )
        self.assertAlmostEqual(walking[2], locomotion[2])
        np.testing.assert_allclose(walking[7:22], locomotion[7:22])
        np.testing.assert_allclose(walking[22:], hoi[22:])
        self.assertEqual(walking_blend, 1.0)

        half, half_blend = compose_hoi_locomotion_reference(
            hoi, locomotion, 0.15, blend_weight=0.5,
        )
        np.testing.assert_allclose(
            half[7:22],
            0.5 * hoi[7:22] + 0.5 * locomotion[7:22],
        )
        self.assertAlmostEqual(half_blend, 0.5)

    def test_twist2_policy_lower_hoi_upper_target_composition(self):
        policy = np.linspace(-1.0, 1.0, 29, dtype=np.float32)
        interaction = np.linspace(2.0, 4.0, 29, dtype=np.float32)
        mixed = compose_twist2_policy_lower_hoi_upper(
            policy, interaction, upper_body_blend=0.75,
        )
        np.testing.assert_allclose(mixed[:15], policy[:15])
        np.testing.assert_allclose(
            mixed[15:], 0.25 * policy[15:] + 0.75 * interaction[15:],
        )

    def test_reference_navigation_bounds_turn_and_matches_phase(self):
        step = advance_reference_navigation(
            (0, 0, 0), 0.0, (0, 10, 0), speed_m_s=1.0,
            acceptance_radius_m=0.05, turn_rate_degrees_per_second=180.0,
            delta_seconds=0.25,
        )
        self.assertAlmostEqual(np.rad2deg(step.yaw_radians), 45.0)
        np.testing.assert_allclose(step.position[:2], [0.0, 0.0])
        phase = advance_walk_phase(
            0.0, clip_duration_seconds=2.0, clip_root_distance_m=1.0,
            requested_speed_m_s=0.5, delta_seconds=0.25,
        )
        self.assertAlmostEqual(phase, 0.25)

    def test_reference_navigation_reaches_near_side_and_rear_targets_without_orbits(self):
        for target in ((0,.2,0),(-.2,0,0),(-1,1,0),(3,0,0)):
            position=np.zeros(3); yaw=0.0; last_distance=float("inf")
            for _ in range(300):
                step=advance_reference_navigation(position,yaw,target,speed_m_s=1.0,
                    acceptance_radius_m=.01,turn_rate_degrees_per_second=180,
                    delta_seconds=1/30)
                distance=np.linalg.norm(np.asarray(target)[:2]-step.position[:2])
                self.assertLessEqual(distance,last_distance+1e-8)
                self.assertLessEqual(abs(step.yaw_radians-yaw),np.pi/30+1e-8)
                position,yaw,last_distance=step.position,step.yaw_radians,distance
                if step.reached: break
            self.assertTrue(step.reached, target)
            self.assertLessEqual(distance,.01)

    def test_grid_planner_routes_around_inflated_collision(self):
        obstacle = AxisAlignedObstacle(1.25, -0.65, 1.75, 0.65)
        route = plan_grid_route(
            (0.0, 0.0, 0.82), (3.0, 0.0, 0.0), (obstacle,),
            grid_resolution_m=0.1, agent_radius_m=0.3,
        )
        self.assertGreaterEqual(len(route), 3)
        self.assertTrue(np.allclose(route[0], [0.0, 0.0, 0.82]))
        self.assertTrue(np.allclose(route[-1], [3.0, 0.0, 0.82]))
        self.assertTrue(all(abs(point[2] - 0.82) < 1e-9 for point in route))
        inflated = obstacle.inflated(0.3)
        for first, second in zip(route, route[1:]):
            for alpha in np.linspace(0.0, 1.0, 50):
                point = (1.0 - alpha) * first + alpha * second
                self.assertFalse(inflated.contains_xy(point))

    def test_route_can_be_replanned_when_an_obstacle_enters_the_current_leg(self):
        start = (0.0, 0.0, 0.82)
        goal = (3.0, 0.0, 0.0)
        original = plan_grid_route(
            start, goal, (), grid_resolution_m=0.1, agent_radius_m=0.25,
        )
        moved_obstacle = AxisAlignedObstacle(1.3, -0.45, 1.7, 0.45)
        current = (0.4, 0.0, 0.82)
        self.assertFalse(segment_is_clear_with_departure(
            current, original[-1], (moved_obstacle,), clearance_m=0.25,
            sample_spacing_m=0.05,
        ))
        replanned = plan_grid_route(
            current, goal, (moved_obstacle,), grid_resolution_m=0.1,
            agent_radius_m=0.25,
        )
        self.assertGreater(len(replanned), 2)
        inflated = moved_obstacle.inflated(0.25)
        for first, second in zip(replanned, replanned[1:]):
            for alpha in np.linspace(0.0, 1.0, 40):
                point = (1.0 - alpha) * first + alpha * second
                self.assertFalse(inflated.contains_xy(point))

    def test_convex_polygon_planner_preserves_rotated_clearance(self):
        obstacle = ConvexPolygonObstacle((
            (1.5, -0.8), (2.3, 0.0), (1.5, 0.8), (0.7, 0.0),
        ))
        route = plan_grid_route(
            (0.0, 0.0, 0.82), (3.0, 0.0, 0.0), (obstacle,),
            grid_resolution_m=0.1, agent_radius_m=0.25,
        )
        self.assertGreaterEqual(len(route), 3)
        inflated = obstacle.inflated(0.25)
        for first, second in zip(route, route[1:]):
            for alpha in np.linspace(0.0, 1.0, 50):
                point = (1.0 - alpha) * first + alpha * second
                self.assertFalse(inflated.contains_xy(point))

    def test_grid_planner_preserves_collision_checked_start_heading(self):
        route = plan_grid_route(
            (0.0, 0.0, 0.82), (2.0, 2.0, 0.0), (),
            grid_resolution_m=0.1, agent_radius_m=0.2,
            start_yaw_radians=np.pi / 2.0, heading_lead_m=0.8,
        )
        self.assertGreaterEqual(len(route), 3)
        np.testing.assert_allclose(route[1][:2], (0.0, 0.8), atol=1e-8)

    def test_replan_escapes_clearance_without_erasing_real_obstacle(self):
        obstacle = AxisAlignedObstacle(0.0, 0.0, 1.0, 1.0)
        route = plan_grid_route(
            (-0.1, 0.5, 0.82), (2.0, 0.5, 0.0), (obstacle,),
            grid_resolution_m=0.1, agent_radius_m=0.3,
        )
        self.assertGreaterEqual(len(route), 3)
        for first, second in zip(route, route[1:]):
            for alpha in np.linspace(0.0, 1.0, 100):
                point = (1.0 - alpha) * first + alpha * second
                self.assertFalse(obstacle.contains_xy(point))

    def test_backend_step_world_can_skip_render_without_skipping_control_frames(self):
        client = _FakeClient()
        backend = IsaacBackend(client=client, config=IsaacBackendConfig())
        backend.step_world(2, render=False)
        self.assertEqual(client.calls[-2:], [
            ("step_world", {"frames": 1, "render": False}),
            ("step_world", {"frames": 1, "render": False}),
        ])

    def test_protocol_round_trip(self):
        transport = _MemorySocket()
        request = make_request(7, "hello", {"token": "test"})
        send_message(transport, request)
        received = receive_message(transport)
        validate_envelope(received)
        self.assertEqual(received["id"], 7)
        self.assertEqual(received["payload"]["token"], "test")

    def test_animation_wait_repeat_and_queue(self):
        with tempfile.TemporaryDirectory() as temporary:
            clip = self._clip(Path(temporary))
            scheduler = AnimationScheduler({"walk": clip})
            initial = scheduler.schedule([
                {"action": "walk", "count": 2, "wait_seconds": 0.25},
                {"action": "walk", "end_after_seconds": 0.5, "root_motion_mode": "freeze_root"},
            ])
            self.assertEqual(initial["state"], "Waiting")
            scheduler.tick(0.25)
            self.assertEqual(scheduler.status()["state"], "Playing")
            for _ in range(8):
                scheduler.tick(0.25)
            self.assertEqual(scheduler.status()["queue_index"], 1)
            scheduler.tick(0.5)
            status = scheduler.status()
            self.assertEqual(status["state"], "Completed")
            self.assertEqual(status["effective_root_motion_mode"], "")

    def test_split_articulation_clip_and_alias_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "robot_walk.npz"
            root_pos = np.asarray(((0.0, 0.0, 1.1), (0.2, 0.0, 1.1)))
            root_rot_xyzw = np.asarray(((0.0, 0.0, 0.0, 1.0),) * 2)
            dof_pos = np.asarray(((0.1, 0.2), (0.3, 0.4)))
            np.savez_compressed(
                path, root_pos=root_pos, root_rot_xyzw=root_rot_xyzw,
                dof_pos=dof_pos, dof_names=np.asarray(("hip", "Waist")),
                fps=np.asarray(30.0),
            )
            clip = ArticulationClip.load(path)
            self.assertEqual(clip.qpos.shape, (2, 9))
            np.testing.assert_allclose(clip.qpos[0, 3:7], (1.0, 0.0, 0.0, 0.0))
            indices = articulation_joint_indices(
                clip.dof_names, ("Waist_1", "hip", "extra"),
                {"Waist": "Waist_1"},
            )
            np.testing.assert_array_equal(indices, (1, 0))
            scheduler = AnimationScheduler({"walk": path}, robot_name="test_robot")
            self.assertEqual(scheduler.reference_dof_names, ("hip", "Waist"))

    def test_unnamed_joint_columns_require_an_explicit_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unnamed.npz"
            qpos = np.zeros((2, 36))
            qpos[:, 3] = 1.0
            np.savez(path, qpos=qpos, fps=30.0)
            with self.assertRaisesRegex(ValueError, "explicit DoF names"):
                ArticulationClip.load(path)
            order = tuple(f"joint_{index}" for index in range(29))
            clip = ArticulationClip.load(path, joint_order=order)
            self.assertEqual(clip.dof_names, order)

    def test_animation_reverse_and_pause(self):
        with tempfile.TemporaryDirectory() as temporary:
            clip = self._clip(Path(temporary))
            scheduler = AnimationScheduler({"lift": clip})
            scheduler.schedule([{
                "action": "lift",
                "reverse_at_position_seconds": 0.75,
                "hold_before_reverse_seconds": 0.25,
                "final_pause_position_seconds": 0.25,
            }])
            scheduler.tick(0.75)
            self.assertEqual(scheduler.status()["state"], "Paused")
            scheduler.tick(0.25)
            self.assertEqual(scheduler.status()["state"], "Playing")
            scheduler.tick(0.5)
            self.assertEqual(scheduler.status()["state"], "Paused")
            self.assertAlmostEqual(scheduler.status()["playback_position_seconds"], 0.25)

    def test_navigation_keeps_source_height_and_tilt_without_root_xy_or_yaw_drift(self):
        tilt=np.asarray((np.cos(.15),np.sin(.15),0.,0.))
        qpos=np.zeros((2,36));qpos[:,2]=(.75,.83)
        qpos[:,3:7]=[multiply_wxyz(_yaw_quaternion(yaw),tilt) for yaw in (-1.,-.7)]
        clip=ArticulationClip(Path('synthetic'),qpos,1.,G1_JOINT_NAMES_29)
        pose=clip.navigation_root_pose(1.,(3.,4.,999.),yaw_radians=.4,ground_height_m=.2)
        np.testing.assert_allclose(pose.translation,(3.,4.,1.03))
        expected=multiply_wxyz(_yaw_quaternion(.4),tilt)
        self.assertAlmostEqual(abs(float(np.dot(expected,pose.orientation))),1.,places=10)

    def test_playback_root_keeps_authored_tilt_without_accumulating_it(self):
        tilt = np.asarray((np.cos(.2), 0., np.sin(.2), 0.))
        qpos = np.zeros((2, 36)); qpos[:, 2] = .8
        qpos[0, 3:7] = multiply_wxyz(_yaw_quaternion(-1.), tilt)
        qpos[1, 3:7] = multiply_wxyz(_yaw_quaternion(-.5), tilt)
        clip = ArticulationClip(Path('synthetic'), qpos, 1., G1_JOINT_NAMES_29)
        heading = .3
        for _ in range(12):
            orientation = clip.playback_root_orientation(1., anchor_yaw_radians=heading)
            expected = multiply_wxyz(_yaw_quaternion(heading+.5), tilt)
            self.assertAlmostEqual(abs(float(np.dot(orientation, expected))), 1., places=10)
            heading = _quaternion_yaw(orientation)
        reversed_start = clip.playback_root_orientation(1., anchor_yaw_radians=.3, start_seconds=1.)
        expected = multiply_wxyz(_yaw_quaternion(.3), tilt)
        self.assertAlmostEqual(abs(float(np.dot(reversed_start, expected))), 1., places=10)

    def test_root_motion_uses_initial_heading_instead_of_source_world_axes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            qpos = np.zeros((3, 36), dtype=np.float32)
            qpos[:, 1] = [0.0, -0.5, -1.0]
            qpos[:, 2] = 0.82
            # The source character faces -Y.  Its -Y translation is therefore
            # local-forward motion and must become +X at an identity anchor.
            qpos[:, 3] = np.sqrt(0.5)
            qpos[:, 6] = -np.sqrt(0.5)
            path = root / "source_minus_y.npz"
            np.savez_compressed(
                path, qpos=qpos, fps=np.asarray(2.0),
                dof_names=np.asarray(G1_JOINT_NAMES_29),
            )
            pose = ArticulationClip.load(path).root_motion_pose(1.0)
            np.testing.assert_allclose(pose.translation, [1.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(pose.orientation, [1.0, 0.0, 0.0, 0.0], atol=1e-6)

    def test_root_motion_unwraps_forward_loops_without_height_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clip_path = self._clip(root)
            with np.load(clip_path) as source:
                qpos = source["qpos"].copy()
            qpos[:, 2] = np.linspace(0.82, 0.92, len(qpos))
            np.savez_compressed(
                clip_path, qpos=qpos, fps=np.asarray(4.0),
                dof_names=np.asarray(G1_JOINT_NAMES_29),
            )
            scheduler = AnimationScheduler({"walk": clip_path})
            scheduler.play("walk", loop=True)
            scheduler.tick(1.25)
            pose = scheduler.current_root_motion()
            self.assertIsNotNone(pose)
            np.testing.assert_allclose(pose.translation[:2], [1.25, 0.0], atol=1e-6)
            # Vertical pelvis mismatch belongs to the current cycle only.
            self.assertAlmostEqual(pose.translation[2], 0.025, places=6)
            self.assertEqual(scheduler.status()["root_motion_cycle_index"], 1)
            self.assertAlmostEqual(scheduler.status()["playback_position_seconds"], 0.25)

    def test_negative_rate_starts_at_identity_and_moves_backwards(self):
        with tempfile.TemporaryDirectory() as temporary:
            clip = self._clip(Path(temporary))
            scheduler = AnimationScheduler({"walk": clip})
            scheduler.schedule([{"action": "walk", "play_rate": -1.0}])
            initial = scheduler.current_root_motion()
            self.assertIsNotNone(initial)
            np.testing.assert_allclose(initial.translation, 0.0, atol=1e-8)
            scheduler.tick(0.25)
            pose = scheduler.current_root_motion()
            self.assertIsNotNone(pose)
            np.testing.assert_allclose(pose.translation[:2], [-0.25, 0.0], atol=1e-6)

    def test_stopped_animation_produces_no_stale_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            clip = self._clip(Path(temporary))
            scheduler = AnimationScheduler({"walk": clip})
            scheduler.play("walk", loop=True)
            self.assertIsNotNone(scheduler.tick(0.25))
            scheduler.stop()
            self.assertIsNone(scheduler.tick(0.25))

    def test_backend_keeps_domain_types_and_centimetres(self):
        client = _FakeClient()
        backend = IsaacBackend(client=client, config=IsaacBackendConfig())
        backend.load_world("empty")
        humanoid = backend.spawn_humanoid(
            IsaacHumanoidConfig(name="g1"), ground_location={"X": 0, "Y": 0, "Z": 0}
        )
        animation = humanoid.play_animation("walk")
        navigation = humanoid.navigate_to({"X": 100, "Y": -50, "Z": 0}, speed=80)
        self.assertEqual(animation.state, "Playing")
        self.assertEqual(navigation.destination, {"X": 100.0, "Y": -50.0, "Z": 0.0})
        self.assertEqual(client.calls[-1][1]["destination_m"], [1.0, -0.5, 0.0])

    def test_articulation_variant_config_reaches_spawn_intact(self):
        client = _FakeClient()
        backend = IsaacBackend(client=client, config=IsaacBackendConfig())
        for variants in (None, {}, {"hand": "gripper"}):
            config = IsaacHumanoidConfig(name="actor", robot="custom", usd_path="actor.usda",
                                         usd_variants=variants)
            backend.spawn_humanoid(config)
            self.assertEqual(client.calls[-1][1]["config"]["usd_variants"], variants)
        for invalid in (["hand"], {"": "gripper"}, {"hand": 1}):
            with self.assertRaises(ValueError):
                IsaacHumanoidConfig(usd_variants=invalid).validate()

    def test_backend_exposes_expert_locomotion_contract(self):
        client = _FakeClient()
        backend = IsaacBackend(client=client, config=IsaacBackendConfig())
        humanoid = backend.spawn_humanoid(
            IsaacHumanoidConfig(name="g1"), ground_location={"X": 0, "Y": 0, "Z": 0},
        )
        enabled = humanoid.enable_automatic_locomotion(speed=72.0, draw_debug=True)
        self.assertTrue(enabled.enabled)
        self.assertEqual(enabled.requested_speed, 72.0)
        self.assertEqual(backend.locomotion_status(humanoid).stage, "Ready")
        self.assertFalse(humanoid.disable_automatic_locomotion().enabled)

    def test_world_sensor_trajectory_shares_isaac_control_steps(self):
        from moveanyx.scene import World
        from moveanyx.sensor import SensorPose

        client = _FakeClient()
        backend = IsaacBackend(client)
        world = World(None, 'test', backend)
        camera = world.actors.sensor('camera', SensorConfig('camera', channels=('rgb',)))
        world.spawn_all()
        world.start()
        frames = camera.value.capture_trajectory([SensorPose(x=1), SensorPose(x=2)])
        self.assertEqual([frame.metadata['frame'] for frame in frames], [5, 5])
        self.assertEqual(world.frame_index, 2)
        commands = [name for name, _ in client.calls]
        self.assertEqual(commands.count('step_world'), 2)
        camera.value.capture_trajectory([SensorPose(x=3)], single_step=False)
        self.assertEqual([name for name, _ in client.calls].count('step_world'), 2)
        self.assertEqual(world.frame_index, 2)

    def test_backend_rgb_sensor_round_trip(self):
        backend = IsaacBackend(client=_FakeClient(), config=IsaacBackendConfig())
        sensor = backend.spawn_sensor(SensorConfig(name="rgb", width=3, height=2))
        frame = sensor.capture()
        self.assertEqual(frame.data("rgb").shape, (2, 3, 3))
        self.assertEqual(int(frame.data("rgb")[-1, -1, -1]), 17)

    def test_hoi_nav_reader_blends_qpos_objects_and_mounts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._clip(root, frames=3, fps=2.0, name="g1_trajectory.npz")
            manifest = {
                "frames": 3, "fps": 2.0,
                "target_meshes": [
                    {"role": "g1"}, {"role": "target_object"},
                ],
                "object_part_indices": [1],
                "camera_mounts": ["g1:first_person"],
                "camera_mounts_file": "camera_mounts.bin",
            }
            (root / "g1_replay.json").write_text(json.dumps(manifest), encoding="utf-8")
            transforms = np.zeros((3, 2, 7), dtype="<f4")
            transforms[..., 6] = 1.0  # XYZW identity
            transforms[:, 1, 0] = [0, 100, 200]
            transforms.tofile(root / "g1_transforms.bin")
            mounts = np.zeros((3, 1, 7), dtype="<f4")
            mounts[..., 6] = 1.0
            mounts[:, 0, 2] = [100, 110, 120]
            mounts.tofile(root / "camera_mounts.bin")
            backend = IsaacBackend(client=_FakeClient(), config=IsaacBackendConfig())
            root_poses = backend.get_hoi_nav_replay_root_poses(root, "g1")
            from moveanyx.backend.isaac.conversion import ue_replay_xyzw_pose_to_isaac
            clip = ArticulationClip.load(root / "g1_trajectory.npz")
            for pose, qpos in zip(root_poses, clip.qpos):
                position, orientation = ue_replay_xyzw_pose_to_isaac(pose)
                np.testing.assert_allclose(position, qpos[:3], atol=1e-7)
                self.assertAlmostEqual(abs(float(np.dot(orientation,qpos[3:7]))),1.0,places=6)
            replay = ArticulatedHoiNavReplay(root)
            sample = replay.sample(0, 2, 0.5)
            self.assertAlmostEqual(sample["qpos"][0], 0.5)
            self.assertEqual(sample["object_poses"][0]["role"], "target_object")
            self.assertAlmostEqual(sample["object_poses"][0]["pose"][0], 100.0)
            self.assertEqual(len(sample["target_poses"]), 2)
            self.assertAlmostEqual(sample["target_poses"][1][0], 100.0)
            self.assertAlmostEqual(sample["camera_mounts"]["g1:first_person"][2], 110.0)
            fractional = replay.sample(0.5, 1.5, 0.25)
            self.assertAlmostEqual(
                fractional["object_poses"][0]["pose"][0], 75.0,
            )
            self.assertAlmostEqual(
                fractional["camera_mounts"]["g1:first_person"][2], 107.5,
            )

    def test_isaac_hoi_nav_accepts_backend_neutral_locomotion_argument(self):
        client = _FakeClient()
        backend = IsaacBackend(client=client, config=IsaacBackendConfig())
        handle = backend.spawn_hoi_nav_replay(
            ".", "g1", lower_body_locomotion_animation_asset="",
            lower_body_locomotion_target_animation_asset="",
            foot_grounding_enabled=True, foot_lock_enabled=True,
        )
        self.assertEqual(handle.identifier, "hoi-nav-1")
        self.assertEqual(client.calls[-1][0], "spawn_hoi_nav_replay")
        backend.set_hoi_nav_replay_blend(
            handle, 1.0, 2.0, 0.25,
            location_cm=(0.0, 0.0, 0.0), yaw_degrees=0.0,
            lower_body_locomotion_time_seconds=0.0,
            lower_body_locomotion_blend_alpha=0.0,
            embodiment="g1", delta_seconds=1.0 / 30.0,
            foot_grounding_enabled=True,
        )
        self.assertEqual(client.calls[-1][0], "set_hoi_nav_replay_blend")
        with self.assertRaisesRegex(NotImplementedError, "UE AnimationSequence"):
            backend.spawn_hoi_nav_replay(
                ".", "g1",
                lower_body_locomotion_animation_asset="/Game/Walk",
            )
        with self.assertRaisesRegex(NotImplementedError, "target UE AnimationSequence"):
            backend.spawn_hoi_nav_replay(
                ".", "g1",
                lower_body_locomotion_target_animation_asset="/Game/G1Walk",
            )
        with self.assertRaisesRegex(NotImplementedError, "TWIST2 reference clip"):
            backend.set_hoi_nav_replay_blend(
                handle, 1.0, 2.0, 0.25,
                location_cm=(0.0, 0.0, 0.0), yaw_degrees=0.0,
                lower_body_locomotion_time_seconds=0.5,
                lower_body_locomotion_blend_alpha=1.0,
            )

    def test_named_replay_uses_its_own_joint_order_and_package(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "articulated_replay.json"
            manifest.write_text(json.dumps({
                "frames": 2, "fps": 30, "joint_trajectory_file": "motion.npz",
            }), encoding="utf-8")
            names = ("pitch_a", "yaw_b")
            qpos = np.array([[0, 0, 1, 1, 0, 0, 0, .2, -.1],
                             [1, 0, 1, 1, 0, 0, 0, .4, -.3]])
            np.savez(root / "motion.npz", fps=30, qpos=qpos, dof_names=names)
            replay = ArticulatedHoiNavReplay(root)
            self.assertTrue(replay.named_articulation)
            self.assertEqual(replay.clip.dof_names, names)
            np.testing.assert_allclose(replay.sample(.5)["qpos"][7:], [.3, -.2])
            np.testing.assert_array_equal(articulation_joint_indices(names, ("yaw_b", "pitch_a")), [1, 0])

            usd = root / "body.usda"
            usd.touch()
            config = IsaacHumanoidConfig(robot="test_articulation", usd_path=usd)
            client = _FakeClient()
            backend = IsaacBackend(client=client, config=IsaacBackendConfig())
            handle = backend.spawn_hoi_nav_replay(root, "test_articulation", humanoid_config=config)
            self.assertEqual(Path(client.calls[-1][1]["replay"]), manifest.resolve())
            backend.set_hoi_nav_replay_blend(handle, 0, 1, .5, location_cm=(0, 0, 0),
                                            yaw_degrees=0, embodiment="test_articulation")
            self.assertEqual(client.calls[-1][0], "set_hoi_nav_replay_blend")

            np.savez(root / "motion.npz", fps=30, qpos=qpos)
            with self.assertRaisesRegex(ValueError, "explicit DoF names"):
                ArticulatedHoiNavReplay(root)

    def test_replay_dispatch_follows_tracks_at_plan_spawn_and_readback(self):
        from dataclasses import make_dataclass
        from moveanyx.backend.isaac.replay.hoi_nav_replay import _replay_track

        plan_type = make_dataclass("Plan", ["embodiment", "desired_centres_cm", "actor_yaw_degrees"])
        points = np.zeros((40, 3))
        offsets = points.copy()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            slots = {role: {"embodiment": body, "mesh": "mesh", "animation": "clip"}
                     for role, body in (("source", "performer"), ("target", "smplx"))}
            paired = root / "g1_replay.json"
            paired.write_text(json.dumps({"skeletal_replay": slots}))
            named = root / "articulated_replay.json"
            named.write_text(json.dumps({"embodiment": "smplx", "joint_trajectory_file": "clip.npz"}))
            (root / "human_replay.json").write_text("{}")
            self.assertEqual(_replay_track(root, "performer"), (paired, "smplx_vertex_mesh"))
            self.assertEqual(_replay_track(root, "SMPLX"), (named, "named_articulation_with_object_transforms"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                _replay_track(named, "performer")
            backend = IsaacBackend(client=_FakeClient(), config=IsaacBackendConfig())
            config = IsaacHumanoidConfig(robot="performer_rig", usd_path=root/"body.usda")
            (root/"body.usda").touch()
            joint_actor = backend.spawn_hoi_nav_replay(root, "smplx", humanoid_config=config)
            mesh_actor = backend.spawn_hoi_nav_replay(root, "performer")
            self.assertEqual(joint_actor.representation, "named_articulation_with_object_transforms")
            self.assertEqual(mesh_actor.representation, "smplx_vertex_mesh")
            for actor, name in ((joint_actor, "smplx"), (mesh_actor, "performer")):
                plan = plan_type(name, points, np.zeros(len(points)))
                adapted, _ = backend.prepare_hoi_nav_task_plan(plan, offsets, fps=30, replay=root)
                self.assertEqual(adapted is plan, actor is mesh_actor)
            self.assertIsNone(backend.get_hoi_nav_replay_root_poses(paired, "performer"))
            named.unlink()
            with self.assertRaisesRegex(ValueError, "joint trajectory"):
                _replay_track(root, "smplx")

    def test_derived_view_preserves_nested_named_joint_track(self):
        from moveanyx.hoi.pipeline import _native_motion_replay

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            source = directory / "input"
            tracks = source / "tracks"
            tracks.mkdir(parents=True)
            (source / "g1_replay.json").write_text("{}")
            manifest = source / "articulated_replay.json"
            data = {"frames": 2, "fps": 30, "joint_trajectory_file": "tracks/motion.npz"}
            manifest.write_text(json.dumps(data))
            qpos = np.zeros((2, 8))
            qpos[:, 3] = 1.
            np.savez(tracks / "motion.npz", fps=30, qpos=qpos, dof_names=["hinge"])
            view = _native_motion_replay(source, directory / "output")
            replay = ArticulatedHoiNavReplay(view)
            self.assertEqual(replay.clip.dof_names, ("hinge",))
            np.testing.assert_array_equal(replay.clip.qpos, qpos)

    def test_paired_articulations_bind_both_slots_and_survive_a_derived_view(self):
        from moveanyx.hoi.pipeline import (
            HiphiAction,
            HiphiHoiNavRequest,
            _native_motion_replay,
            _task_object_replay,
        )
        from moveanyx.retarget.hiphi.hiphi_replay import ue_points
        from moveanyx.replay.tracks import resolve_replay_track

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            slots = {}
            for role, identity in (("source", "rig_alpha"), ("target", "rig_beta")):
                entry = Path("tracks") / role / "articulated_replay.json"
                path = root / entry
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"embodiment": identity, "joint_trajectory_file": "joint.npz"}))
                (path.parent / "joint.npz").write_bytes(identity.encode())
                slots[role] = {"embodiment": identity, "mesh": "mesh", "animation": "clip",
                               "articulation_manifest": entry.as_posix()}
            vertices = ue_points([[0,0,0], [.4,0,0], [0,.2,0], [0,0,.3]]).tolist()
            mesh = [{"role": role+"_object", "vertices": vertices, "triangles": [0,2,1]}
                    for role in slots]
            (root / "g1_replay.json").write_text(json.dumps({"skeletal_replay": slots, "target_meshes": mesh}))
            view = _native_motion_replay(root, root / "derived")
            for role, binding in slots.items():
                path, representation = resolve_replay_track(view, binding["embodiment"])
                self.assertEqual(path, view / binding["articulation_manifest"])
                self.assertEqual(representation, "named_articulation_with_object_transforms")
                self.assertEqual((path.parent / "joint.npz").read_bytes(), binding["embodiment"].encode())
            obj = root / "prop.obj"
            obj.write_text("v 0 0 0\nv 0.4 0 0\nv 0 0.2 0\nv 0 0 0.3\nf 1 2 3\n")
            request = HiphiHoiNavRequest(action=HiphiAction(replay=root), embodiment="rig_alpha",
                start_cm=(0,0,0), goal_cm=(100,0,0), output_dir=root/"task",
                interaction_type="push", task_hand_pose_policy="authored_animation_v1",
                source_object_mesh=obj, task_object_mesh=obj)
            task = _task_object_replay(root, root/"task", request)
            for binding in slots.values():
                path, _ = resolve_replay_track(task, binding["embodiment"])
                self.assertEqual(json.loads(path.read_text())["task_hand_pose_policy"], "authored_animation_v1")
                self.assertTrue((path.parent/"joint.npz").is_file())
            payload = json.loads((root / slots["source"]["articulation_manifest"]).read_text())
            payload["embodiment"] = "wrong_body"
            replacement = root / slots["source"]["articulation_manifest"]
            replacement.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "does not match articulation"):
                resolve_replay_track(root, "rig_alpha")

    def test_hoi_nav_object_physics_exposes_backend_neutral_force_settings(self):
        config = HoiNavObjectPhysics(mode="dynamic_pd", mass_kg=7.5)
        payload = config.to_payload()
        self.assertEqual(payload["mode"], "dynamic_pd")
        self.assertEqual(payload["mass_kg"], 7.5)
        self.assertGreater(payload["max_force_n"], 0.0)
        with self.assertRaisesRegex(ValueError, "mode"):
            HoiNavObjectPhysics(mode="teleport").validate()

    def test_hoi_nav_object_physics_exposes_contact_triggered_physical_grasp(self):
        config = HoiNavObjectPhysics(
            mode="dynamic_grasp", mass_kg=2.0,
            grasp_contact_tolerance_cm=3.0,
            grasp_min_bilateral_frames=3,
            grasp_break_force_n=250.0,
            grasp_break_torque_nm=60.0,
            grasp_secondary_break_force_n=120.0,
            grasp_secondary_break_torque_nm=20.0,
            grasp_secondary_mode="compliant_d6",
            grasp_secondary_linear_limit_cm=3.0,
            grasp_secondary_max_force_n=90.0,
        )
        payload = config.to_payload()
        self.assertEqual(payload["mode"], "dynamic_grasp")
        self.assertTrue(payload["hand_collision_only"])
        self.assertEqual(payload["grasp_min_bilateral_frames"], 3)
        self.assertEqual(payload["grasp_break_force_n"], 250.0)
        self.assertTrue(payload["grasp_secondary_hand_enabled"])
        self.assertEqual(payload["grasp_secondary_mode"], "compliant_d6")
        self.assertEqual(payload["grasp_secondary_break_force_n"], 120.0)
        self.assertEqual(payload["grasp_secondary_linear_limit_cm"], 3.0)
        self.assertEqual(payload["grasp_secondary_max_force_n"], 90.0)
        with self.assertRaisesRegex(ValueError, "grasp_min_bilateral_frames"):
            HoiNavObjectPhysics(
                mode="dynamic_grasp", grasp_min_bilateral_frames=0,
            ).validate()


if __name__ == "__main__":
    unittest.main()
