"""Regression checks for public model binding and native capture."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from moveanyx.backend.configuration import make_humanoid
from moveanyx.backend.spear.sensor import SpearSensorMixin
from moveanyx.sensor import SensorFrame
from scripts.retarget_multi_humanoid import (
    align_initial_heading,
    resolve_retarget_profile,
    target_registration,
)


class ReleaseConfigurationTests(TestCase):
    def test_new_target_uses_explicit_registration_and_restores_solver_tables(self):
        module = SimpleNamespace(ROBOT_XML_DICT={}, IK_CONFIG_DICT={"smplx": {}})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "new.xml"
            correspondence = root / "new.json"
            model.touch()
            correspondence.touch()
            profile = resolve_retarget_profile("new_robot", robot_xml=model, ik_profile=correspondence)
            self.assertEqual(profile.solver_package, "gmr")
            with target_registration(module, "new_robot", profile):
                self.assertEqual(module.ROBOT_XML_DICT["new_robot"], model)
                self.assertEqual(module.IK_CONFIG_DICT["smplx"]["new_robot"], correspondence)
            self.assertEqual(module.ROBOT_XML_DICT, {})
            self.assertEqual(module.IK_CONFIG_DICT["smplx"], {})
        with self.assertRaisesRegex(ValueError, "must be supplied together"):
            resolve_retarget_profile("new_robot", robot_xml=Path("only.xml"))

    def test_profile_defaults_and_heading_conversion(self):
        self.assertEqual(resolve_retarget_profile("unitree_h2").solver_package, "hoi_retarget")
        profile = resolve_retarget_profile("pal_talos", root_heading_degrees=45.0)
        self.assertEqual(profile.source_profile, "bvh_lafan1")
        qpos = np.array([[1, 0, 1, 1, 0, 0, 0, .2], [2, 0, 1, 1, 0, 0, 0, .3]])
        result = align_initial_heading(qpos, profile.root_heading_degrees)
        np.testing.assert_allclose(result[:, 3:7], [[np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]] * 2)
        np.testing.assert_array_equal(result[:, :3], qpos[:, :3])
        np.testing.assert_array_equal(result[:, 7:], qpos[:, 7:])

    def test_isaac_model_and_motion_bind_from_the_humanoid_profile(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "custom.usda").touch()
            (root / "walk.npz").touch()
            config = make_humanoid(
                {"backend": "isaac", "isaac_humanoid": {
                    "robot": "new_robot", "usd_path": "custom.usda",
                    "animation_assets": {"walk_forward": "walk.npz"},
                    "joint_aliases": {"pitch": "pitch_usd"},
                }},
                base_dir=root,
            )
            payload = config.to_worker_payload()
            self.assertEqual(Path(payload["usd_path"]), root / "custom.usda")
            self.assertEqual(Path(payload["animation_assets"]["walk_forward"]), root / "walk.npz")
            self.assertEqual(payload["joint_aliases"], {"pitch": "pitch_usd"})

    def test_spear_flow_reads_after_step_and_once_per_future(self):
        backend = SpearSensorMixin()
        backend._get_sensor_handle = Mock(return_value=SimpleNamespace(native_kind="optical_flow"))
        frame = SensorFrame({"optical_flow": {"method": "ue_motion_vectors"}})
        backend.capture_sensor = Mock(return_value=frame)
        sensor = object()
        future = backend.capture_sensor_async(sensor, copy=False)
        backend.capture_sensor.assert_not_called()
        self.assertIs(future.get(), frame)
        self.assertIs(future.get(), frame)
        backend.capture_sensor.assert_called_once_with(sensor, copy=False)
