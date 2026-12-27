"""HOI Nav final export and playback integrity, without a running UE process."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from moveanyx.backend.spear.replay.profiled_pose import PoseCalibration, _write_transform
from moveanyx.hoi.hand_refinement import (
    TrackedSurface,
    bind_display_plan,
    export_final_poses,
    export_profiled_poses,
    iter_bound_poses,
    iter_profiled_poses,
    profiled_world,
)
from moveanyx.hoi.planning.loaded_distance import LoadedTriangleSurface


class FinalPoseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.rig = SimpleNamespace(names=("pelvis", "left_shoulder", "right_shoulder", "left_foot"),
                                   parents=np.array([-1, 0, 0, 0]))
        self.world = np.zeros((9, 4, 10))
        self.world[..., 6:] = 1.
        self.prop = self.world[:, 0].copy()
        self.args = dict(world=self.world, objects=self.prop, rig=self.rig, flags=np.ones((9, 2), bool))
        surface = SimpleNamespace(position=np.zeros((9, 3)),
                                  rotation=np.broadcast_to(np.eye(3), (9, 3, 3)),
                                  airborne=np.zeros(9, bool))
        self.bindings = dict(enabled=True, skins=(object(), object()), surface=surface,
                             arm_intersections=lambda poses: np.zeros((len(poses), 2), bool))

    def test_default_is_lossless_and_reuse_is_forbidden(self):
        selected, report = export_final_poses(self.out, **self.args)
        self.assertEqual(selected, self.out / "poses.npz")
        self.assertEqual(report, dict(applied=False, reason="disabled"))
        with np.load(selected, allow_pickle=False) as packet:
            np.testing.assert_array_equal(packet["world"], self.world)
            np.testing.assert_array_equal(packet["contact_flags"], self.args["flags"])
        with self.assertRaises(FileExistsError):
            export_final_poses(self.out, **self.args)

    def test_missing_bindings_or_misaligned_flags_are_errors(self):
        with self.assertRaisesRegex(ValueError, "skins"):
            export_final_poses(self.out, enabled=True, **self.args)
        self.args["flags"] = self.args["flags"][:-1]
        with self.assertRaisesRegex(ValueError, "contact"):
            export_final_poses(self.out, **self.args, **self.bindings)
        self.assertFalse((self.out / "selection.json").exists())

    def test_real_pass_rejects_grounded_motion(self):
        selected, report = export_final_poses(self.out, **self.args, **self.bindings)
        self.assertFalse(report["applied"])
        self.assertIn("sustained bimanual lift", report["reason"])
        self.assertEqual(selected, self.out / "poses.npz")
        self.assertFalse((self.out / "extra_hand").exists())

    def test_tracked_surface_uses_actual_local_mesh_and_clock(self):
        vertices = np.vstack((np.zeros(3), np.eye(3)))
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        self.prop[1, :3] = [100., 200., 0.]
        self.prop[1, 3:7] = np.array([0., 0., 1., 1.]) / np.sqrt(2.)
        airborne = np.zeros(9, bool)
        closed = TrackedSurface(LoadedTriangleSurface(vertices, faces), self.prop, airborne)
        self.assertEqual(closed.planes.shape, (4, 4))
        local = closed.world_to_local(np.array([[1., -2.3, -.02]]), 1)
        np.testing.assert_allclose(local, [[.3, 0., -.02]], atol=1.e-8)
        np.testing.assert_allclose(closed.nearest(local)[1], [.02])
        opened = TrackedSurface(LoadedTriangleSurface(vertices, faces[:-1]), self.prop, airborne)
        self.assertIsNone(opened.planes)
        tri = np.array([[.3, .3, -.1], [.3, .3, .1], [.6, .2, .1]])
        self.assertGreater(len(opened.scan_pairs(tri, np.array([[0, 1, 2]]))[0]), 0)

    @staticmethod
    def _candidate(packet, flags, **kwargs):
        # Substitute only the optimizer. Exercise the real file and scope guards.
        result = dict(packet, world=packet["world"].copy())
        result["world"][:, 1, 0] += 1.
        if "finger_angles" in packet:
            result["finger_angles"] = packet["finger_angles"] + .01
        return result, dict(applied=True, choice="fit", after=dict(arm_collision_frames=0,
                                                                  collision_hand_frames=0))

    def test_selection_uses_new_track_with_original_and_drivers_intact(self):
        self.rig.names = ("pelvis", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "foot")
        self.rig.joint_names = ("left_pitch", "right_pitch", "knee", "left_index")
        self.rig.body_ids = np.array([0, 1, 2])
        self.rig.finger_ids = np.array([3])
        self.rig.bone_ids = np.array([1, 2, 3, 1])
        with self.assertRaisesRegex(ValueError, "qpos"):
            export_final_poses(self.out, **self.args, **self.bindings)
        self.args.update(qpos=np.zeros((9, 10)), finger_angles=np.zeros((9, 1)))
        with patch("moveanyx" + ".retarget.grasp_refinement.refine_grasp", self._candidate):
            selected, report = export_final_poses(self.out, **self.args, **self.bindings)
        self.assertTrue(report["applied"])
        self.assertEqual(selected, self.out / "extra_hand" / "poses.npz")
        audit = json.loads((self.out / "selection.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["playback"]["sha256"], hashlib.sha256(selected.read_bytes()).hexdigest())
        with np.load(selected, allow_pickle=False) as track:
            np.testing.assert_array_equal(track["world"][:, [0, 3]], self.world[:, [0, 3]])
            np.testing.assert_array_equal(track["objects"], self.prop)
            np.testing.assert_array_equal(track["qpos"], self.args["qpos"])
            np.testing.assert_allclose(track["finger_angles"], .01)
        with np.load(self.out / "poses.npz", allow_pickle=False) as original:
            np.testing.assert_array_equal(original["world"], self.world)
            np.testing.assert_array_equal(original["finger_angles"], self.args["finger_angles"])

    def test_real_scope_guard_rejects_leg_edit(self):
        def unsafe(packet, flags, **kwargs):
            result, report = self._candidate(packet, flags, **kwargs)
            result["world"][:, 3, 2] += .1
            return result, report

        with patch("moveanyx" + ".retarget.grasp_refinement.refine_grasp", unsafe):
            with self.assertRaisesRegex(ValueError, "outside the arms"):
                export_final_poses(self.out, **self.args, **self.bindings)
        self.assertFalse((self.out / "selection.json").exists())

    def test_rig_bind_rotation_and_nonuniform_parent_scale_roundtrip(self):
        rest = np.tile(np.eye(4), (4, 1, 1))
        mesh = rest.copy()
        quarter_turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        mesh[1, :3, :3] = quarter_turn
        calibration = PoseCalibration(self.rig.names, self.rig.parents, mesh, rest)
        self.world[:, 0, :3] = [12., 30., 6.]
        self.world[:, 0, 7:] = [2., 3., 1.]
        self.world[:, 1, :3] = [14., 36., 5.]
        plan = dict(names=self.rig.names, world=self.world, objects=self.prop)
        bound = bind_display_plan(plan, calibration, rest)
        np.testing.assert_array_equal(plan["world"][:, 1, 6], 1.)
        np.testing.assert_allclose(bound["world"][0, 1, 5:7], np.sqrt(.5))
        for local, prop in iter_bound_poses(bound, calibration):
            _write_transform(local[1])  # Exercise the existing SPEAR transform checks.
            np.testing.assert_allclose(local[1, :3, 3], [1., 2., -1.])
            np.testing.assert_allclose(local[1, :3, :3], quarter_turn / [2., 3., 1.], atol=1.e-10)
            np.testing.assert_array_equal(prop, self.prop[0])

    def test_profiled_world_and_local_roundtrip_with_external_parent(self):
        rest = np.tile(np.eye(4), (4, 1, 1))
        reference = rest.copy()
        reference[0, :3, :3] *= 1.2
        external = rest.copy()
        external[0, :3, 3] = [10., -2., 3.]
        calibration = PoseCalibration(self.rig.names, self.rig.parents, reference, external)
        poses = np.tile(rest, (9, 1, 1, 1))
        poses[:, :, :3, 3] = [.5, .1, .8]
        poses[:, 1, 0, 3] += np.arange(9) * .01
        poses[:, 1, :2, :2] = [[0., -1.], [1., 0.]]
        expected = calibration.apply_fk(rest, poses, align_link_origins=True)
        self.args["world"] = profiled_world(poses, rest, calibration)
        np.testing.assert_allclose(self.args["world"][0, 0, :3], [50., -10., 80.])
        selected, info = export_profiled_poses(
            self.out, calibration=calibration, rest_m=rest, fk_m=poses,
            objects=self.prop, flags=self.args["flags"],
        )
        self.assertEqual(info["reason"], "disabled")
        for actual, (local, prop) in zip(expected, iter_profiled_poses(selected, calibration), strict=True):
            np.testing.assert_allclose(local, actual, atol=1.e-7)
            np.testing.assert_array_equal(prop, self.prop[0])
        # A scene placement changes the mesh roots and object together.
        # Articulation in the parent frame must remain identical.
        for index, (local, prop) in enumerate(iter_profiled_poses(
                selected, calibration, translation_cm=(24., -3., 0.))):
            mapped = calibration.parent_indices >= 0
            np.testing.assert_allclose(local[mapped], expected[index, mapped], atol=1.e-7)
            np.testing.assert_allclose(prop[:3], self.prop[index, :3]+[24., -3., 0.])
