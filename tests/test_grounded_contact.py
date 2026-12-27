from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from moveanyx.backend.spear.replay import hinge_contact
from moveanyx.contact.solvers.grounded import GroundNamedContact
from moveanyx.replay.tracks import ArticulatedHoiNavReplay
from moveanyx.robots.g1.ground_contact import LegacyGroundContact
from moveanyx.robots.g1.object_relative_contact import LegacyObjectRelativeContact


class BoxReplay:
    def __init__(self, root):
        self.root = root
        self.fps = 30.0
        self.clip = SimpleNamespace(dof_names=("right_reach", "left_reach"))
        self.manifest = {
            "hoi_nav_phases": {"carry": (1, 6)},
            "ground_contact_original_bounds_cm": {"target_object": ((-10, -10, -10), (10, 10, 10))},
        }
        self.object_indices = (0,)
        self.meshes = ({"role": "target_object", "vertices": ((-10, -10, -10), (10, 10, 10))},)
        self.pose = np.array([0., 0., 0., 1., 0., 0., 0., 0., 0.])

    def _package_file(self, name):
        return self.root / name

    def sample(self, frame):
        return {
            "qpos": self.pose.copy(),
            "object_poses": [{"role": "target_object", "pose": [12., 0., 90., 0., 0., 0., 1.]}],
        }


class GroundedContactTests(TestCase):
    def test_named_articulation_uses_its_own_joint_order_and_contact_history(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            rest = np.repeat(np.eye(4)[None], 3, axis=0)
            rest[1:, :3, 3] = [[.08, -.20, .90], [.08, .20, .90]]
            np.savez(
                root / "kinematics.npz",
                names=("root", "left_gripper", "right_gripper"),
                joints=("left_reach", "right_reach"),
                parents=(-1, 0, 0), rest=rest,
                reference_angles=(0., 0.), limits=((-0.2, 0.2), (-0.2, 0.2)),
                joint_body=(1, 2), joint_driver=(0, 1), joint_scale=(1., 1.),
                joint_kind=("slide", "slide"),
                joint_axis=((0., 1., 0.), (0., 1., 0.)),
                joint_anchor=((0., 0., 0.), (0., 0., 0.)),
            )
            replay = BoxReplay(root)
            geometry = {
                side: np.array([[0., 0., 0.], [.012, 0., 0.]])
                for side in ("left", "right")
            }
            binding = {
                "kinematics_file": "kinematics.npz",
                "wrist_links": {"left": "left_gripper", "right": "right_gripper"},
            }
            solver = GroundNamedContact(replay, geometry, binding)
            self.assertNotIsInstance(solver, LegacyGroundContact)
            np.testing.assert_array_equal(solver.fk.clip_to_joint, [1, 0])

            position = np.array([.12, 0., .90])
            task_offset = np.array([0., .02, 0.])
            root_offset = np.zeros(3)
            for frame in (3, 4):
                pose, metrics = solver.adapt(
                    replay.pose, position, np.eye(3), task_offset, root_offset,
                    source_frame=frame,
                )
                self.assertEqual(set(metrics), {"left", "right"})
                self.assertTrue(all(hand["surface_refinement_applied"] for hand in metrics.values()))
                self.assertTrue(np.isfinite(pose).all())
                np.testing.assert_array_equal(pose[:7], replay.pose[:7])
            self.assertEqual(solver.temporal_weight, 1.)
            np.testing.assert_array_equal(replay.pose[7:], [0., 0.])
            self.assertGreater(np.linalg.norm(pose[7:]), .01)

    def test_spear_uses_the_shared_reader_and_robot_solver(self):
        self.assertIs(hinge_contact.ArticulatedHoiNavReplay, ArticulatedHoiNavReplay)
        self.assertIs(hinge_contact.LegacyObjectRelativeContact, LegacyObjectRelativeContact)
