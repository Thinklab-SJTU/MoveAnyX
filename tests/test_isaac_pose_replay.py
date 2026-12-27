"""Check the final pose adapter against the production named replay reader."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from moveanyx.hoi.hand_refinement import export_final_poses
from moveanyx.replay.tracks import ArticulatedHoiNavReplay
from moveanyx.backend.isaac.config import IsaacHumanoidConfig
from moveanyx.backend.isaac.replay.pose_replay import replay_articulated_poses


class FinalPoseReplayTests(TestCase):
    def test_replays_all_named_drivers_and_the_scaled_local_prop(self):
        rig = SimpleNamespace(names=["base"], parents=[-1],
                              joint_names=["finger", "elbow"], body_ids=[1], finger_ids=[0])
        world = np.tile([0., 0., 0., 0., 0., 0., 1., 1., 1., 1.], (2, 1, 1))
        props = np.array([[0., 11., 20., 0., 0., 0., 1., 2., 2., 2.],
                          [0., 22., 20., 0., 0., 0., 1., 2., 2., 2.]])
        qpos = np.array([[0., 0., 1., 1., 0., 0., 0., .2], [0., .1, 1., 1., 0., 0., 0., .3]])
        fingers = np.array([[.5], [.8]])
        surface = SimpleNamespace(vertices=np.array([[0., 0., 0.], [.2, 0., 0.], [0., .2, 0.]]),
                                  faces=np.array([[0, 1, 2]]))
        backend = Mock()
        backend.spawn_hoi_nav_replay.side_effect = lambda path, *a, **kw: ArticulatedHoiNavReplay(path)
        backend.set_hoi_nav_replay_frame.side_effect = lambda actor, frame, **kw: actor.sample(frame)
        with TemporaryDirectory() as directory:
            source, _ = export_final_poses(Path(directory), world=world, objects=props, rig=rig,
                flags=np.zeros((2, 2), bool), qpos=qpos, finger_angles=fingers)
            with replay_articulated_poses(backend, source, IsaacHumanoidConfig(), rig=rig,
                                          surface=surface) as poses:
                first, last = poses
                manifest = backend.spawn_hoi_nav_replay.call_args.args[0]
                replay = ArticulatedHoiNavReplay(manifest)
                self.assertEqual(replay.clip.dof_names, ("elbow", "finger"))
                self.assertEqual(replay.manifest["task_hand_pose_policy"], "authored_animation_v1")
                self.assertEqual(replay.meshes[0]["triangles"], [0, 2, 1])
                np.testing.assert_array_equal(replay.meshes[0]["vertices"],
                                              [[0., 0., 0.], [20., 0., 0.], [0., -20., 0.]])
                np.testing.assert_array_equal(first["qpos"], np.r_[qpos[0], fingers[0]])
                np.testing.assert_array_equal(last["qpos"], np.r_[qpos[1], fingers[1]])
                np.testing.assert_array_equal(last["object_poses"][0]["pose"], props[1, :7])
            self.assertFalse(manifest.exists())
            backend.destroy_hoi_nav_replay.assert_called_once()

            backend.reset_mock()
            world_only = Path(directory) / "world_only.npz"
            np.savez(world_only, names=rig.names, world=world, objects=props, fps=30.)
            with self.assertRaisesRegex(ValueError, "body and finger joint tracks"):
                with replay_articulated_poses(backend, world_only, IsaacHumanoidConfig(), rig=rig,
                                              surface=surface):
                    self.fail("A world-only export cannot drive Isaac fingers")
            backend.spawn_hoi_nav_replay.assert_not_called()
