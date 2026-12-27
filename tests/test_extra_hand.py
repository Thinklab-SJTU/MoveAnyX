"""Regression checks for the optional, final-packet hand pass."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from moveanyx.retarget.extra_hand import _check_scope, refine_final_poses
from moveanyx.retarget.support_patches import _hand_fk


class FinalHandTests(TestCase):
    def test_fk_and_export_use_replaced_iterate(self):
        # A solver iteration can allocate a new array after clipping.
        world = np.zeros((3, 2, 10))
        world[:, :, 6:] = 1.
        world[:, 1, 0] = 2.
        packet = dict(world=world, qpos=np.zeros((3, 8)), parents=np.array([-1, 0]))
        skin = SimpleNamespace(map=np.arange(2), weights=np.ones((1, 1)),
                               local=np.zeros((1, 1, 3)), ids=np.array([[1]]))
        links = [(0, np.tile([0., 0., 1.], (3, 1)), 0)]
        *_, initial, arm, prior, fk, reference, commit = _hand_fk(
            packet, None, skin, {}, links, [('qpos', 7, 0)], np.zeros((3, 7)))
        delta = initial.copy()
        delta[:, 0] = [0., np.pi/2, -np.pi/2]
        turns, shifts, _, _ = fk(delta)
        expected = [[2., 0., 0.], [0., 2., 0.], [0., -2., 0.]]
        np.testing.assert_allclose(turns[0] @ [2., 0., 0.] + shifts[0], expected, atol=1.e-10)
        result = {k: v.copy() for k, v in packet.items()}
        commit(result, delta)
        np.testing.assert_allclose(result['world'][:, 1, :3], expected, atol=1.e-10)
        np.testing.assert_array_equal(result['qpos'][:, 7], delta[:, 0])
        np.testing.assert_array_equal(initial, 0.)
        np.testing.assert_array_equal(packet['qpos'], 0.)

    def test_bend_uses_knuckle_line_and_only_penalizes_folded_frames(self):
        from moveanyx.retarget.grasp_refinement import _wrist_angles
        from moveanyx.retarget.support_patches import _wrist_residual

        names = ['left_elbow', 'left_wrist', 'left_index1', 'left_middle1']
        world = np.zeros((2, 4, 10))
        world[:, 1, 0] = 10.
        world[0, 2:4, 0] = 14.
        world[1, 2:4, :2] = [10., 4.]
        chains = {'index': SimpleNamespace(ids=[2]), 'middle': SimpleNamespace(ids=[3])}
        angle = _wrist_angles(dict(world=world, names=names), [('left', chains)])
        np.testing.assert_allclose(angle, [0., 90.])
        axes, pivots = np.zeros((2, 7, 3)), np.zeros((2, 7, 3))
        axes[:, 6, 2] = 1.
        pivots[:, 4:, 0] = 10.
        h, g = np.zeros((2, 7, 7)), np.zeros((2, 7))
        _wrist_residual(h, g, axes, pivots, world[:, 2, :3], 1.)
        np.testing.assert_array_equal(g[0], 0.)
        np.testing.assert_array_equal(g[:, :4], 0.)
        self.assertLess(g[1, 6], 0.)
        self.assertGreater(h[1, 6, 6], 0.)

    def test_aligned_retry_cannot_trade_collisions_for_comfort(self):
        from moveanyx.retarget.grasp_refinement import _finish_hold
        metrics = dict(both=.95, support_min=.9, support=.93, gap_p95_mm=1.,
                       collision_hand_frames=0, peak_depth_mm=0., regions_mean=2.)
        first = dict(before=dict(metrics, both=.1), choice='fit1', after=metrics, trials={})
        rig = SimpleNamespace(parents=[-1])
        for crossing in (True, False):
            initial, alternative = {}, {}
            with patch("moveanyx.retarget"+'.extra_hand._check_scope'), \
                 patch("moveanyx.retarget"+'.grasp_refinement._wrist_angles',
                       side_effect=[np.array([92.]), np.array([76.])]), \
                 patch("moveanyx.retarget"+'.grasp_refinement._measure', return_value=metrics.copy()), \
                 patch("moveanyx.retarget"+'.support_patches.support_fit', return_value=alternative), \
                 patch("moveanyx.retarget"+'.support_patches._separate_arms',
                       return_value=(alternative, np.array([[crossing, False]]))):
                chosen, info = _finish_hold({}, initial, dict(first, trials={}), rig,
                                            (), None, None, None, [], None)
            self.assertIs(chosen, initial if crossing else alternative)
            self.assertEqual(info['choice'], 'fit1' if crossing else 'fit1_aligned')

    def test_export_is_opt_in_and_cannot_replace_source(self):
        with TemporaryDirectory() as directory:
            source, dest = (Path(directory)/f'{n}.npz' for n in ('poses', 'extra'))
            np.savez(source, world=np.zeros((3, 4, 10)))
            original = source.read_bytes()
            path, report = refine_final_poses(source, dest)
            self.assertFalse(report['applied'])
            self.assertEqual(path, source)
            self.assertFalse(dest.exists())
            with self.assertRaises(FileExistsError):
                refine_final_poses(source, source, enabled=True)
            with self.assertRaises(ValueError):
                refine_final_poses(source, dest, enabled=True)
            path, report = refine_final_poses(source, dest, enabled=True,
                                              arm_intersections=lambda w: None)
            self.assertFalse(report['applied'])
            self.assertEqual(path, source)
            self.assertFalse(dest.exists())
            self.assertEqual(original, source.read_bytes())

    def test_direct_call_reads_contact_flags_and_hand_binding(self):
        flags = np.array([[True, False], [True, True]])
        names = np.array(["left_wrist", "right_wrist"])
        override = np.zeros_like(flags)
        skins = (object(), object())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "poses.npz", root / "refined.npz"
            binding = root / "binding.json"
            np.savez(source, contact_flags=flags, names=names)
            with patch("moveanyx.retarget" + ".hand_fit.load_skins", return_value=skins) as load_skins, \
                 patch("moveanyx.retarget" + ".grasp_refinement.refine_grasp",
                       return_value=(None, {"applied": False})) as solve:
                for supplied_flags, expected_flags in ((None, flags), (override, override)):
                    selected, _ = refine_final_poses(
                        source, output, enabled=True, flags=supplied_flags,
                        skins=binding, arm_intersections=lambda world: None,
                    )
                    self.assertEqual(selected, source)
                    self.assertEqual(load_skins.call_args.args[0], binding)
                    np.testing.assert_array_equal(load_skins.call_args.args[1], names)
                    np.testing.assert_array_equal(solve.call_args.args[1], expected_flags)
                    self.assertIs(solve.call_args.kwargs["skins"], skins)

    def test_only_arm_subtrees_and_drivers_can_change(self):
        names = np.array(['pelvis', 'left_shoulder_pitch_link', 'left_wrist_yaw_link',
                          'right_shoulder_pitch_link', 'foot'])
        rig = SimpleNamespace(parents=[-1, 0, 1, 0, 0], bone_ids=[1, 3, 4], body_ids=[0, 1, 2])
        packet = dict(names=names, world=np.zeros((4, 5, 10)), qpos=np.zeros((4, 10)),
                      objects=np.zeros((4, 7)), source_frames=np.arange(4))
        for field, index in [('world', (0, 4, 1)), ('world', (0, 0, 0)),
                             ('world', (0, 2, 7)), ('qpos', (1, 0)), ('qpos', (2, 9)),
                             ('objects', (2, 3)), ('source_frames', 3)]:
            out = {k: v.copy() for k, v in packet.items()}
            out[field][index] += 1
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                _check_scope(packet, out, rig)
        with TemporaryDirectory() as folder:
            src, dst = Path(folder)/'poses.npz', Path(folder)/'branch'/'final.npz'
            np.savez(src, **packet)
            def proposal(data, *args, **kw):
                self.assertFalse(data['world'].flags.writeable)
                out = dict(data, world=data['world'].copy(), qpos=data['qpos'].copy())
                out['world'][:, 2, 0] += 1
                out['qpos'][:, 7] += .1
                return out, dict(applied=True, after=dict(arm_collision_frames=0, collision_hand_frames=0))
            with patch("moveanyx.retarget" + '.grasp_refinement.refine_grasp', proposal):
                path, _ = refine_final_poses(src, dst, enabled=True, rig=rig,
                                             arm_intersections=lambda w: None)
            self.assertEqual(path, dst)
            with np.load(path) as result:
                np.testing.assert_array_equal(result['world'][:, 2, 0], 1)
                _check_scope(packet, dict(result), rig)
            with np.load(src) as original:
                np.testing.assert_array_equal(original['world'], 0)
