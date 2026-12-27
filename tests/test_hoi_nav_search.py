"""Search must carry its selected source clock through retarget preparation."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from moveanyx.hoi.pipeline import HiphiAction, HiphiHoiNavRequest
from moveanyx.hoi.planning.plan import _phase_schedule
from moveanyx.hoi.search import (
    SearchedHiphiHoiNavRequest, SearchedHoiNavQuery, SearchedHoiNavSelection, _source_contact_metrics,
)
from moveanyx.motion_search.three_phase import PhaseClip


class SearchSourceIntervalTests(unittest.TestCase):
    def test_source_contact_preflight_rejects_an_unheld_prop(self):
        names = [f'{side}Hand' for side in ('Left', 'Right')]
        names.extend(f'{side}{bone}' for side in ('Left', 'Right') for bone in ('Arm', 'ForeArm'))
        names.extend(f'{side}Hand{digit}{joint}' for side in ('Left', 'Right')
                     for digit in ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb') for joint in (1, 2, 3))
        motion = dict(frame_time=1 / 30, frames=30, joints=[dict(name=name) for name in names])
        origins = np.zeros((30, 3))
        rotations = np.tile([0., 0., 0., 1.], (30, 1))
        vertices = np.array([[0., 0., 0.], [.5, 0., 0.], [0., .5, 0.]])
        faces = np.array([[0, 1, 2]])
        start = SimpleNamespace(start=0, end=8, fps=15)
        end = SimpleNamespace(start=12, end=15, fps=15)
        positions = np.zeros((30, len(names), 3))
        with patch('moveanyx.hoi.search.world_motion', return_value=(positions, None)):
            self.assertIsNotNone(_source_contact_metrics(motion, origins, rotations, vertices, faces, start, end))
        with patch('moveanyx.hoi.search.world_motion', return_value=(positions + 1., None)):
            self.assertIsNone(_source_contact_metrics(motion, origins, rotations, vertices, faces, start, end))
        origins[1:, 0] = .01
        contact = np.zeros((30, 2), dtype=bool)
        contact[10:] = True
        with (patch('moveanyx.hoi.search.world_motion', return_value=(positions, None)),
              patch('moveanyx.hoi.search.motion_contact_mask', return_value=contact)):
            with self.assertRaisesRegex(ValueError, "before pickup contact"):
                _source_contact_metrics(motion, origins, rotations, vertices, faces, start, end,
                                        stationary_pickup=True)
            origins[1:10, 0] = 0.
            for side in ('Left', 'Right'):
                positions[:, names.index(side + 'Arm'), 2] = 1.
                positions[:, names.index(side + 'ForeArm'), 2] = .5
            metrics = _source_contact_metrics(motion, origins, rotations, vertices, faces, start, end,
                                              stationary_pickup=True, height_delta_cm=(-10, -10))
            self.assertEqual(metrics['pickup_contact_source_sample'], 10)
            self.assertAlmostEqual(metrics['estimated_height_reach_excess_cm'], 10.)

    def test_action_uses_exact_search_interval(self):
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            sample = root / 'motions' / 'recording'
            sample.mkdir(parents=True)
            (sample / 'motion_actor.bvh').touch()
            (sample / 'metadata.json').write_text('{}', encoding='utf-8')
            mesh = root / 'prop.obj'
            model = root / 'model.npz'
            mesh.touch()
            model.touch()
            size = (40., 40., 40.)
            query = SearchedHoiNavQuery(size, (0, 0, 20), (200, 0, 20), interaction_type='drag')

            def phase(name, start, end):
                return PhaseClip('recording', str(sample), 2, name, start, end, 15.,
                    20., 20., 20., 40., 40., 1., 0., 0., 0., 0., 0., 5., (), (),
                    root_displacement_cm=100.)

            selected = SearchedHoiNavSelection(
                query, 'recording', str(sample), 2, 'prop', str(mesh), size, size,
                (0, 1, 2), 1., 0., {},
                phase('engage', 30, 35), phase('move', 35, 62), phase('settle', 62, 70),
            )
            action = HiphiAction(sample=sample, cycle=2, object_mesh=mesh, smplx_model=model,
                                 cache_dir=root / 'fresh', source_plan=selected.source_plan())
            with patch('moveanyx.hoi.pipeline.split_hoi_nav_motion', side_effect=AssertionError):
                config = action.retarget_config()
            self.assertEqual(config.start_seconds, 2.)
            self.assertAlmostEqual(config.seconds, 40 / 15.)
            self.assertEqual(config.output, root / 'fresh')

            request = SearchedHiphiHoiNavRequest(root, mesh, (0, 0, 20), (200, 0, 20),
                                                 'smplx', root / 'out', interaction_type='drag')
            alternate = replace(selected, cycle=3)
            first, second = Mock(), Mock()
            first.plan_route.side_effect = ValueError('No reusable stride')
            second.plan_route.return_value = ('full plan', 'stride')
            convert = Mock(side_effect=[first, second])
            index = SimpleNamespace(iter_candidates=lambda query: iter([selected, alternate]))
            route_report = {}
            with patch('moveanyx.hoi.search.read_object_mesh',
                       return_value=(np.array([[0, 0, 0], [.4, .4, .4]]), np.empty((0, 3)))):
                winner, plan, stride = request.plan_final_route(convert, index=index, support_model={},
                                                                route_report=route_report)
            self.assertEqual(winner, alternate)
            self.assertEqual((plan, stride), ('full plan', 'stride'))
            self.assertEqual([entry.args[1].source_plan.cycle for entry in convert.call_args_list], [2, 3])
            self.assertEqual([entry['status'] for entry in route_report['candidate_attempts']], ['unplanned', 'planned'])

    def test_ground_query_uses_geometry_instead_of_category_allowlist(self):
        for kind in ('push', 'pull', 'drag'):
            with self.subTest(kind=kind):
                SearchedHoiNavQuery((60., 40., 30.), (0, 0, 15), (200, 0, 15),
                                   interaction_type=kind, object_category='table').validate()


class SearchCarryClockTests(unittest.TestCase):
    def schedule(self, distance, *, searched=False):
        roots = np.zeros((73, 3))
        roots[:, 0] = np.clip(np.arange(len(roots)) - 6, 0, 60) * 2.
        manifest = dict(root_centres=roots, frames=len(roots), fps=30.,
                        hoi_nav_phases=dict(lift=(0, 6), carry=(6, 66), place=(66, 73)))
        return _phase_schedule(manifest, distance, walking_speed_cm_s=60.,
                               walking_time_seconds=None, transition_seconds=0.,
                               carry_phase_follows_distance=True,
                               continuous_search_carry=searched)

    def test_short_extra_stride_is_not_added_to_searched_arrival(self):
        source, _, _, route, timing = self.schedule(125.)
        fixed_arrival = int(np.flatnonzero(route == route[-1])[0])
        self.assertLess(source[fixed_arrival - 1], 12.)
        self.assertEqual(source[fixed_arrival], 66.)
        self.assertEqual(timing['arrival_transition_seconds'], 0.)
        fixed = HiphiHoiNavRequest(HiphiAction(), 'g1', (0, 0, 0), (125, 0, 0), '.')
        self.assertFalse(fixed.continuous_search_carry)

        search_a, search_b, alpha, search_route, search_timing = self.schedule(125., searched=True)
        np.testing.assert_array_equal(search_route, route)
        np.testing.assert_array_equal(search_a, search_b)
        self.assertFalse(alpha.any())
        self.assertEqual(search_timing['loop_count'], 1.)
        self.assertGreater(search_a[fixed_arrival - 1], 64.)
        self.assertEqual(search_a[fixed_arrival], 66.)
        self.assertEqual(search_timing['walking_time_seconds'], timing['walking_time_seconds'])

    def test_searched_partial_loop_blends_before_and_after_arrival(self):
        source, blend, alpha, route, timing = self.schedule(165., searched=True)
        arrival = int(np.flatnonzero(route == route[-1])[0])
        moving = (route > 0.) & (route < route[-1])
        self.assertTrue(((alpha > 0.) & moving & (blend < source)).any())
        self.assertLess(source[arrival], 66.)
        self.assertEqual(alpha[arrival], 0.)
        end_blend = arrival + round(timing['arrival_transition_seconds'] * 30.)
        self.assertGreater(end_blend - arrival, 1)
        np.testing.assert_array_equal(source[arrival + 1:end_blend + 1], source[arrival])
        np.testing.assert_array_equal(blend[arrival + 1:end_blend + 1], 66.)
        np.testing.assert_array_equal(route[arrival:], 165.)
        self.assertEqual(alpha[end_blend], 1.)
        np.testing.assert_array_equal(source[end_blend + 1:], np.arange(67, 73))
        self.assertAlmostEqual(timing['walking_time_seconds'], 165. / 60.)

    def test_loop_seam_blends_before_stationary_arrival(self):
        source, blend, alpha, route, timing = self.schedule(132.1, searched=True)
        arrival = int(np.flatnonzero(route == route[-1])[0])
        wraps = np.flatnonzero(np.diff(source) < -20.)
        self.assertEqual(len(wraps), 1)
        boundary = int(wraps[0])
        self.assertGreater(alpha[boundary], 0.)
        self.assertLess(alpha[boundary], 1.)
        self.assertEqual(alpha[boundary + 1], 0.)
        self.assertGreater(source[boundary], source[boundary + 1])
        self.assertGreater(arrival, boundary)
        self.assertLess(source[arrival - 1], 66.)
        self.assertEqual(alpha[arrival], 0.)
        self.assertLess(blend[arrival - 1], 66.)
        np.testing.assert_array_equal(route[arrival:], 132.1)
        self.assertAlmostEqual(timing["loop_count"], 1.1008333333333333)
        self.assertAlmostEqual(timing["walking_time_seconds"], 132.1 / 60.)
        self.assertAlmostEqual(timing["arrival_transition_seconds"], .4)

    def test_searched_exact_arrival_needs_no_stationary_blend(self):
        source, _, _, route, timing = self.schedule(120., searched=True)
        arrival = int(np.flatnonzero(route == route[-1])[0])
        self.assertEqual(source[arrival], 66.)
        self.assertEqual(timing['arrival_transition_seconds'], 0.)
