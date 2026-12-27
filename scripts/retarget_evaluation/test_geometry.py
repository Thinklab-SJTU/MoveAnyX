"""Small analytic fixtures for the hand geometry evaluator."""

import unittest

import numpy as np

if __package__:
    from .geometry import robot_measurements, source_measurements
else:
    from geometry import robot_measurements, source_measurements


CUBE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                 [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=float)
FACES = np.array([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7],
                  [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
HANDS = (FACES[:1], FACES[:1])


class Frames:
    """Disallow materializing the complete sequence or reading a frame twice."""

    def __init__(self, xyz):
        self.xyz = xyz
        self.shape = xyz.shape
        self.read = []

    def __getitem__(self, t):
        if not isinstance(t, int) or t in self.read:
            raise AssertionError("Expected one integer read per frame")
        self.read.append(t)
        return self.xyz[t]

    def __array__(self, *args, **kwargs):
        raise AssertionError("Full sequence requested")


class GeometryTests(unittest.TestCase):
    def test_source_uses_fitted_skin_for_flags_and_raw_fingers_for_patch(self):
        left = np.full((3, 1025, 3), 0.25)
        left[:, 1023, 2] = [-0.015, -0.015001, -0.001]
        right = np.full((3, 2, 3), 0.3)
        fingers = np.full((3, 2, 15, 3), 0.4)
        fingers[0, 0, 6] = [0.2, 0.3, -0.002]
        fingers[2, 0, 6] = [0.1, 0.8, -0.002]
        fingers[:, 1, 0] = [0, 0, 0]
        gaps, (anchor, inactive) = source_measurements(CUBE, FACES, (left, right), fingers, 1)
        self.assertEqual(gaps.dtype, np.float32)
        np.testing.assert_allclose(gaps[:, 0], [15, 15.001, 1])
        np.testing.assert_allclose(gaps[:, 1], 300)
        self.assertIsNone(inactive)
        self.assertEqual(anchor[0], 0)
        np.testing.assert_allclose(anchor[1], [0.5, 0.2, 0.3])

    def test_ref_follows_target_triangle_and_excludes_inactive_frames(self):
        left = np.array([CUBE[:3] + [0, 0, z] for z in (-0.002, -0.6, -0.012)])
        # The scaled object maps the source anchor to (.6, .6, 0). Its closest
        # point on the hand is (.5, .5, z), despite an unused vertex at the anchor.
        left = np.concatenate([left, np.tile([0.6, 0.6, 0], (3, 1, 1))], axis=1)
        streams = (Frames(left), Frames(left))
        flags = [[1, 0], [0, 0], [1, 0]]
        _, ref, depth = robot_measurements(CUBE * 2, FACES, streams, HANDS, flags,
                                           [(0, [0.4, 0.3, 0.3]), None])
        self.assertAlmostEqual(ref, np.percentile(np.sqrt([20000 + 4, 20000 + 144]), 95))
        self.assertEqual(depth, 0)
        for stream in streams:
            self.assertEqual(stream.read, [0, 1, 2])

    def test_depth_uses_all_vertices_and_both_hands_even_without_contact(self):
        left = np.full((2, 1025, 3), 0.5)
        left[:, :, 2] = -0.02
        left[0, 1023, 2] = 0.1  # Omitted from 1,024 evenly spaced gap samples.
        right = np.array([CUBE[:3] + [0.2, 0.2, z] for z in (0.02, 0.05)])
        gaps, ref, depth = robot_measurements(CUBE, FACES, (left, right), HANDS,
                                              np.zeros((2, 2)), [None, None])
        np.testing.assert_allclose(gaps[:, 0], 20)
        self.assertIsNone(ref)
        self.assertAlmostEqual(depth, np.percentile([100, 0, 20, 50], 95))

    def test_open_and_dented_objects_still_allow_surface_metrics(self):
        v = np.vstack([CUBE, [0.5, 0.5, 0.8]])
        dented = np.vstack([FACES[:2], FACES[4:], [[4, 6, 8], [6, 7, 8], [7, 5, 8], [5, 4, 8]]])
        for f in (FACES[:-1], dented):
            with self.subTest(faces=len(f)):
                hand = (CUBE[:3] - [0, 0, 0.01])[None]
                gaps, ref, depth = robot_measurements(v, f, (hand, hand), HANDS, [[1, 0]],
                                                      [(0, [0.5, 0.25, 0.25]), None])
                self.assertIsNone(depth)
                np.testing.assert_allclose(gaps, 10)
                self.assertAlmostEqual(ref, 10)

    def test_invalid_mesh_rejected_before_native_distance_query(self):
        hand = CUBE[None, :3]
        with self.assertRaises(ValueError):
            robot_measurements(CUBE, [[0, 1, 8]], (hand, hand), HANDS, [[0, 0]], [None, None])


if __name__ == "__main__":
    unittest.main()
