"""Analytic checks for the pose reader, skinning and main table protocol."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import evaluate, reproduce


class PoseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.binding = root / "binding.json"
        self.path = root / "poses.npz"
        # Skin indices are deliberately in the opposite order to world bones.
        binding = {"skin_bones": [{"name": "b"}, {"name": "a"}]}
        for side, index in (("left", 1), ("right", 0)):
            hand = binding[side] = dict(vertices=3, influences_per_vertex=1)
            for field, dtype, values in (
                ("influence_bones", "<i4", [index] * 3),
                ("influence_weights", "<f4", [1] * 3),
                ("influence_local_positions", "<f4", [[0, 0, 0], [3, 0, 0], [0, -3, 0]]),
                ("triangles", "<i4", [0, 1, 2]),
            ):
                filename = f"{side}_{field}.bin"
                np.asarray(values, dtype=dtype).tofile(root / filename)
                hand[field + "_file"] = filename
        self.binding.write_text(json.dumps(binding), encoding="utf-8")

        n = 12
        frame = np.arange(n)
        vertices = np.array([[0, 0, -.02], [.1, 0, -.02], [0, .1, -.02], [0, 0, .08]])
        faces = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]])
        pos = np.tile([.2, -.3, .8], (n, 1))
        pos[:, 0] += frame * .01
        rot = np.tile([[0, -1, 0], [1, 0, 0], [0, 0, 1]], (n, 1, 1))
        self.src = dict(vertices=vertices, faces=faces, pos=pos, rotation=rot,
                        flags=np.tile([True, False], (n, 1)), anchors=[(0, [.6, .2, .2]), None])
        self.task = dict(scale=1.25, delta=[0, .05, 0], envelope=None)
        # UE centimetres, reflected Y, -90 degree yaw. Scaling the tetrahedron
        # lowers its bottom by 5 mm, so the protocol raises its origin by 5 mm.
        obj = np.tile([20., 25., 80.5, 0, 0, -2**-.5, 2**-.5, 1, 1, 1], (n, 1))
        obj[:, 0] += frame
        world = np.repeat(obj[:, None], 2, axis=1)
        world[:, :, :2] -= 1.5
        world[:, :, 2] -= [3.1, 4.5]  # Hands 6 and 20 mm below the scaled face.
        self.data = dict(names=["a", "b"], world=world, objects=obj,
                         source_frames=frame, blend_frames=frame, blend_alpha=np.zeros(n))

    def score(self, **changes):
        np.savez(self.path, **(self.data | changes))
        return evaluate.measure_pose(self.path, self.binding, self.src, self.task)

    def test_scaled_moving_object_and_skinned_triangle(self):
        metrics = self.score()
        self.assertAlmostEqual(metrics["Ref"], 6)
        self.assertAlmostEqual(metrics["Depth"], 0)
        timing = reproduce.contact_metrics([15, 16] * 12, metrics["robot_contacts_b64"])
        self.assertEqual(timing, {"F10": 1})
        self.assertEqual(base64.b64decode(metrics["robot_contacts_b64"]), bytes([0xaa] * 3))

    def test_reject_time_or_blend_mismatch(self):
        for field in ("source_frames", "blend_frames", "blend_alpha"):
            with self.subTest(field=field), self.assertRaises((AssertionError, ValueError)):
                self.score(**{field: self.data[field] + 1})

    def test_reject_displaced_rotated_or_rescaled_object(self):
        for column in (1, 5, 7):
            objects = self.data["objects"].copy()
            objects[3, column] += .1
            with self.subTest(column=column), self.assertRaises((AssertionError, ValueError)):
                self.score(objects=objects)


class ProtocolTests(unittest.TestCase):
    def test_main_table_layout(self):
        rows = list(reproduce.read_csv(reproduce.HERE / "expected.csv"))
        keys = [(int(r["table"]), r["rig"], r["method"], r["condition"], r["metric"]) for r in rows]
        self.assertEqual(len(keys), 54)
        self.assertCountEqual(keys, reproduce.layout())

    def test_contact_threshold_counts_false_positives_and_misses(self):
        gaps = [15, 15.001, 0, 20, 20, 20]
        # Source contacts 101000 and measured contacts 110000.
        for packet in (bytes([0xc0]), np.packbits([0] * 6 + [1, 1, 0, 0, 0, 0] + [1] * 6)):
            result = reproduce.contact_metrics(gaps, base64.b64encode(packet))
            self.assertEqual(result, {"F10": 0.5})
        with self.assertRaises(ValueError):
            reproduce.contact_metrics(gaps, base64.b64encode(bytes([0xc1])))

    def test_missing_measurements_never_use_reference_scores(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            reproduce.compute(tmp)


if __name__ == "__main__":
    unittest.main()
