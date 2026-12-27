"""Small routing and coordinate checks, independent of the optional solver stack."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from moveanyx.retarget import MotionSource, MoveAnyXBackend, RetargetRequest, retarget_motion
from moveanyx.retarget.refinement.backend import prepared_interaction
from moveanyx.retarget.refinement.observations import phased
from moveanyx.retarget.refinement.pipeline import object_track
from moveanyx.retarget.refinement.profiles import load_profile
from scripts.retarget_evaluation.generate import target_track


class ContactDefaults(TestCase):
    def test_implicit_and_explicit_dispatch(self):
        request = RetargetRequest(MotionSource(Path("take"), "hiphi-bvh"), "body", Path("run"))
        with patch.object(MoveAnyXBackend, "retarget", autospec=True) as execute:
            retarget_motion(request)
            self.assertIsInstance(execute.call_args.args[0], MoveAnyXBackend)
            self.assertIs(execute.call_args.args[1], request)
        custom = MoveAnyXBackend()
        with patch.object(custom, "retarget") as execute:
            retarget_motion(request, backend=custom)
            execute.assert_called_once_with(request)

    def test_no_silent_fallback_on_missing_assets(self):
        with TemporaryDirectory() as directory:
            src = MotionSource(Path(directory), "hiphi-bvh", metadata={"model": __file__})
            request = RetargetRequest(src, "unknown", Path(directory) / "run", options={"assets": directory})
            with self.assertRaisesRegex(FileNotFoundError, "profiles.json"):
                retarget_motion(request)
            self.assertFalse(request.output_dir.exists())

    def test_receipt_and_registry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "example.npz"
            self.assertFalse(prepared_interaction(path))
            receipt = root / "preparation.json"
            data = dict(format="amass", canonical=dict(path=str(path)))
            receipt.write_text(json.dumps(data))
            self.assertFalse(prepared_interaction(path))
            data["format"] = "hiphi-bvh"
            receipt.write_text(json.dumps(data))
            self.assertTrue(prepared_interaction(path))
            self.assertFalse(prepared_interaction(root / "other.npz"))
            registry = dict(profiles={"robot": {"kind": "joint"}}, aliases={"test": "robot"})
            (root / "profiles.json").write_text(json.dumps(registry))
            self.assertEqual(load_profile("test", root).name, "robot")
            with self.assertRaises(ValueError):
                load_profile("unregistered", root)

    def test_phase_clock(self):
        source = dict(time_seconds=1 + np.arange(6) / 30)
        mask = np.zeros((6, 2), bool)
        mask[2:4, 1] = True
        obs = dict(inference_flags=mask)
        result = phased(source, obs)
        np.testing.assert_allclose(result["phase_boundaries"], 1 + np.array([0, 2, 4, 6]) / 30)
        authored = [1., 1.05, 1.15, 1.2]
        np.testing.assert_array_equal(phased(source, obs, authored)["phase_boundaries"], authored)
        with self.assertRaises(ValueError):
            phased(source, obs, [0., 1.05, 1.15, 1.2])

    def test_target_transform(self):
        src = dict(object_pos=np.array([[1., 2., .5], [1., 2., .5]]),
                   object_quat_xyzw=np.tile([0., 0., 0., 1.], (2, 1)),
                   object_vertices=np.array([[0., 0., -.5], [0., 0., .3]]))
        task = dict(scale=1.25, envelope=[0, 1], delta=[0., .2, 0.])
        pos = target_track(src, task)
        result = object_track(pos, src["object_quat_xyzw"], [0, 300, 0])
        np.testing.assert_allclose(result[:, :3], [[100., 100., 62.5], [100., 80., 62.5]])
        np.testing.assert_array_equal(src["object_pos"], [[1., 2., .5], [1., 2., .5]])
        np.testing.assert_array_equal(result[:, 7:], np.ones((2, 3)))
