"""Check the boundary between legacy G1 and named articulation replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from moveanyx.backend.isaac import IsaacBackend, IsaacHumanoidConfig
from moveanyx.replay.tracks import paired_contact_model, resolve_replay_track


def paired(embodiment, **setup):
    return {"skeletal_replay": {
        "source": {"embodiment": "smplx", "mesh": "human", "animation": "human_walk"},
        "target": {"embodiment": embodiment, "mesh": "robot", "animation": "walk", **setup},
    }}


class ReplayEmbodimentTests(TestCase):
    def test_g1_hinge_layout_requires_g1_target(self):
        manifest = paired("a3_t3", contact_model="g1_29dof")
        with self.assertRaisesRegex(ValueError, "G1 target"):
            paired_contact_model(manifest, "target")
        self.assertEqual(paired_contact_model(paired("a3_t3"), "target"), "skeletal_landmarks")
        self.assertEqual(paired_contact_model({}, "target"), "g1_29dof")

    def test_named_non_g1_cannot_select_the_legacy_stream(self):
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "g1_replay.json"
            manifest.write_text(json.dumps(paired("a3_t3", use_legacy_adapter=True)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "G1 target"):
                resolve_replay_track(manifest, "a3_t3")

    def test_isaac_rejects_g1_stream_on_another_robot(self):
        client = Mock()
        client.request.return_value = {"identifier": "replay"}
        backend = IsaacBackend(client=client)
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "g1_replay.json"
            manifest.write_text(json.dumps(paired("g1", use_legacy_adapter=True)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "G1 robot configuration"):
                backend.spawn_hoi_nav_replay(
                    manifest, "g1", humanoid_config=IsaacHumanoidConfig(robot="unitree_h2"),
                )
            client.request.assert_not_called()
            backend.spawn_hoi_nav_replay(
                manifest, "g1", humanoid_config=IsaacHumanoidConfig(robot="unitree_g1_29dof"),
            )
            client.request.assert_called_once()
