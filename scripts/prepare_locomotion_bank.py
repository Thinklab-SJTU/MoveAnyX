"""Import the sampled UE source assets via the common retarget source pipeline."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moveanyx.retarget import MotionSource, prepare_motion_source
from scripts.locomotion.ue_smplx import UESMPLXAdapter


def prepare(turns, terrain, model, output):
    turn_map = json.loads(turns.read_bytes())["actions"]
    clips = json.loads(terrain.read_bytes())["clips"]
    inputs = {k: clips[k] for k in ("walk", "idle", "stairs", "vault")}
    if inputs.keys() & turn_map.keys():
        raise ValueError("Turn and gait keys overlap")
    inputs.update({k: v["authored"] for k, v in turn_map.items()})
    adapter = UESMPLXAdapter()
    output.mkdir(exist_ok=False, parents=True)
    index = {}
    for name, clip in inputs.items():
        if not name.isidentifier():
            raise ValueError(f"Invalid clip identifier {name}")
        path = output / (name + ".json")
        path.write_text(json.dumps(clip, allow_nan=False), encoding="utf8")
        motion = MotionSource(path, adapter.format, metadata={"model": str(model.resolve(strict=True))})
        packet = prepare_motion_source(motion, output/"canonical"/name, adapters={adapter.format: adapter})
        receipt = json.loads(packet.receipt.read_bytes())
        if abs((receipt["frames"]-1)/receipt["fps"] - clip["duration_seconds"]) > 1.e-4:
            raise ValueError(f"Canonical clock mismatch on {name}")
        index[name] = dict(path=packet.path.relative_to(output.resolve()).as_posix(), frames=receipt["frames"],
                           sha=receipt["canonical"]["sha256"], turn=name in turn_map)
    (output/"index.json").write_text(json.dumps(index, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("turns", "terrain", "model", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
