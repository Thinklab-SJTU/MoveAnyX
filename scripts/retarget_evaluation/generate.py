"""Generate baseline and refined poses by calling the standard MoveAnyX backend."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.retarget import MotionSource, RetargetRequest, retarget_motion
from .prepare_sources import load_sources, sha256
from .reproduce import HERE, RIGS


def target_track(sample, task):
    """Scale about the supporting surface, then apply the prescribed displacement."""
    pos = sample["object_pos"].copy()
    up = Rotation.from_quat(sample["object_quat_xyzw"]).as_matrix()[:, 2]
    pos[:, 2] += (1 - task["scale"]) * (up @ sample["object_vertices"].T).min(axis=1)
    delta = np.asarray(task["delta"])
    pos += delta if task["envelope"] is None else np.asarray(task["envelope"])[:, None] * delta
    return pos


def generate(args, key, spec, body, condition, task):
    src = args.sources / key
    receipt = json.loads((src / "source_receipt.json").read_bytes())
    if receipt["source"] != key or receipt["spec"] != spec:
        raise ValueError(f"Source registration mismatch for {key}")
    for file, digest in receipt["output_sha256"].items():
        if sha256(src / file) != digest:
            raise ValueError(f"Changed source artifact: {key}/{file}")
    with np.load(src / "adapter/hiphi/source_sampled.npz", allow_pickle=False) as sample:
        pos = target_track(sample, task)
    name = f"{key}__{body}__{condition}"
    source = MotionSource(src / "canonical.npz", "smplx-npz", metadata={"model": args.model})
    options = dict(assets=args.bindings, target_position_m=pos,
                   scale=task["scale"], phase_boundaries=spec["phase_boundaries"])
    result = retarget_motion(RetargetRequest(source, body, args.output / "runs" / name,
                                             options=options, cache=False))
    # Omit the side-by-side replay offset on both the skeleton and the prop.
    offset = np.asarray(result.diagnostics["display_offset_cm"])
    hashes = {"manifest": sha256(result.manifest_path)}
    for method, artifact in (("baseline", "projection"), ("current", "poses")):
        with np.load(result.artifacts[artifact], allow_pickle=False) as data:
            packet = dict(data)
        packet["world"][..., :3] -= offset
        packet["objects"][:, :3] -= offset
        output = args.output / method / "poses" / name / "poses.npz"
        output.parent.mkdir(parents=True, exist_ok=False)
        with output.open("xb") as stream:
            np.savez_compressed(stream, **packet)
        hashes[method] = sha256(output)
    (result.output_dir / "evaluation.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources", "model", "bindings", "solver", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--task", help="One source__rig__condition, for a smoke test or worker")
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    sys.path.insert(0, str(solver))
    os.environ.setdefault("HOI_RETARGET_ASSETS", str(solver / "assets"))
    specs = load_sources()
    plan = json.loads((HERE / "tasks.json").read_bytes())
    jobs = [(key, rig, condition) for key in specs for rig in RIGS for condition in plan[key]
            if not args.task or args.task == f"{key}__{rig}__{condition}"]
    if not jobs or (not args.task and len(jobs) != 1146):
        parser.error("Invalid task or incomplete registered plan")
    for index, (key, rig, condition) in enumerate(jobs, 1):
        print(f"{index}/{len(jobs)} {key}__{rig}__{condition}", flush=True)
        generate(args, key, specs[key], rig, condition, plan[key][condition])


if __name__ == "__main__":
    main()
