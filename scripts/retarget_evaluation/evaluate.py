"""Score one registered pose pair or the full main experiment from a new run."""

import argparse
import base64
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.retarget.hand_fit.bindings import load_skins
from . import geometry, reproduce
from .prepare_sources import load_sources, sha256


HERE = Path(__file__).parent
CM_TO_M = np.array([0.01, -0.01, 0.01])
REFLECT = np.diag([1., -1., 1.])


def read(path):
    return json.loads(path.read_bytes())


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measure_source(root, key, spec, dominant):
    """Derive both timing and anchors before looking at any method's outputs."""
    receipt = read(root / "source_receipt.json")
    if receipt["source"] != key or receipt["spec"] != spec:
        raise ValueError(f"Source identity mismatch for {key}")
    fit = root / "adapter/hiphi"
    for filename in ("source_vertices.npy", "source_sampled.npz", "conversion.json"):
        if sha256(fit / filename) != receipt["output_sha256"]["adapter/hiphi/" + filename]:
            raise ValueError(f"Source data changed for {key}/{filename}")
    report = read(fit / "conversion.json")
    if "fit_reused" in report or not report["source_adaptation_passed"]:
        raise ValueError(f"Expected a successful fresh source fit for {key}")
    with np.load(fit / "source_sampled.npz", allow_pickle=False) as z:
        clock, names = z["time_seconds"], z["joint_names"].tolist()
        pos, angles = z["object_pos"], z["object_quat_xyzw"]
        rotation = Rotation.from_quat(angles).as_matrix()
        vertices, faces = z["object_vertices"], z["object_faces"]
        joints = (z["positions"] - pos[:, None]) @ rotation
    np.testing.assert_allclose(clock, spec["start_seconds"] + np.arange(spec["frames"]) / 30,
                               atol=1e-8, rtol=0)
    skin = np.load(fit / "source_vertices.npy", mmap_mode="r", allow_pickle=False)
    if skin.shape != (len(clock), len(dominant), 3):
        raise ValueError("Expected the fitted SMPL-X vertex order")
    hands, fingers = [], []
    for j, side in enumerate(("Left", "Right")):
        # SMPL-X 20/21 are wrists, 25:40 and 40:55 are the finger joints.
        first = 25 + j * 15
        keep = (dominant == 20 + j) | ((dominant >= first) & (dominant < first + 15))
        hands.append((skin[:, keep] - pos[:, None]) @ rotation)
        ids = [i for i, name in enumerate(names) if name.startswith(side + "Hand")
               and any(part in name for part in ("Thumb", "Index", "Middle", "Ring", "Pinky"))]
        fingers.append(joints[:, ids])
    phase = spec["phase_start_seconds"]
    ref = len(clock) // 2 if phase is None else int(np.argmin(abs(clock - phase)))
    gaps, anchors = geometry.source_measurements(vertices, faces, hands, np.stack(fingers, axis=1), ref)
    return dict(vertices=vertices, faces=faces, pos=pos, rotation=rotation, anchors=anchors,
                gaps=gaps, flags=gaps <= reproduce.SOURCE_MM)


def check_object(src, task, objects):
    """Object movement and scale belong to the protocol and are fixed across methods."""
    scale = task["scale"]
    expected = src["pos"].copy()
    expected[:, 2] += (1 - scale) * (src["rotation"][:, 2] @ src["vertices"].T).min(axis=1)
    delta = np.asarray(task["delta"])
    expected += delta if task["envelope"] is None else np.asarray(task["envelope"])[:, None] * delta
    pos = objects[:, :3] * CM_TO_M
    rot = REFLECT @ Rotation.from_quat(objects[:, 3:7]).as_matrix() @ REFLECT
    np.testing.assert_allclose(objects[:, 7:10], 1, atol=1e-7, rtol=0)
    np.testing.assert_allclose(pos, expected, atol=2e-5, rtol=0)
    np.testing.assert_allclose(rot, src["rotation"], atol=2e-5, rtol=0)
    return pos, rot


class LocalHand:
    """Skin only one frame at a time, including all triangles for Ref and Depth."""

    def __init__(self, skin, world, pos, rotation):
        self.skin, self.world = skin, world
        self.pos, self.rotation = pos, rotation
        self.shape = (len(world), len(skin.ids), 3)

    def __getitem__(self, frame):
        return (self.skin.points(self.world[frame]) - self.pos[frame]) @ self.rotation[frame]


@lru_cache(maxsize=3)
def skins(path, names):
    return load_skins(path, names)


def measure_pose(path, binding, src, task):
    n = len(src["flags"])
    with np.load(path, allow_pickle=False) as z:
        names = tuple(z["names"].tolist())
        world, objects = z["world"], z["objects"]
        for name in ("source_frames", "blend_frames"):
            np.testing.assert_array_equal(z[name], np.arange(n))
        if z["blend_alpha"].shape != (n,) or z["blend_alpha"].any():
            raise ValueError(f"Expected original clock without frame blending: {path}")
    if (world.shape != (n, len(names), 10) or objects.shape != (n, 10) or len(set(names)) != len(names)
            or not np.isfinite(world).all() or not np.isfinite(objects).all()):
        raise ValueError(f"Invalid pose packet: {path}")
    pos, rot = check_object(src, task, objects)
    pair = skins(binding, names)
    hands = [LocalHand(skin, world, pos, rot) for skin in pair]
    gaps, ref, depth = geometry.robot_measurements(
        src["vertices"] * task["scale"], src["faces"], hands, [skin.faces for skin in pair],
        src["flags"], src["anchors"])
    bits = np.packbits(gaps <= reproduce.ROBOT_MM)
    return dict(robot_contacts_b64=base64.b64encode(bits).decode(), Ref=ref, Depth=depth)


def score(args):
    specs, tasks, rigs = load_sources(), read(HERE / "tasks.json"), read(HERE / "rigs.json")
    jobs = [(key, body, condition) for key in specs for body in rigs for condition in tasks[key]
            if not args.task or args.task == f"{key}__{body}__{condition}"]
    if not jobs or (not args.task and len(jobs) != 1146):
        raise ValueError("Invalid task ID or incomplete experiment plan")
    if geometry.SOURCE_MM != reproduce.SOURCE_MM:
        raise ValueError("Inconsistent source thresholds")
    model_sha = sha256(args.model)
    with np.load(args.model, allow_pickle=False) as model:
        dominant = model["weights"].argmax(axis=1)
    args.output.mkdir(parents=True, exist_ok=False)
    sources, measurements, scores = [], [], []
    hashes = {"model": model_sha, "bindings": {}, "sources": {}, "poses": {}}
    last = None
    for i, (key, body, condition) in enumerate(jobs, 1):
        spec, task = specs[key], tasks[key][condition]
        if key != last:
            if model_sha != spec["model_sha"]:
                raise ValueError("Wrong SMPL-X model")
            src = measure_source(args.sources / key, key, spec, dominant)
            hashes["sources"][key] = sha256(args.sources / key / "source_receipt.json")
            gaps = src["gaps"].ravel().tolist()
            sources.append(dict(source=key, raw=spec["raw"], frames=spec["frames"],
                                start_seconds=spec["start_seconds"], seconds=spec["seconds"],
                                gaps_mm=" ".join(map(str, gaps))))
            last = key
        name = f"{key}__{body}__{condition}"
        binding = args.bindings / body / "binding.json"
        if not binding.exists():
            from moveanyx.retarget.refinement.profiles import load_profile
            binding = load_profile(body, args.bindings).path("binding")
        if body not in hashes["bindings"]:
            info = read(binding)
            files = [val for side in ("left", "right") for k, val in info[side].items()
                     if k.endswith("_file")]
            hashes["bindings"][body] = {f: sha256(binding.parent / f) for f in ["binding.json", *files]}
        hashes["poses"][name] = {}
        for method in reproduce.MAIN:
            path = args.poses / method / "poses" / name / "poses.npz"
            hashes["poses"][name][method] = sha256(path)
            row = measure_pose(path, binding, src, task)
            ids = dict(source=key, rig=body, condition=condition, method=method)
            measurements.append({**ids, **row})
            contact = reproduce.contact_metrics(gaps, row["robot_contacts_b64"])
            scores.append(dict(**ids, **contact, Ref=row["Ref"], Depth=row["Depth"]))
        print(f"{i}/{len(jobs)} {name}", flush=True)
    write_rows(args.output / "source_gaps.csv", sources)
    write_rows(args.output / "measurements.csv", measurements)
    write_rows(args.output / "task_metrics.csv", scores)
    if not args.task:
        write_rows(args.output / "scores.csv", reproduce.compute(args.output))
    (args.output / "lineage.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources", "poses", "model", "bindings", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--main-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--task", help="Score one source__rig__condition without computing averages")
    score(parser.parse_args())
