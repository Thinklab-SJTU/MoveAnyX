"""Verify the HiPHI inputs and fit fresh SMPL-X sources for retarget evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def load_sources():
    return json.loads(Path(__file__).with_name("sources.json").read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def check_inputs(spec, motion, mesh, model, checked):
    """Read each distinct file once during the input audit, including shared clips."""
    paths = {"bvh": motion / "motion_actor.bvh", "track": motion / spec["track"],
             "metadata": motion / "metadata.json", "mesh": mesh, "model": model}
    for name, path in paths.items():
        if path not in checked:
            checked[path] = sha256(path)
        if checked[path] != spec[name + "_sha"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
    obj = json.loads(paths["metadata"].read_bytes())["objects"][0]
    if obj["object_id"] != mesh.stem or (motion / obj["trajectory_path"]).resolve() != paths["track"].resolve():
        raise ValueError(f"Unexpected object or trajectory in {motion}")


def verify_output(key, spec, output):
    import numpy as np

    fit = output / "adapter" / "hiphi"
    report = json.loads((fit / "conversion.json").read_bytes())
    if "fit_reused" in report or not report["source_adaptation_passed"]:
        raise ValueError(f"{key} requires a successful fresh fit")
    for field, name in (("input", "bvh"), ("object_track", "track"), ("mesh", "mesh"), ("model", "model")):
        if report[field + "_sha256"] != spec[name + "_sha"]:
            raise ValueError(f"{key} was fitted with a different {name}")
    preparation = json.loads((output / "preparation.json").read_bytes())
    if preparation["frames"] != spec["frames"] or preparation["fps"] != 30:
        raise ValueError(f"{key} has an unexpected frame count or sample rate")
    expected = spec["start_seconds"] + np.arange(spec["frames"]) / 30
    with np.load(fit / "source_sampled.npz", allow_pickle=False) as sample:
        np.testing.assert_allclose(sample["time_seconds"], expected, rtol=0, atol=1e-8)
    files = [output / "canonical.npz", output / "preparation.json", fit / "conversion.json",
             fit / "source_sampled.npz", fit / "source_vertices.npy", fit / "smplx_fitted.npz",
             fit / "fit_errors.npz"]
    hashes = {path.relative_to(output).as_posix(): sha256(path) for path in files}
    for path in files[4:]:
        if hashes[path.relative_to(output).as_posix()] != report["fit_artifact_sha256"][path.name]:
            raise ValueError(f"Fit artifact changed during preparation: {path}")
    if hashes["canonical.npz"] != preparation["canonical"]["sha256"]:
        raise ValueError(f"Canonical clip changed during preparation: {key}")
    with (output / "source_receipt.json").open("x", encoding="utf-8") as stream:
        json.dump({"source": key, "spec": spec, "output_sha256": hashes}, stream, indent=2)
        stream.write("\n")


def main():
    sources = load_sources()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hiphi", required=True, type=Path, help="Directory containing motions/ and object_meshes/")
    parser.add_argument("--model", required=True, type=Path, help="Licensed neutral SMPL-X NPZ")
    parser.add_argument("--solver", type=Path, help="HOI-Retarget checkout")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--source", metavar="ID", help="Prepare just one registered clip")
    parser.add_argument("--check-only", action="store_true", help="Verify inputs without fitting or writing files")
    args = parser.parse_args()
    if args.source:
        if args.source not in sources:
            parser.error(f"Unknown source ID: {args.source}")
        sources = {args.source: sources[args.source]}
    if not args.check_only and (not args.output or not args.solver):
        parser.error("--solver and --output are required for fitting")
    hiphi = args.hiphi.expanduser().resolve(strict=True)
    model = args.model.expanduser().resolve(strict=True)
    checked, jobs = {}, []
    for key, spec in sources.items():
        motion = hiphi / "motions" / spec["raw"]
        mesh = hiphi / "object_meshes" / spec["mesh"]
        check_inputs(spec, motion, mesh, model, checked)
        jobs.append((key, spec, motion, mesh))
    print(f"Verified {len(checked)} input files for {len(jobs)} clips")
    if args.check_only:
        return

    os.environ["MOVEANYX_HOI_RETARGET_ROOT"] = str(args.solver.expanduser().resolve(strict=True))
    from moveanyx.retarget import MotionSource, prepare_motion_source

    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    for key, spec, motion, mesh in jobs:
        print(f"Fitting {key}", flush=True)
        options = {k: spec[k] for k in ("start_seconds", "seconds", "iterations")}
        options.update(mesh=str(mesh), model=str(model))
        source = MotionSource(motion, "hiphi-bvh", metadata=options)
        prepare_motion_source(source, root / key)
        verify_output(key, spec, root / key)


if __name__ == "__main__":
    main()
