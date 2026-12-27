"""Extract a Mixamo FBX and fit canonical SMPL-X motion."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixamo_fbx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smpl-model", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--foot-contact", action="store_true")
    parser.add_argument("--ground-offset", type=float, default=0.0)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()

    output = args.output.resolve()
    receipt = output.with_suffix(".preparation.json")
    if output.suffix.lower() != ".npz" or output.exists() or receipt.exists():
        parser.error("Choose a new .npz output path")

    source, model, blender = (path.resolve(strict=True) for path in
                              (args.mixamo_fbx, args.smpl_model, args.blender))
    work = args.work_dir.resolve()
    work.mkdir(parents=True)
    helper = Path(__file__).resolve().parent
    extract, fit, normalize = (helper / name for name in (
        "dump_positions.py", "fit_mixamo_to_smpl.py", "convert_to_amass.py",
    ))
    joints = work / "dump_data.npz"
    parameters = work / "smpl_fitted_params.npz"
    canonical = work / "mixamo_fitted_amass.npz"

    extract_command = [str(blender), "--background", "--python-exit-code", "1", "--python",
                       str(extract), "--", str(source), str(joints), "--gender=neutral"]
    fit_command = [sys.executable, str(fit), str(joints), str(model), str(work),
                   f"--device={args.device}"]
    if args.foot_contact:
        fit_command.append("--foot-contact")
    if args.ground_offset > 0:
        fit_command.append(f"--ground-offset={args.ground_offset}")
    normalize_command = [sys.executable, str(normalize), str(parameters), str(canonical)]
    commands = [extract_command, fit_command, normalize_command]

    # Verify each stage before passing its output to the next one.
    for command, result in zip(commands, (joints, parameters, canonical), strict=True):
        subprocess.run(command, check=True)
        if not result.is_file():
            raise FileNotFoundError(result)

    output.parent.mkdir(parents=True, exist_ok=True)
    with canonical.open("rb") as original, output.open("xb") as target:
        shutil.copyfileobj(original, target)
    history = {"commands": commands, "sha256": {
        str(path): digest(path) for path in (source, model, extract, fit, normalize, output)
    }}
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
