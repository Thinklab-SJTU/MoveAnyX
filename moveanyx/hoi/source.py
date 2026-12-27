"""Prepare a fresh HOI reference with the task's actual object geometry.

The source adapter and retarget solver are the current shared implementations.
This module supplies the task geometry and chooses their execution environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from moveanyx.retarget.hiphi.hiphi_pipeline import HiphiRetargetConfig, HiphiRetargetExecutor, HiphiRetargetResult


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_task_source(config: HiphiRetargetConfig) -> HiphiRetargetResult:
    """Use the current adapter and existing explicit-target contact conversion."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from hoi_retarget.config import ProjectionConfig
    from hoi_retarget.gmr.motion_retarget import GeneralMotionRetargeting
    from hoi_retarget.retargeting.object_scaling import apply_object_scaling
    from moveanyx.retarget import MotionSource, prepare_motion_source
    from moveanyx.retarget.hiphi import hiphi_pipeline

    config.validate()
    if config.stage != "convert" or config.resume_fit is not None:
        raise ValueError("An HOI task requires a fresh complete source conversion")
    root = Path(config.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    prepared = prepare_motion_source(MotionSource(config.sample, "hiphi-bvh", metadata=dict(
        mesh=str(config.mesh), model=str(config.model), start_seconds=config.start_seconds,
        seconds=config.seconds, iterations=config.iterations)), root / "source")
    fit = prepared.path.parent / "adapter/hiphi"
    report = json.loads((fit / "conversion.json").read_text(encoding="utf-8"))

    def publish(source, destination):
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    for name in ("source_sampled.npz", "fit_errors.npz", "source_vertices.npy"):
        publish(fit / name, root / name)
    publish(prepared.path, root / "smplx_fitted.npz")
    report["source_preparation"] = dict(path=str(prepared.receipt), sha256=_sha(prepared.receipt),
                                       canonical_sha256=_sha(prepared.path))
    report["fit_artifact_sha256"]["smplx_fitted.npz"] = _sha(prepared.path)
    with np.load(root / "source_sampled.npz", allow_pickle=False) as data:
        sample = dict(data)
    from moveanyx.retarget.refinement.pipeline import fitted_body

    body, fitted, parameters = fitted_body(root, config.model)
    mesh = np.load(root / "source_vertices.npy", allow_pickle=False)

    metadata = report["metadata"]
    calibration = GeneralMotionRetargeting(src_human="smplx", tgt_robot="unitree_g1",
        actual_human_height=metadata["actor_metadata"]["height_cm"] * .01, verbose=False)
    root_scale = float(calibration.human_scale_table[calibration.human_root_name])
    positions, rotations = sample["object_pos"], sample["object_quat_xyzw"]
    vertices = sample["object_vertices"]
    bottom_origin = -(Rotation.from_quat(rotations).as_matrix()[:, 2] @ vertices.T).min(axis=1)
    settings = ProjectionConfig().object
    target, _ = apply_object_scaling(dict(object_pos=positions, object_min_height_per_frame=bottom_origin,
                                         fps=30.), False, True, root_scale,
                                     smooth_window=settings.traj_smooth_window,
                                     ground_contact_tol=settings.ground_contact_tol)
    track = np.asarray(target["object_pos"]).copy()
    np.savez_compressed(root / "task_geometry.npz", positions_m=track,
                        geometry_scale=1., trajectory_scale=root_scale)
    report["hoi_nav_explicit_task_geometry"] = dict(task_scale=1., trajectory_scale=root_scale,
        packet_sha256=_sha(root / "task_geometry.npz"), implementation_sha256=_sha(Path(__file__)))
    try:
        hiphi_pipeline.convert(root, report, body, fitted, parameters, mesh, sample["positions"],
            sample["joint_names"].tolist(), positions, rotations, vertices, sample["object_faces"],
            metadata, explicit_target=(track, 1.))
        if not np.isclose(report["object_scale"], 1.):
            raise ValueError("The retargeted mesh differs from the physical task geometry")
    except Exception as error:
        report["error"] = repr(error)
        raise
    finally:
        (root / "conversion.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return HiphiRetargetResult(root, report)


def run_task_source(config: HiphiRetargetConfig, executor: HiphiRetargetExecutor) -> HiphiRetargetResult:
    """Launch the task conversion in the same configured retarget environment."""
    config.validate()
    if config.stage != "convert" or config.resume_fit is not None:
        raise ValueError("An HOI task requires a fresh complete source conversion")
    output = Path(config.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    framework = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    wsl = executor.wsl_distribution
    if wsl:
        executable = shutil.which("wsl.exe")
        if executable is None:
            raise RuntimeError("WSL execution requested but wsl.exe is unavailable")
        convert_path = executor._wsl_path
        command = [executable, "--distribution", wsl, "--exec", "env"]
        separator = ":"
        python = executor.wsl_python
    else:
        convert_path = lambda path: str(Path(path).expanduser().resolve())
        command = []
        separator = os.pathsep
        python = sys.executable

    def dependency(value):
        raw = str(value).replace("\\", "/")
        return raw if wsl and raw.startswith("/") and not raw.startswith("//") else convert_path(Path(value))

    roots = [convert_path(framework)]
    if executor.hoi_retarget_root is not None:
        roots.append(dependency(executor.hoi_retarget_root))
    if not wsl and environment.get("PYTHONPATH"):
        roots.append(environment["PYTHONPATH"])
    settings = {"PYTHONPATH": separator.join(roots)}
    if executor.hoi_retarget_root is not None:
        settings["MOVEANYX_HOI_RETARGET_ROOT"] = dependency(executor.hoi_retarget_root)
        settings["HOI_RETARGET_ASSETS"] = settings["MOVEANYX_HOI_RETARGET_ROOT"] + "/assets"
    if wsl and environment.get("MOVEANYX_RETARGET_ASSETS"):
        settings["MOVEANYX_RETARGET_ASSETS"] = dependency(environment["MOVEANYX_RETARGET_ASSETS"])
    if executor.assets_path is not None:
        settings["HOI_RETARGET_ASSETS"] = dependency(executor.assets_path)
    # The adapter is invoked inside the selected solver runtime and fits there.
    # Its own executor must not start a second, nested WSL instance.
    for name in ("MOVEANYX_HIPHI_WSL_DISTRO", "MOVEANYX_HOI_RETARGET_WSL_DISTRO"):
        if wsl:
            command.extend(["-u", name])
        environment.pop(name, None)
    if wsl:
        command.extend(f"{key}={value}" for key, value in settings.items())
    else:
        environment.update(settings)
    command.extend([python, "-m", "moveanyx.hoi.source", "--sample", convert_path(Path(config.sample)),
                    "--mesh", convert_path(Path(config.mesh)), "--model", convert_path(Path(config.model)),
                    "--output", convert_path(output), "--start-seconds", str(config.start_seconds),
                    "--seconds", str(config.seconds), "--iterations", str(config.iterations)])
    log = output.with_suffix(".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", encoding="utf-8") as stream:
        stream.write("$ " + subprocess.list2cmdline(command) + "\n\n")
        stream.flush()
        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                   cwd=framework, env=environment, check=False)
    if completed.returncode:
        raise RuntimeError(f"HOI task source conversion exited with {completed.returncode}; see {log}")
    return HiphiRetargetResult(output, json.loads((output / "conversion.json").read_text(encoding="utf-8")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sample", "mesh", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start-seconds", type=float, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--iterations", type=int, default=60)
    convert_task_source(HiphiRetargetConfig(**vars(parser.parse_args()), stage="convert"))


if __name__ == "__main__":
    main()
