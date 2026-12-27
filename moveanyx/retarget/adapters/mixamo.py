"""Mixamo FBX extraction and human-only fitting via the Blender pipeline."""
from pathlib import Path
import subprocess
import sys

from ..base import MotionSource
from .base import AdaptedMotion, MotionSourceAdapter


class MixamoAdapter(MotionSourceAdapter):
    format = "mixamo-fbx"
    required_options = ("blender", "model")

    def adapt(self, source: MotionSource, work_dir: Path) -> AdaptedMotion:
        if source.path.suffix.lower() != ".fbx":
            raise ValueError("Mixamo adapter requires an FBX file")
        options = source.metadata
        script = Path(__file__).with_name("_mixamo") / "run_pipeline.py"
        output = work_dir / "mixamo.npz"
        command = [
            str(options.get("python_executable", sys.executable)), str(script), str(source.path), str(output),
            "--blender", str(options["blender"]), "--smpl-model", str(options["model"]),
            "--device", str(options.get("device", "cpu")),
            "--work-dir", str(work_dir / "mixamo_work"),
        ]
        if options.get("foot_contact"):
            command.append("--foot-contact")
        if "ground_offset" in options:
            command.extend(["--ground-offset", str(float(options["ground_offset"]))])
        log = work_dir / "mixamo.log"
        with log.open("xb") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Mixamo source preparation failed ({result.returncode}); see {log}")
        return AdaptedMotion(output, receipt=output.with_suffix(".preparation.json"))
