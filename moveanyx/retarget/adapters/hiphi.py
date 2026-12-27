"""HiPHI source extraction ends after the existing human fit."""
from pathlib import Path

from ..base import MotionSource
from moveanyx.retarget.hiphi.hiphi_pipeline import HiphiRetargetConfig, HiphiRetargetExecutor
from ..smplx_parameters import FLAT_MEAN_HANDS
from .base import AdaptedMotion, MotionSourceAdapter


class HiPHIAdapter(MotionSourceAdapter):
    format = "hiphi-bvh"
    required_options = ("mesh", "model", "start_seconds", "seconds")

    def adapt(self, source: MotionSource, work_dir: Path) -> AdaptedMotion:
        options = source.metadata
        raw = source.path
        if raw.is_file() and raw.name != "motion_actor.bvh":
            raise ValueError("HiPHI requires a package directory or its motion_actor.bvh")
        sample = raw.parent if raw.is_file() else raw
        settings = HiphiRetargetConfig(
            sample=sample, mesh=Path(options["mesh"]), model=Path(options["model"]),
            output=work_dir / "hiphi", stage="fit",
            start_seconds=float(options["start_seconds"]), seconds=float(options["seconds"]),
            iterations=int(options.get("iterations", 60)),
            resume_fit=Path(options["resume_fit"]) if options.get("resume_fit") else None,
        )
        result = HiphiRetargetExecutor.from_environment().run(settings)
        if not result.report.get("source_adaptation_passed"):
            raise ValueError("HiPHI source fitting failed its quality checks")
        return AdaptedMotion(result.output / "smplx_fitted.npz", FLAT_MEAN_HANDS,
                             result.output / "conversion.json")
