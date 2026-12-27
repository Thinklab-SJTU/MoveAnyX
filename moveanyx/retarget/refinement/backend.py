"""Public entry point for fitted object interactions. No solver imports at import time."""
from dataclasses import replace
import json
from pathlib import Path

from ..base import (RetargetBackend, RetargetRequest, RetargetResult, RetargetStage,
                    RetargetStatus)


def prepared_interaction(path):
    """Identify the adapter by its receipt, never by an input filename or clip ID."""
    path = Path(path)
    receipt = path.parent / "preparation.json"
    if not receipt.is_file():
        return False
    data = json.loads(receipt.read_bytes())
    return data.get("format") == "hiphi-bvh" and path.name == Path(data["canonical"]["path"]).name


def verified_fit(canonical):
    from ..hiphi.hiphi_pipeline import sha256

    canonical = Path(canonical).resolve(strict=True)
    data = json.loads((canonical.parent / "preparation.json").read_bytes())
    fit = canonical.parent / "adapter" / "hiphi"
    if data["format"] != "hiphi-bvh" or data["fps"] != 30 or data["frame_range"] != [None, None]:
        raise ValueError("Fit the intended interaction window directly at 30 Hz")
    for field, path in (("canonical", canonical), ("adapted", fit / "smplx_fitted.npz"),
                        ("adapter_receipt", fit / "conversion.json")):
        if sha256(path) != data[field]["sha256"]:
            raise ValueError(f"Source preparation mismatch: {field}")
    return fit


class MoveAnyXBackend(RetargetBackend):
    """Contact projection and native refinement with immutable source observations."""

    name = "moveanyx"

    def supports(self, request: RetargetRequest) -> bool:
        return request.stage is RetargetStage.CONTACT and (
            request.source.format.lower() == "hiphi-bvh"
            or (request.source.format.lower() == "smplx-npz" and prepared_interaction(request.source.path)))

    def retarget(self, request: RetargetRequest) -> RetargetResult:
        from ..adapters import prepare_motion_source
        from ..hiphi.hiphi_pipeline import sha256
        from .pipeline import solve_prepared
        from .profiles import load_profile

        request.validate()
        if not self.supports(request):
            raise ValueError("Expected raw HiPHI or its complete adapter output")
        if request.objects or request.contacts:
            raise ValueError("The HiPHI adapter owns the mesh, track and source observations. "
                             "Use target_position_m for a changed target track.")
        options = dict(request.options)
        unknown = options.keys() - {"assets", "phase_boundaries", "target_position_m", "scale"}
        if unknown:
            raise ValueError(f"Unsupported contact options: {sorted(unknown)}")
        source = request.source
        model = Path(source.metadata["model"]).expanduser().resolve(strict=True)
        if source.metadata.get("resume_fit") or source.start_frame is not None or source.end_frame is not None:
            raise ValueError("Select a raw time window with start_seconds and seconds")
        if source.fps not in (None, 30):
            raise ValueError("The contact solver runs on a 30 Hz source clock")
        profile = load_profile(request.target, options.get("assets"))
        output = Path(request.output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
        if source.format.lower() == "hiphi-bvh":
            raw = replace(source, metadata={"iterations": 120, **source.metadata})
            canonical = prepare_motion_source(raw, output / "source").path
        else:
            canonical = Path(source.path).expanduser().resolve(strict=True)
        fit = verified_fit(canonical)
        folder = output / "native"
        solve_prepared(fit, model, profile.name, folder, assets=profile.root,
                       phase_boundaries=options.get("phase_boundaries"),
                       position=options.get("target_position_m"), scale=options.get("scale", 1.))
        manifest = output / "retarget.json"
        details = json.loads((folder / "refinement.json").read_bytes())
        files = dict(projection=folder / "projection" / "poses.npz",
                     poses=folder / "contact" / "poses.npz",
                     stages=folder / "stages.json", source=canonical.parent / "preparation.json",
                     observations=folder / "contact_candidates.npz")
        record = dict(backend=self.name, target=request.target, refinement=details,
                      files={name: str(path) for name, path in files.items()},
                      source_sha256=sha256(files["source"]),
                      measurements_sha256=sha256(fit / "source_sampled.npz"))
        manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return RetargetResult(self.name, request.target, request.stage, RetargetStatus.COMPLETED,
                              output, files["poses"], manifest, files, details)
