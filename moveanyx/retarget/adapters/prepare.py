"""One registry and canonical writer for raw motion sources."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ..base import MotionSource
from ..smplx_parameters import load_smplx_parameters
from .amass import AMASSAdapter
from .base import AdaptedMotion, MotionSourceAdapter, PreparedMotionSource
from .bedlam2 import BEDLAM2Adapter
from .hiphi import HiPHIAdapter
from .mixamo import MixamoAdapter
from .smplx import SMPLXAdapter

BUILTIN_ADAPTERS = MappingProxyType({
    cls.format: cls()
    for cls in (SMPLXAdapter, AMASSAdapter, BEDLAM2Adapter, HiPHIAdapter, MixamoAdapter)
})


def _file_receipt(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def prepare_motion_source(
    source: MotionSource, output_dir: Path, *,
    adapters: Mapping[str, Callable[[MotionSource, Path], AdaptedMotion]] | None = None,
) -> PreparedMotionSource:
    """Adapt an input to the canonical SMPL-X retargeting contract.

    Adapters are keyed by explicit format, receive the input and a private
    work directory, and return a parameter NPZ. A call can supply additional
    adapters without mutating global state. Frame ranges refer to the adapted
    clip's timeline and use an exclusive end. An explicit fps declares its
    timing without resampling the frames.
    """
    source.validate()
    format_name = source.format.strip().lower()
    custom = {} if adapters is None else adapters
    adapter = custom.get(format_name, BUILTIN_ADAPTERS.get(format_name))
    if adapter is None:
        available = ", ".join(sorted(BUILTIN_ADAPTERS.keys() | custom.keys()))
        raise ValueError(f"No motion source adapter for {format_name!r}. Available: {available}")
    raw = Path(source.path).expanduser().resolve(strict=True)
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    work = root / "adapter"
    work.mkdir()
    normalized = MotionSource(raw, format_name, fps=source.fps, metadata=source.metadata)
    adapted = adapter(normalized, work)
    parameter_path = adapted.path.resolve(strict=True)
    basis = source.metadata.get("hand_pose_basis", adapted.hand_pose_basis)
    parameters = load_smplx_parameters(parameter_path, fps=source.fps, start=source.start_frame,
                                     end=source.end_frame, hand_pose_basis=basis)
    basis_in = (adapter.normalize_root(parameters, normalized)
                if isinstance(adapter, MotionSourceAdapter) else "unspecified")
    canonical = root / "canonical.npz"
    with canonical.open("xb") as stream:
        np.savez_compressed(stream, **parameters)
    receipt = root / "preparation.json"
    data = {
        "format": format_name,
        "input_coordinates": basis_in,
        "source": _file_receipt(raw) if raw.is_file() else {"path": str(raw)},
        "adapted": _file_receipt(parameter_path),
        "canonical": _file_receipt(canonical),
        "frames": len(parameters["trans"]),
        "frame_range": [source.start_frame, source.end_frame],
        "fps": float(parameters["mocap_frame_rate"]),
        "hand_pose_basis": str(parameters["hand_pose_basis"]),
    }
    if adapted.receipt is not None:
        data["adapter_receipt"] = _file_receipt(adapted.receipt)
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    return PreparedMotionSource(canonical, receipt)
