"""Source-specific extraction and common SMPL-X normalization contract."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from ..base import MotionSource


@dataclass(frozen=True)
class AdaptedMotion:
    """Parameters produced by an extractor, before common cropping and normalization."""

    path: Path
    hand_pose_basis: str | None = None
    receipt: Path | None = None


@dataclass(frozen=True)
class PreparedMotionSource:
    """Validated canonical SMPL-X NPZ and its provenance."""

    path: Path
    receipt: Path


class MotionSourceAdapter(ABC):
    """Source extractors have no robot, task, or solver configuration."""

    format: ClassVar[str]
    required_options: ClassVar[tuple[str, ...]] = ()

    def __call__(self, source: MotionSource, work_dir: Path) -> AdaptedMotion:
        missing = [key for key in self.required_options if key not in source.metadata]
        if missing:
            raise ValueError(f"{source.format} adapter requires options: {', '.join(missing)}")
        return self.adapt(source, work_dir)

    @abstractmethod
    def adapt(self, source: MotionSource, work_dir: Path) -> AdaptedMotion:
        """Read or fit a complete clip. The common writer applies the requested crop."""

    def normalize_root(self, parameters: dict[str, np.ndarray], source: MotionSource) -> str:
        """Convert a declared world basis in place and report the original basis."""
        return "z-up"
