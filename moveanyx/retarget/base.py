"""Backend-independent motion retargeting contracts for MoveAnyX.

The simulator backend (for example SPEAR) and the motion-retargeting backend are
separate concerns.  This module contains only serialisable descriptions of a
retargeting job, so importing :mod:`moveanyx` never imports optional solver
stacks such as Pinocchio, CasADi, MuJoCo, or hoi-retarget.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence


class RetargetStage(str, Enum):
    """Highest solver stage requested for a retargeting job."""

    KINEMATIC = "kinematic"
    CONTACT = "contact"


class RetargetStatus(str, Enum):
    """Outcome of a retargeting job."""

    COMPLETED = "completed"
    CACHED = "cached"


@dataclass(frozen=True)
class MotionSource:
    """Human motion consumed by a retargeting backend.

    ``format`` is intentionally open ended.  Built-in adapters use values such
    as ``smplx-npz`` and ``hiphi-bvh`` while custom backends may add others.
    """

    path: Path
    format: str
    fps: float | None = None
    start_frame: int | None = None
    end_frame: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.format.strip():
            raise ValueError("motion source format must not be empty")
        if self.fps is not None and self.fps <= 0:
            raise ValueError("motion source fps must be positive")
        if self.start_frame is not None and self.start_frame < 0:
            raise ValueError("start_frame must be non-negative")
        if (
            self.start_frame is not None
            and self.end_frame is not None
            and self.end_frame <= self.start_frame
        ):
            raise ValueError("end_frame must be greater than start_frame")


@dataclass(frozen=True)
class ObjectTrack:
    """A scene object and its time-varying pose used by contact retargeting."""

    name: str
    mesh_path: Path
    trajectory_path: Path
    trajectory_format: str = "hiphi-csv"
    scale: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("object track name must not be empty")
        if not self.trajectory_format.strip():
            raise ValueError("object trajectory format must not be empty")
        if self.scale is not None and self.scale <= 0:
            raise ValueError("object scale must be positive")


@dataclass(frozen=True)
class ContactInterval:
    """Half-open contact interval ``[start_frame, end_frame)``.

    ``human_link`` names a source body part and ``target_link`` can override the
    target robot link chosen by the backend's embodiment configuration.
    """

    object_name: str
    human_link: str
    start_frame: int
    end_frame: int
    target_link: str | None = None
    weight: float = 1.0

    def validate(self) -> None:
        if not self.object_name.strip() or not self.human_link.strip():
            raise ValueError("contact object_name and human_link must not be empty")
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError("contact interval must be a non-empty half-open range")
        if self.weight <= 0:
            raise ValueError("contact weight must be positive")


@dataclass(frozen=True)
class RetargetRequest:
    """Complete, backend-independent specification of a retargeting job."""

    source: MotionSource
    target: str
    output_dir: Path
    stage: RetargetStage = RetargetStage.CONTACT
    objects: Sequence[ObjectTrack] = field(default_factory=tuple)
    contacts: Sequence[ContactInterval] = field(default_factory=tuple)
    options: Mapping[str, Any] = field(default_factory=dict)
    cache: bool = True

    def validate(self) -> None:
        self.source.validate()
        if not self.target.strip():
            raise ValueError("retarget target must not be empty")
        for obj in self.objects:
            obj.validate()
        for contact in self.contacts:
            contact.validate()

        object_names = {obj.name for obj in self.objects}
        missing = sorted(
            {contact.object_name for contact in self.contacts} - object_names
        )
        if missing:
            raise ValueError(
                "contacts reference object tracks that are not present: "
                + ", ".join(missing)
            )
        if self.stage is RetargetStage.CONTACT and self.contacts and not self.objects:
            raise ValueError("contact retargeting requires object tracks")


@dataclass(frozen=True)
class RetargetResult:
    """Artifacts produced by a retargeting backend."""

    backend: str
    target: str
    stage: RetargetStage
    status: RetargetStatus
    output_dir: Path
    motion_path: Path
    manifest_path: Path
    artifacts: Mapping[str, Path] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


class RetargetBackendUnavailable(RuntimeError):
    """Raised when an optional retargeting implementation cannot be loaded."""


class RetargetBackend(ABC):
    """Interface implemented by all MoveAnyX retargeting backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable backend identifier used in manifests and cache keys."""

    @abstractmethod
    def supports(self, request: RetargetRequest) -> bool:
        """Return whether this backend can execute ``request``."""

    @abstractmethod
    def retarget(self, request: RetargetRequest) -> RetargetResult:
        """Execute or retrieve a retargeting job."""


def retarget_motion(
    request: RetargetRequest,
    *,
    backend: RetargetBackend | None = None,
) -> RetargetResult:
    """Use full contact refinement unless the caller selects a different backend."""

    request.validate()
    if backend is None:
        from .refinement.backend import MoveAnyXBackend
        backend = MoveAnyXBackend()
    if not backend.supports(request):
        raise ValueError(
            f"retarget backend {backend.name!r} does not support "
            f"{request.source.format!r} -> {request.target!r} at {request.stage.value!r} stage"
        )
    return backend.retarget(request)
