"""Request-scoped preparation, runtime and checks for HoiNav contacts."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Protocol

if TYPE_CHECKING:
    from moveanyx.hoi.pipeline import HiphiHoiNavRequest


class HoiContactStrategy(Protocol):
    def prepare_replay(self, replay: Path, output: Path, request: HiphiHoiNavRequest) -> Path: ...

    def create_runtime(self, actor: Any, replay: Path, embodiment: str) -> Any: ...

    def measure_contacts(
        self, trace, manifest: Mapping[str, Any], *, embodiment: str, replay_root: Path,
    ) -> Mapping[str, Any]: ...

    def measure_placement(self, **errors: float) -> Mapping[str, Any]: ...
