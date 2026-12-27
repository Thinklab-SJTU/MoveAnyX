"""Private Isaac backend handles and small future adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IsaacHumanoidHandle:
    identifier: str
    prim_path: str


@dataclass(frozen=True)
class IsaacHoiNavReplayHandle:
    identifier: str
    representation: str = "g1_qpos_with_object_transforms"


@dataclass(frozen=True)
class IsaacSensorHandle:
    identifier: str
    prim_path: str


class ImmediateResult:
    """Match SPEAR's future ``get`` spelling for already received RPC replies."""

    def __init__(self, value: Any):
        self._value = value

    def get(self) -> Any:
        return self._value
