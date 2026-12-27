"""Backend-independent records for motion retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CarryMotionQuery:
    object_category: str = "box"
    hold_style: str = "low"
    travel_style: str = "forward"
    speed_cm_per_second: float = 80.0
    carry_height_cm: float = 45.0
    top_k: int = 5

    def validate(self) -> None:
        if not self.object_category:
            raise ValueError("object_category cannot be empty")
        if self.hold_style not in {"low", "front", "side", "chest", "shoulder", "any"}:
            raise ValueError("unsupported carry hold_style")
        if self.travel_style not in {"forward", "backward", "sideways", "loop", "back_forth", "any"}:
            raise ValueError("unsupported carry travel_style")
        if self.speed_cm_per_second < 0.0 or self.carry_height_cm < 0.0:
            raise ValueError("carry speed and height must be non-negative")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


@dataclass(frozen=True)
class MotionRecord:
    motion_id: str
    directory: Path
    object_category: str
    text_annotation: str
    hold_style: str
    travel_style: str
    duration_seconds: float
    actor_height_cm: float
    features: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class MotionMatch:
    record: MotionRecord
    distance: float
    feature_distance: float
    semantic_penalty: float
