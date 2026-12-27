"""Backend-neutral request for searched, single-hand object retrieval."""
from dataclasses import dataclass
from math import isfinite
from moveanyx.interactions.model import Interaction


@dataclass(frozen=True)
class FetchInteraction(Interaction):
    object_category: str = "bottle"
    hand: str = "right"
    destination: tuple[float, float, float] | None = None
    ground_height_cm: float = 0.0
    navigation_speed: float = 150.0
    speed_cm_per_second: float = 60.0
    hold_seconds: float = 1.0
    # Fetch keeps the item by default; putting it down is an explicit request.
    place_after_hold: bool = False
    max_height_adaptation_cm: float = 20.0
    max_contact_error_cm: float = 12.0
    # Explicit opt-in for a constructed standing reach when the source search
    # has no semantically valid one-hand pickup/place at the requested height.
    allow_constructed_high_reach: bool = False
    # Adjustment to the searched grasp center (target-local cm).
    grip_offset_cm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    surface_grip: bool = True
    allow_virtual_mirror: bool = True
    allow_reversed_pickup_for_place: bool = False
    draw_debug: bool = False

    @property
    def kind(self):
        return "fetch"

    def validate(self):
        if self.hand not in ("left", "right"):
            raise ValueError("fetch hand must be left or right")
        if not self.object_category:
            raise ValueError("fetch object_category is required")
        for name in ("navigation_speed", "speed_cm_per_second", "max_contact_error_cm"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"fetch {name} must be finite and positive")
        for name in ("hold_seconds", "max_height_adaptation_cm"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"fetch {name} must be finite and non-negative")
        if not isfinite(self.ground_height_cm):
            raise ValueError("fetch ground_height_cm must be finite")
        for name in ("destination", "grip_offset_cm"):
            value = getattr(self, name)
            if value is not None and (len(value) != 3 or not all(isfinite(float(x)) for x in value)):
                raise ValueError(f"fetch {name} must contain three finite coordinates")
