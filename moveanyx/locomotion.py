"""Automatic NavMesh locomotion, independent of forced clip playback."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from .humanoid import Humanoid
    from .navigation import NavigationStatus


@dataclass(frozen=True)
class LocomotionStatus:
    enabled: bool = False
    mode: int = 0
    terrain: str = "Unknown"
    stage: str = "Disabled"
    error: str = ""
    edge_distance: float = -1.0
    step_height: float = 0.0
    requested_speed: float = 0.0
    applied_speed: float = 0.0
    animation: str = ""
    animation_time: float = 0.0
    mode_changes: int = 0
    left_planted: bool = False
    right_planted: bool = False
    pelvis_offset: float = 0.0
    max_anchor_error: float = 0.0
    anchor_error: float = 0.0
    stair_blend: float = 0.0


class ExpertNavigationPolicy:
    """A→B policy using native navigation and contact-aware automatic locomotion.

    Call start/status/cancel inside the backend's frame transaction. The native
    executor observes terrain and coordinates mode changes every simulation tick;
    Python latency cannot interrupt a planted stride. No SingleNode APIs are used.
    """

    def __init__(self, humanoid: Humanoid, *, speed: float = 55.0,
                 acceptance_radius: float = 15.0, draw_debug: bool = False):
        if not isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        if not isfinite(acceptance_radius) or acceptance_radius < 0:
            raise ValueError("acceptance_radius must be finite and nonnegative")
        self.humanoid = humanoid
        self.speed = speed
        self.acceptance_radius = acceptance_radius
        self.draw_debug = draw_debug

    def start(self, destination: Mapping[str, float]) -> NavigationStatus:
        status = self.humanoid.enable_automatic_locomotion(
            speed=self.speed, draw_debug=self.draw_debug)
        if not status.enabled or status.error:
            raise RuntimeError(status.error or "Automatic locomotion was not enabled")
        try:
            navigation = self.humanoid.navigate_to(
                dict(destination), speed=self.speed, acceptance_radius=self.acceptance_radius)
        except Exception:
            self.humanoid.disable_automatic_locomotion()
            raise
        if navigation.state == "Failed":
            self.humanoid.disable_automatic_locomotion()
        return navigation

    def status(self) -> tuple[NavigationStatus, LocomotionStatus]:
        return self.humanoid.navigation_status(), self.humanoid.locomotion_status()

    def cancel(self) -> NavigationStatus:
        # Retain the current AnimBP/contacts while the character settles. Explicit
        # disable_automatic_locomotion restores the original manual AnimBP.
        return self.humanoid.cancel_navigation()
