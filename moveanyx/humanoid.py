"""Backend-independent humanoid domain API."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from .backend import Backend
    from moveanyx.interactions.model import Interaction, InteractionStatus, InteractionTarget
    from .navigation import NavigationStatus


@dataclass(frozen=True)
class AnimationStatus:
    state: str
    action: str
    error: str
    queue_index: int
    queue_length: int
    repeats_remaining: int
    playback_position_seconds: float
    wait_remaining_seconds: float = 0.0
    action_elapsed_seconds: float = 0.0
    mesh_asset: str = ""
    mesh_skeleton: str = ""
    sequence_skeleton: str = ""
    mesh_identity_preserved: bool = True
    implementation_version: str = ""
    effective_root_motion_mode: str = ""
    root_motion_cycle_index: int = 0
    root_motion_translation: dict[str, float] | None = None
    root_location: dict[str, float] | None = None
    root_rotation: dict[str, float] | None = None


@dataclass(frozen=True)
class HumanoidConfig:
    """Backend-independent configuration for one logical humanoid."""

    name: str = "humanoid"
    anim_transition: float = 0.5
    ground_contact_clearance: float = 1.5
    turn_rate_degrees_per_second: float = 180.0

    def validate(self) -> None:
        if not self.name:
            raise ValueError("humanoid name cannot be empty")
        if not isfinite(self.anim_transition) or self.anim_transition < 0.0:
            raise ValueError("humanoid anim_transition must be a finite non-negative value")
        if (not isfinite(self.turn_rate_degrees_per_second)
                or self.turn_rate_degrees_per_second <= 0.0):
            raise ValueError("humanoid turn_rate_degrees_per_second must be finite and positive")
        if (not isfinite(self.ground_contact_clearance)
                or self.ground_contact_clearance < 0.0):
            raise ValueError(
                "humanoid ground_contact_clearance must be a finite non-negative value"
            )


@dataclass(frozen=True)
class AnimationRequest:
    """One item in a backend-independent deterministic animation schedule."""

    action: str
    count: int = 1
    wait_seconds: float | None = None
    end_after_seconds: float | None = None
    pause_after_seconds: float | None = None
    start_position_seconds: float | None = None
    play_rate: float = 1.0
    reverse_at_position_seconds: float | None = None
    hold_before_reverse_seconds: float = 0.0
    final_pause_position_seconds: float | None = None
    root_motion_mode: str = "continue_root"
    anatomical_facing_yaw_degrees: float | None = None
    blend_grounded_entry_pose: bool = False

    def validate(self) -> None:
        if not self.action:
            raise ValueError("animation action cannot be empty")
        if self.count == 0 or self.count < -1:
            raise ValueError("count must be -1 or a positive integer")
        if self.wait_seconds is not None and self.wait_seconds < 0.0:
            raise ValueError("wait_seconds cannot be negative")
        if self.end_after_seconds is not None and self.end_after_seconds < 0.0:
            raise ValueError("end_after_seconds cannot be negative")
        if self.pause_after_seconds is not None and self.pause_after_seconds <= 0.0:
            raise ValueError("pause_after_seconds must be positive")
        if (self.start_position_seconds is not None
                and (not isfinite(self.start_position_seconds)
                     or self.start_position_seconds < 0.0)):
            raise ValueError("start_position_seconds must be finite and non-negative")
        if not isfinite(self.play_rate) or abs(self.play_rate) <= 1e-8:
            raise ValueError("play_rate must be finite and non-zero")
        if (self.reverse_at_position_seconds is not None
                and (not isfinite(self.reverse_at_position_seconds)
                     or self.reverse_at_position_seconds <= 0.0)):
            raise ValueError("reverse_at_position_seconds must be finite and positive")
        if (not isfinite(self.hold_before_reverse_seconds)
                or self.hold_before_reverse_seconds < 0.0):
            raise ValueError("hold_before_reverse_seconds must be finite and non-negative")
        if (self.final_pause_position_seconds is not None
                and (not isfinite(self.final_pause_position_seconds)
                     or self.final_pause_position_seconds < 0.0)):
            raise ValueError("final_pause_position_seconds must be finite and non-negative")
        if self.reverse_at_position_seconds is not None:
            if self.play_rate < 0.0:
                raise ValueError("in-place reverse requires a positive initial play_rate")
            if self.final_pause_position_seconds is None:
                raise ValueError("in-place reverse requires final_pause_position_seconds")
            if self.final_pause_position_seconds >= self.reverse_at_position_seconds:
                raise ValueError("final pause must precede the reverse position")
        if self.root_motion_mode not in {"continue_root", "force_origin", "freeze_root"}:
            raise ValueError(
                "root_motion_mode must be one of: continue_root, force_origin, freeze_root"
            )
        if self.anatomical_facing_yaw_degrees is not None and (
                not isfinite(self.anatomical_facing_yaw_degrees)
                or self.root_motion_mode != "force_origin"):
            raise ValueError("Anatomical facing requires a finite world yaw and force_origin")


class AnimationStatusFuture:
    """Backend future normalized to an AnimationStatus result."""

    def __init__(self, future: Any, convert: Callable[[Any], AnimationStatus]):
        self._future = future
        self._convert = convert

    def get(self) -> AnimationStatus:
        return self._convert(self._future.get())


class Humanoid:
    """User-facing humanoid whose operations are delegated to its Backend."""

    def __init__(self, backend: Backend, handle: Any, config: HumanoidConfig):
        self._backend = backend
        self._handle = handle
        self._config = config

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def config(self) -> HumanoidConfig:
        return self._config

    @property
    def is_valid(self) -> bool:
        return self._handle is not None

    def _get_backend_handle(self, backend: Backend) -> Any:
        if backend is not self._backend:
            raise ValueError("Humanoid belongs to a different backend")
        if self._handle is None:
            raise RuntimeError("Humanoid is no longer valid; spawn it in the current world")
        return self._handle

    def _invalidate_from_backend(self, backend: Backend) -> None:
        if backend is not self._backend:
            raise ValueError("Humanoid belongs to a different backend")
        self._handle = None

    @classmethod
    def spawn(
        cls,
        backend: Backend,
        config: HumanoidConfig,
        *,
        location: dict[str, float] | None = None,
        ground_location: dict[str, float] | None = None,
        rotation: dict[str, float] | None = None,
    ) -> Humanoid:
        return backend.spawn_humanoid(
            config, location=location, ground_location=ground_location,
            rotation=rotation
        )

    @classmethod
    def find(cls, backend: Backend, name: str) -> Humanoid | None:
        """Bind to an existing humanoid actor without spawning another one."""
        return backend.find_humanoid(name)

    def navigate_to(
        self,
        destination: dict[str, float],
        *,
        speed: float = 200.0,
        acceptance_radius: float = 15.0,
    ) -> NavigationStatus:
        return self._backend.navigate_to(
            self,
            destination,
            speed=speed,
            acceptance_radius=acceptance_radius,
        )

    def navigation_status(self) -> NavigationStatus:
        return self._backend.navigation_status(self)

    def enable_automatic_locomotion(self, *, speed=55.0, draw_debug=False):
        return self._backend.enable_automatic_locomotion(self, speed=speed, draw_debug=draw_debug)

    def disable_automatic_locomotion(self):
        return self._backend.disable_automatic_locomotion(self)

    def locomotion_status(self):
        return self._backend.locomotion_status(self)

    def cancel_navigation(self) -> NavigationStatus:
        return self._backend.cancel_navigation(self)

    def invalidate(self) -> None:
        if self.is_valid:
            self._backend.invalidate_humanoid(self)

    def play_animation(self, action: str, *, loop: bool = False) -> AnimationStatus:
        return self._backend.play_animation(self, action, loop=loop)

    def play_animation_async(
        self, action: str, *, loop: bool = False
    ) -> AnimationStatusFuture:
        return self._backend.play_animation_async(self, action, loop=loop)

    def send_animation(self, action: str, *, loop: bool = False) -> None:
        self._backend.send_animation(self, action, loop=loop)

    def schedule_animations(
        self, actions: Iterable[AnimationRequest]
    ) -> AnimationStatus:
        return self._backend.schedule_animations(self, actions)

    def schedule_animations_async(
        self, actions: Iterable[AnimationRequest]
    ) -> AnimationStatusFuture:
        return self._backend.schedule_animations_async(self, actions)

    def send_schedule(self, actions: Iterable[AnimationRequest]) -> None:
        self._backend.send_schedule(self, actions)

    def animation_status(self) -> AnimationStatus:
        return self._backend.animation_status(self)

    def animation_status_async(self) -> AnimationStatusFuture:
        return self._backend.animation_status_async(self)

    def stop_animation(self) -> AnimationStatus:
        return self._backend.stop_animation(self)

    def stop_animation_async(self) -> AnimationStatusFuture:
        return self._backend.stop_animation_async(self)

    def interact(
        self, interaction: Interaction, target: InteractionTarget
    ) -> InteractionStatus:
        """Start an object interaction such as a stationary two-hand push."""
        return self._backend.start_interaction(self, interaction, target)

    def interaction_status(self) -> InteractionStatus:
        return self._backend.interaction_status(self)

    def stop_interaction(self) -> InteractionStatus:
        return self._backend.stop_interaction(self)

    def send_stop_animation(self) -> None:
        self._backend.send_stop_animation(self)

    def destroy(self) -> None:
        if self.is_valid:
            self._backend.destroy_humanoid(self)
