"""Composed SPEAR implementation of the MoveAnyX Backend contract."""

from __future__ import annotations

from typing import Any, Callable

from ..base import Backend
from .entity import SpearEntityMixin
from moveanyx.backend.spear.replay.hoi_binding import SpearHoiBindingMixin
from .fetch import SpearFetchMixin
from .humanoid import SpearHumanoidMixin
from moveanyx.backend.spear.replay.hoi_nav_replay import SpearHoiNavReplayMixin
from .interaction import SpearInteractionMixin
from .mapcheck import SpearMapCheckMixin
from .navigation import SpearNavigationMixin
from .locomotion import SpearLocomotionMixin
from .sensor import SpearSensorMixin
from .world import SpearWorldMixin


class SpearBackend(
    SpearEntityMixin,
    SpearHoiBindingMixin,
    SpearFetchMixin,
    SpearHumanoidMixin,
    SpearHoiNavReplayMixin,
    SpearInteractionMixin,
    SpearMapCheckMixin,
    SpearSensorMixin,
    SpearNavigationMixin,
    SpearLocomotionMixin,
    SpearWorldMixin,
    Backend,
):
    task_callbacks_in_frame = True

    def __init__(self, instance: Any, game: Any | None = None):
        super().__init__()
        self._instance = instance
        self._game = game if game is not None else instance.get_game()
        self._animation_library = None
        self._interaction_library = None
        self._pending_interactions = {}
        self._task_interactions = {}
        self._fetch_executions = {}
        self._hoi_nav_interactions = {}
        self._navigation_library = None
        self._locomotion_library = None
        self._segmentation_initialized = False
        self._gameplay = None
        self._in_step_callback = False

    @property
    def instance(self) -> Any:
        return self._instance

    @property
    def game(self) -> Any:
        if self._game is None:
            raise RuntimeError("No SPEAR game world is currently bound")
        return self._game

    def call(self, function: Callable[[], Any]) -> Any:
        if self._in_step_callback:
            return function()
        error = None
        value = None
        with self.instance.begin_frame():
            try:value = function()
            except BaseException as caught:error = caught
        with self.instance.end_frame():
            pass
        if error is not None:raise error
        return value

    def start_world(self) -> dict[str, Any]:
        self._gameplay = self.call(
            lambda: self.game.get_unreal_object(uclass="UGameplayStatics")
        )
        return {"running": True}

    def step_world(
        self,
        frames: int = 1,
        *,
        render: bool = True,
        before_step: Callable[[], Any] | None = None,
        after_step: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        self.validate_step_options(render=render)
        if frames < 1:
            raise ValueError("frames must be positive")
        if self._gameplay is None:
            raise RuntimeError("SPEAR world must be started before stepping")
        for _ in range(frames):
            with self.instance.begin_frame():
                if before_step is not None:
                    self._in_step_callback = True
                    try:
                        before_step()
                    finally:
                        self._in_step_callback = False
                self._gameplay.SetGamePaused(bPaused=False)
            with self.instance.end_frame(single_step=True):
                self._gameplay.SetGamePaused(bPaused=True)
                if after_step is not None:
                    self._in_step_callback = True
                    try:
                        after_step()
                    finally:
                        self._in_step_callback = False
        return {"frames": frames}

    def stop_world(self) -> dict[str, Any]:
        if self._gameplay is not None:
            self.call(lambda: self._gameplay.SetGamePaused(bPaused=True))
        self._gameplay = None
        return {"running": False}

    def close(self) -> None:
        self.instance.close()
