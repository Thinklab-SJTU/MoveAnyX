"""SPEAR world switching and world-scope rebinding."""

from __future__ import annotations

from typing import Any


class SpearWorldMixin:
    def load_world(
        self,
        level_name: str,
        *,
        absolute: bool = True,
        options: str = "",
        wait_for_world_initialized_max_time_seconds: float = 60.0,
        wait_for_world_initialized_sleep_time_seconds: float = 0.1,
        warm_up: bool = True,
        warm_up_time_seconds: float = 1.0,
        warm_up_num_frames: int = 1,
        wait_for_engine_idle: bool = True,
        wait_for_engine_idle_max_time_seconds: float = 1000.0,
        wait_for_engine_idle_log_interval_seconds: float = 5.0,
        fix_map: bool = False,
    ) -> Any:
        if not isinstance(level_name, str) or not level_name.strip():
            raise ValueError("level_name must be a non-empty Unreal package name")
        if wait_for_world_initialized_max_time_seconds <= 0.0:
            raise ValueError("world initialization timeout must be positive")
        if wait_for_world_initialized_sleep_time_seconds < 0.0:
            raise ValueError("world initialization sleep time cannot be negative")
        if warm_up_time_seconds < 0.0 or warm_up_num_frames < 0:
            raise ValueError("warm-up time and frame count cannot be negative")
        if wait_for_engine_idle_max_time_seconds <= 0.0:
            raise ValueError("engine idle timeout must be positive")
        if wait_for_engine_idle_log_interval_seconds < 0.0:
            raise ValueError("engine idle log interval cannot be negative")

        old_game = self.game
        with self._instance.begin_frame():
            gameplay_statics = old_game.get_unreal_object(uclass="UGameplayStatics")
        with self._instance.end_frame():
            pass

        with self._instance.begin_frame():
            pass
        with self._instance.end_frame():
            self._invalidate_all_sensors()
            self._invalidate_all_humanoids()
            self._invalidate_all_interaction_targets()
            self._animation_library = None
            self._interaction_library = None
            self._pending_interactions.clear()
            self._task_interactions.clear()
            self._fetch_executions.clear()
            self._fetch_library = None
            self._navigation_library = None
            self._locomotion_library = None
            self._segmentation_initialized = False
            old_game.invalidate()
            self._game = None
            gameplay_statics.OpenLevel(
                LevelName=level_name.strip(),
                bAbsolute=absolute,
                Options=options,
            )

        new_game = self._instance.get_game(
            wait_for_world_initialized=True,
            wait_for_world_initialized_max_time_seconds=wait_for_world_initialized_max_time_seconds,
            wait_for_world_initialized_sleep_time_seconds=wait_for_world_initialized_sleep_time_seconds,
            warm_up=warm_up,
            warm_up_time_seconds=warm_up_time_seconds,
            warm_up_num_frames=warm_up_num_frames,
            wait_for_engine_idle=wait_for_engine_idle,
            wait_for_engine_idle_max_time_seconds=wait_for_engine_idle_max_time_seconds,
            wait_for_engine_idle_log_interval_seconds=wait_for_engine_idle_log_interval_seconds,
        )
        self._game = new_game
        self.validate_loaded_map(fix_map=fix_map)
        self._world_generation += 1
        return new_game

    def validate_loaded_map(self, *, fix_map: bool = False) -> None:
        report = self.call(lambda: self.map_check.check(build_navigation=fix_map))
        if not report.valid:
            hint = "\n  hint: load_world(..., fix_map=True)" if not fix_map else ""
            raise RuntimeError(report.format() + hint)
