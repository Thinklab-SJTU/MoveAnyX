"""Top-level simulator lifecycle for concise MoveAnyX scene scripts."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ._cleanup import cleanup_all
from .backend import Backend, IsaacBackend, IsaacBackendConfig, SpearBackend
from .backend.spear.launch import _reconcile_stdout_flags as _reconcile_stdout_flags
from .backend.spear.launch import build_spear_config, launch_spear
from .scene import World


@dataclass(frozen=True)
class SimulatorConfig:
    project: str | Path | None = None
    editor: str | Path | None = None
    game_executable: str | Path | None = None
    output_dir: str | Path = "output/moveanyx"
    rpc_port: int = 30300
    launch_mode: str = "editor"
    fixed_delta_time: float = 1.0 / 30.0
    command_line_args: Mapping[str, str | None] = field(default_factory=dict)
    backend: str = "spear"
    isaac: IsaacBackendConfig | None = None

    def validate(self) -> None:
        if self.backend not in {"spear", "isaac"}:
            raise ValueError("backend must be 'spear' or 'isaac'")
        if self.backend == "isaac":
            (self.isaac or IsaacBackendConfig()).validate()
            return
        if self.launch_mode == "editor" and (self.project is None or not Path(self.project).is_file()):
            raise FileNotFoundError(f"Unreal project not found: {self.project}")
        if self.launch_mode == "editor" and (self.editor is None or not Path(self.editor).is_file()):
            raise FileNotFoundError(f"Unreal editor not found: {self.editor}")
        if self.launch_mode == "game" and (
                self.game_executable is None or not Path(self.game_executable).is_file()):
            raise FileNotFoundError(f"Unreal game executable not found: {self.game_executable}")
        if not 1 <= self.rpc_port <= 65535:
            raise ValueError("rpc_port must be between 1 and 65535")
        if self.launch_mode not in {"editor", "game", "none"}:
            raise ValueError("launch_mode must be 'editor', 'game', or 'none'")
        if self.fixed_delta_time <= 0.0:
            raise ValueError("fixed_delta_time must be positive")
        if any(not str(key).strip() for key in self.command_line_args):
            raise ValueError("command-line argument names must not be empty")


class Simulator:
    """Own one configured backend process and its current world."""

    def __init__(self, config: SimulatorConfig):
        config.validate()
        self.config = config
        self.instance: Any | None = None
        self.backend: Backend | None = None
        self.world: World | None = None

    def _make_spear_config(self, level_name: str):
        return build_spear_config(self.config, level_name)

    def load_world(self, level_name: str, *, fix_map: bool = False) -> World:
        if not level_name or not level_name.strip():
            raise ValueError("level_name cannot be empty")
        if self.world is not None:
            self.exit_world()
        if self.config.backend == "isaac":
            if self.backend is None:
                self.backend = IsaacBackend(config=self.config.isaac or IsaacBackendConfig())
            self.backend.load_world(level_name, fix_map=fix_map)
            self.world = World(self, level_name, self.backend)
            return self.world
        if self.instance is None:
            self.instance = launch_spear(self._make_spear_config(level_name))
            self.backend = SpearBackend(self.instance, self.instance.get_game())
            if fix_map:
                self.backend.validate_loaded_map(fix_map=True)
        else:
            self.backend.load_world(level_name, fix_map=fix_map)
        self.world = World(self, level_name, self.backend)
        return self.world

    def exit_world(self) -> None:
        if self.world is None:
            return
        self.world.close()
        self.world = None

    def close(self) -> None:
        world, self.world = self.world, None

        def close_backend():
            close = getattr(self.backend, "close", None)
            if close is not None:
                close()
            elif self.instance is not None:
                self.instance.close()
            self.instance = None
            self.backend = None

        if world is None:
            close_backend()
        else:
            cleanup_all(world.close, close_backend)

    def __enter__(self) -> Simulator:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        cleanup_all(self.close, primary=exc)
