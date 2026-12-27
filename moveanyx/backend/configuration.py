"""Build backend configurations from flat Python settings dictionaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..humanoid import HumanoidConfig
from ..sensor import SensorPose
from ..simulator import SimulatorConfig
from .isaac import IsaacBackendConfig, IsaacHumanoidConfig
from .spear import SpearHumanoidConfig


def _asset_path(value: str | Path, base_dir: str | Path) -> Path:
    return (Path(base_dir).expanduser() / Path(value).expanduser()).resolve(strict=True)


def make_simulator(
    settings: Mapping[str, Any], output: str | Path, *, base_dir: str | Path = ".",
    command_line_args: Mapping[str, str | None] | None = None,
) -> tuple[SimulatorConfig, str, SensorPose]:
    """Return the simulator config, level and overview camera pose for SPEAR or Isaac.

    Resolve local asset paths against ``base_dir``. Additional launch arguments
    override SPEAR arguments in ``settings['simulator']``. A ``camera`` mapping
    supplies the same pose fields as ``SensorPose``. This does not launch a process.
    """
    backend = settings["backend"]
    if backend == "spear":
        options = dict(settings.get("simulator", {}))
        flags = {**options.pop("command_line_args", {}), **(command_line_args or {})}
        config = SimulatorConfig(
            backend=backend, editor=_asset_path(settings["editor"], base_dir),
            project=_asset_path(settings["project"], base_dir), output_dir=output,
            command_line_args=flags, **options,
        )
        level = settings.get("level", "/Engine/Maps/Templates/Template_Default")
        pose = SensorPose(x=-420, y=-400, z=240, yaw=45, pitch=-18)
    elif backend == "isaac":
        g1_usd = settings.get("g1_usd")
        runtime = IsaacBackendConfig(
            isaac_root=_asset_path(settings["isaac_root"], base_dir),
            g1_usd=_asset_path(g1_usd, base_dir) if g1_usd else None,
            headless=True, log_dir=Path(output) / "runtime",
            startup_timeout_seconds=600, request_timeout_seconds=180,
        )
        config = SimulatorConfig(backend=backend, isaac=runtime, output_dir=output)
        scene = Path(__file__).parent / "isaac" / "assets" / "demo_task_world.usda"
        level = str(_asset_path(settings.get("isaac_level") or scene, base_dir))
        pose = SensorPose(x=-950, z=720, pitch=-40)
    else:
        raise ValueError("backend must be spear or isaac")
    return config, level, SensorPose(**settings["camera"]) if "camera" in settings else pose


def make_humanoid(settings: Mapping[str, Any], *, base_dir: str | Path = ".") -> HumanoidConfig:
    """Bind a SPEAR bank or character, or resolve an Isaac articulation and its clips.

    Local paths in the bank and Isaac settings are relative to ``base_dir``.
    Pass the returned config to ``world.actors.humanoid``.
    """
    backend = settings["backend"]
    if backend == "spear":
        if settings.get("bank"):
            bank = _asset_path(settings["bank"], base_dir)
            bindings = json.loads((bank / "bindings.json").read_bytes())
            return SpearHumanoidConfig.from_locomotion_bank(settings["embodiment"], bindings)
        options = dict(settings.get("spear_humanoid", {}))
        if "actor_class_path" not in options:
            options["actor_class_path"] = settings["character"]
        options.setdefault("animation_assets", settings.get("animations", {}))
        options.setdefault("ground_mesh_by_sole", True)
        return SpearHumanoidConfig(**options)
    if backend == "isaac":
        options = dict(settings["isaac_humanoid"])
        for name in ("usd_path", "mesh_library"):
            if options.get(name):
                options[name] = _asset_path(options[name], base_dir)
        options["animation_assets"] = {
            name: _asset_path(path, base_dir)
            for name, path in options.get("animation_assets", {}).items()
        }
        return IsaacHumanoidConfig(**options)
    raise ValueError("backend must be spear or isaac")
