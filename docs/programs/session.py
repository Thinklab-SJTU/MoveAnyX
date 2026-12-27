"""Shared configuration for the Python examples. No shell arguments."""
from dataclasses import replace
import json
import os
from pathlib import Path
from uuid import uuid4

from moveanyx import HiphiAction, SensorPose, SimulatorConfig
from moveanyx.backend.configuration import make_humanoid, make_simulator
from moveanyx.backend.spear import SpearHumanoidConfig
from moveanyx.episodes import Camera, Capture, Environment, PreparationContext
from backend_settings import HERE

# Use the same overview framing for selected and searched carries so both show G1 and the box.
VIEW = SensorPose(x=-70, y=-625, z=151, yaw=111, pitch=-9)
CAMERAS = Capture((Camera("rgb", VIEW, fov=57),), width=960, height=540)
# Keep the UE comparison footage sharp and hide navigation debug axes.
HOI_RENDER_ARGS = {"ExecCmds": "r.MotionBlurQuality 0,r.AntiAliasingMethod 1,"
                               "r.ScreenPercentage 100,MoveAnyX.Navigation.ShowAxes 0"}


def settings():
    return json.loads((HERE / "settings.json").read_text(encoding="utf8"))


def resource(key):
    return (HERE / Path(settings()[key]).expanduser()).resolve(strict=True)

def configure_solver():
    """Pass the configured HOI-Retarget checkout to the solver subprocess."""
    solver = resource("solver")
    os.environ["MOVEANYX_HOI_RETARGET_ROOT"] = str(solver)
    os.environ["HOI_RETARGET_ASSETS"] = str(solver / "assets")


def hoi_scene(cfg, out, *, transition=0.0):
    simulator, level, _ = make_simulator(cfg, out, base_dir=HERE, command_line_args=HOI_RENDER_ARGS)
    humanoid = make_humanoid(cfg, base_dir=HERE)
    if cfg["backend"] == "spear":
        humanoid = replace(humanoid, anim_transition=transition)
    return simulator, level, humanoid


def environment(name):
    return task_environment(name, HERE / "results" / name / uuid4().hex)


def task_environment(name, out):
    cfg = settings()
    print(out)
    if cfg.get("backend", "spear") == "isaac":
        sim, level, _ = make_simulator(cfg, out, base_dir=HERE)
        human = make_humanoid(cfg, base_dir=HERE)
    elif cfg.get("backend", "spear") == "spear":
        sim, level, human = spear_environment(cfg, name, out)
    else:
        raise ValueError("backend must be spear or isaac")

    def action(sample, *, cycle, cache_dir):
        return HiphiAction(sample=sample, cycle=cycle,
                           smplx_model=resource("model"), cache_dir=cache_dir)

    prep = PreparationContext(
        resource_root=resource("resources"), output=out,
        embodiment=cfg["embodiment"], humanoid_config=human,
        load_action=action, retarget_cache=out / "conversion"
    )
    return Environment(sim, level, human, prep)


def spear_environment(cfg, name, out):
    options = dict(cfg.get("simulator", {}))
    flags = dict(options.pop("command_line_args", {}))
    flags.update(HOI_RENDER_ARGS)
    sim = SimulatorConfig(
        project=resource("project"), editor=resource("editor"),
        output_dir=out, command_line_args=flags, **options
    )
    sim.validate()
    humanoid = dict(cfg.get("spear_humanoid", {}))
    humanoid.setdefault("actor_class_path", cfg["character"])
    humanoid.setdefault("anim_transition", 0.0)
    humanoid.setdefault("animation_assets", {} if name == "g1" else cfg["animations"])
    humanoid.setdefault("ground_mesh_by_sole", cfg["embodiment"] == "g1")
    human = SpearHumanoidConfig(**humanoid)

    return sim, cfg["level"], human
