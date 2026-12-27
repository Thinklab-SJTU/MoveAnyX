"""Find a carry motion for an object and route, then play it on G1."""

from pathlib import Path
from dataclasses import replace
import os
from moveanyx import HiphiAction, SensorPose
from moveanyx.backend.configuration import make_humanoid, make_simulator
from moveanyx.episodes import (
    Assets, Box, Camera, Capture, Environment, Episode, HiPHICollection,
    Person, PreparationContext, prepare_episode, run_episode,
)
from moveanyx.tasks import (
    Interact, ObjectMotionGoal, Route, Search, Sequence, TaskSpec,
)

# Set the input paths and task options before running the example.
SETTINGS = {'backend': 'spear',
 'editor': '../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor',
 'project': 'results/tutorial_ue_project/CityparkWithEgo.uproject',
 'level': '/Game/MoveAnyXMinimal/MinimalFloor',
 'isaac_root': '../isaac-sim-standalone-5.1.0-linux-x86_64',
 'isaac_level': '../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets/WalkScene.usda',
 'g1_usd': 'results/tutorial_isaac/G1-ready.usda',
 'embodiment': 'g1',
 'character': '/Script/Engine.Character',
 'animations': {'walk_forward': '/Game/MoveAnyXMinimal/g1/Clips/walk.walk',
                'motion_walk_forward': '/Game/MoveAnyXMinimal/g1/Clips/walk.walk'},
 'isaac_humanoid': {'robot': 'unitree_g1_29dof',
                    'usd_path': 'results/tutorial_isaac/G1-ready.usda',
                    'animation_assets': {'walk_forward': 'results/tutorial_walk/g1_walk_forward.npz'}},
 'spear_humanoid': {'skeletal_mesh_path': '/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF'},
 'resources': '../MoveAnyX-Asset-Folders/motion-sources/resources',
 'model': '../MoveAnyX-Asset-Folders/external-models/smplx/SMPLX_NEUTRAL.npz',
 'solver': '../HOI-Retarget'}

# Store the selected source motion, episode result, and camera recording together.
OUTPUT = Path("results/searched_hoi_nav")

# Run from the checkout root so checked-in and copied examples use the same paths.
HERE = Path.cwd()

# Use the same overview framing for selected and searched carries so both show G1 and the box.
VIEW = SensorPose(x=-70, y=-625, z=151, yaw=111, pitch=-9)
# Keep the UE comparison footage sharp and hide navigation debug axes.
HOI_RENDER_ARGS = {"ExecCmds": "r.MotionBlurQuality 0,r.AntiAliasingMethod 1,"
                               "r.ScreenPercentage 100,MoveAnyX.Navigation.ShowAxes 0"}

def carry_episode():
    # Register the searchable reference collection.
    assets = Assets(collections={"carry": HiPHICollection(foot_lock=True)})

    # Declare G1, the box and the overview camera.
    g1 = Person("g1")
    box = Box("box", (-250, -250, 55), (40, 20, 25))
    camera = Camera("rgb", VIEW, fov=57)

    # Search picks an action for the box goal and walking route.
    route = Route(((-120, -310, 0),), anchor="humanoid_ground")
    goal = ObjectMotionGoal((20, -180, 20), route)
    task = TaskSpec(Interact(g1.name, box.name, "carry", goal), motion=Search("carry"))
    return Episode("search", assets, (g1, box), Sequence((task,)),
                   Capture((camera,), width=960, height=540))


def record():
    # Prepare the simulator and source-motion loader.
    cfg = settings()
    configure_solver()
    out = OUTPUT.resolve()
    simulator, level, humanoid = hoi_scene(cfg, out)
    model = resource("model")

    def load_action(sample, *, cycle, cache_dir):
        return HiphiAction(sample=sample, cycle=cycle, cache_dir=cache_dir, smplx_model=model)

    preparation = PreparationContext(resource_root=resource("resources"), output=out,
        embodiment=cfg["embodiment"], humanoid_config=humanoid,
        load_action=load_action, retarget_cache=out / "conversion")
    environment = Environment(simulator, level, humanoid, preparation)

    # Resolve a source motion, then run and record the episode.
    prepared = prepare_episode(carry_episode(), environment)
    result = run_episode(prepared)
    print(result.state.value, out / "rgb.mp4")

def settings():
    return dict(SETTINGS)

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

if __name__ == "__main__":
    record()
