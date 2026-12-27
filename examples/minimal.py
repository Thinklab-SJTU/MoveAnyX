"""Walk a G1 past a stationary box and record it with UE."""

from moveanyx import (
    Navigate,
    SensorPose,
    CaptureConfig,
    Recording,
    SensorConfig,
    Simulator,
    SimulatorConfig,
)
from pathlib import Path
import os
from moveanyx.backend.spear import SpearHumanoidConfig

# SPEAR launches this editor with the project that contains the sample assets.
EDITOR = Path("../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor")
PROJECT = Path("results/tutorial_ue_project/CityparkWithEgo.uproject")
# Use a new directory for each recording to keep earlier takes.
OUTPUT = Path("results/minimal_ue")
# The level, mesh, gait, and navigation profile come from the same robot setup.
MAP = "/Game/MoveAnyXMinimal/MinimalFloor"
G1_MESH = "/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF"
UE_G1_WALK = "/Game/MoveAnyXMinimal/g1/Clips/walk.walk"
G1_NAVIGATION = "/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation.DA_Navigation"
# Use the default SPEAR port. On Linux, render offscreen so capture needs no desktop.
RPC_PORT = 30300
RENDER_ARGS = {"vulkan": None, "RenderOffscreen": None} if os.name != "nt" else {}

# World-space XYZ in centimetres. G1 walks 2.7 m along +X at floor level.
START_CM = (-150, 0, 0)
GOAL_CM = (120, 0, 0)
# Place the cube 1 m beside the route. Its centre is half its height above the floor.
BOX_CENTER_CM = (0, 100, 30)
BOX_SIZE_CM = (60, 60, 60)

def load_ue_walk(sim):
    # Load the flat level and rebuild its navigation mesh if needed.
    world = sim.load_world(MAP, fix_map=True)
    world.actors.box("box", BOX_SIZE_CM, location=dict(zip("XYZ", BOX_CENTER_CM)))
    # Bind the G1 mesh and gait. The profile supplies the animation's heading.
    humanoid = SpearHumanoidConfig(
        actor_class_path="/Script/Engine.Character",
        skeletal_mesh_path=G1_MESH,
        animation_assets={"walk_forward": UE_G1_WALK},
        navigation_profile_path=G1_NAVIGATION,
        ground_mesh_by_sole=True,
    )
    return world, humanoid


def build():
    out = OUTPUT
    out.mkdir(parents=True)
    config = SimulatorConfig(backend="spear", editor=EDITOR, project=PROJECT,
                             output_dir=out, rpc_port=RPC_PORT, command_line_args=RENDER_ARGS)
    with Simulator(config) as sim:
        world, profile = load_ue_walk(sim)
        # Declare G1 and a fixed camera.
        g1 = world.actors.humanoid("g1", profile, embodiment="g1",
                                   ground_location=dict(zip("XYZ", START_CM)))
        camera = world.actors.sensor("rgb", SensorConfig(
            "rgb", pose=fixed_view(), width=960, height=540, fov=60,
        ))
        # Give G1 a goal and record the walk.
        walk = Navigate(g1, GOAL_CM, speed_cm_s=100, acceptance_radius_cm=15)
        video = out / "camera.mp4"
        world.spawn_all()
        result = world.run(walk, capture=CaptureConfig((Recording(camera, video),)), max_frames=240)
        print(result.state.value, video)
        return video

def fixed_view(y_sign=1):
    return SensorPose(x=320, y=-425 * y_sign, z=185, yaw=127 * y_sign, pitch=-12)

if __name__ == "__main__":
    build()
