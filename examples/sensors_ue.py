"""Record three sensor rigs while G1 walks past the box in Unreal Engine."""

from moveanyx import (
    Navigate,
    SensorPose,
    GnssSensorConfig,
    ImuSensorConfig,
    LidarSensorConfig,
    OpticalFlowSensorConfig,
    RadarSensorConfig,
    SensorConfig,
    SensorMount,
    Simulator,
    SimulatorConfig,
)
from moveanyx.backend.spear import SpearHumanoidConfig
import os
from pathlib import Path

# Open the same Unreal project and G1 assets used in the minimal example.
EDITOR = Path("../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor")
PROJECT = Path("results/tutorial_ue_project/CityparkWithEgo.uproject")
# Keep all three rigs and the world-space mesh capture in one run folder.
OUTPUT = Path("results/sensors_ue")
# Preserve native motion vectors and use direct lighting for the comparison.
RENDER_ARGS = {"ExecCmds": "r.MotionBlurQuality 4,r.MotionBlur.Amount 0,"
                          "r.AntiAliasingMethod 0,r.ScreenPercentage 100,"
                          "r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,"
                          "r.VolumetricFog 0,r.Shadow.Virtual.Enable 0"}
# Use Vulkan for offscreen capture on Linux.
OFFSCREEN_ARGS = {"vulkan": None, "RenderOffscreen": None} if os.name != "nt" else {}
# Put the first rig at eye level, relative to the character capsule in centimetres.
FIRST_PERSON_POSE = SensorPose(x=19, z=44, pitch=-20)
# Offset from the capsule in centimetres so the following rig can see all of G1.
THIRD_PERSON_POSE = SensorPose(x=-230, y=-30, z=105, yaw=8, pitch=-19)

# World-space XYZ in centimetres. G1 walks 2.7 m along +X at floor level.
START_CM = (-150, 0, 0)
GOAL_CM = (120, 0, 0)
# Place the cube 1 m beside the route. Its centre is half its height above the floor.
BOX_CENTER_CM = (0, 100, 30)
BOX_SIZE_CM = (60, 60, 60)

# The level, mesh, gait, and navigation profile come from the same robot setup.
MAP = "/Game/MoveAnyXMinimal/MinimalFloor"
G1_MESH = "/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF"
UE_G1_WALK = "/Game/MoveAnyXMinimal/g1/Clips/walk.walk"
G1_NAVIGATION = "/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation.DA_Navigation"

def record():
    # Prepare the level, the box, and the G1 gait.
    OUTPUT.mkdir(parents=True)
    config = SimulatorConfig(backend="spear", editor=EDITOR, project=PROJECT,
                             output_dir=OUTPUT, command_line_args=RENDER_ARGS | OFFSCREEN_ARGS)
    with Simulator(config) as sim:
        world, humanoid = load_ue_walk(sim)

        # Declare G1, the three sensor rigs and the shared mesh sensor.
        g1 = spawn_g1(world, humanoid)
        sensors = add_sensor_rigs(world, g1)
        vertex = world.actors.sensor("vertex", SensorConfig("vertex", channels=("vertex",)))

        # Walk past the box while all three rigs record the same steps.
        task = walk_to_goal(g1)

        # Spawn the actors and start the captures before running the task.
        world.spawn_all()
        world.backend.call(lambda: world.backend.attach_vertex_tag(g1.value))
        # Mesh snapshots are sampled twice a second at the default 30 Hz.
        vertex.start_data_capture(OUTPUT / "world" / "vertex", every_n_frames=15)
        for rig, sensor in sensors:
            channel = sensor.name.removeprefix(rig + "_")
            sensor.start_data_capture(OUTPUT / rig / channel)
        result = world.run(task, max_frames=240)
    print(f"{result.completed_frames} frames saved to {OUTPUT}")


def add_sensor_rigs(world, g1):
    # The first two rigs follow G1. The third has a fixed world pose.
    rigs = (
        ("first_person", SensorPose(), SensorMount(g1, pose=FIRST_PERSON_POSE), 85),
        ("third_person", SensorPose(), SensorMount(g1, pose=THIRD_PERSON_POSE), 75),
        ("fixed", fixed_view(), None, 60),
    )

    sensors = []
    for name, pose, mount, fov in rigs:
        view = dict(pose=pose, width=480, height=270, fov=fov)
        configs = (
            SensorConfig(f"{name}_camera", channels=("rgb", "depth", "instance", "normal"), **view),
            OpticalFlowSensorConfig(f"{name}_flow", **view),
            LidarSensorConfig(f"{name}_lidar", pose=pose),
            RadarSensorConfig(f"{name}_radar", pose=pose),
            GnssSensorConfig(f"{name}_gnss", pose=pose),
            ImuSensorConfig(f"{name}_imu", pose=pose),
        )
        for config in configs:
            sensors.append((name, world.actors.sensor(config.name, config, mount=mount)))
    return sensors

def spawn_g1(world, humanoid):
    # Place G1's feet on the floor and face along the direction of travel.
    return world.actors.humanoid("g1", humanoid, embodiment="g1",
                                 ground_location=dict(zip("XYZ", START_CM)),
                                 rotation={"Yaw": 0, "Pitch": 0, "Roll": 0})

def walk_to_goal(g1):
    # The task ends when G1 comes within 15 cm of the goal.
    return Navigate(g1, GOAL_CM, speed_cm_s=100, acceptance_radius_cm=15)

def fixed_view(y_sign=1):
    return SensorPose(x=320, y=-425 * y_sign, z=185, yaw=127 * y_sign, pitch=-12)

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

if __name__ == "__main__":
    record()
