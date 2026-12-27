"""Record three sensor rigs while G1 walks past the box in Unreal Engine."""
import os
from pathlib import Path

from moveanyx import (GnssSensorConfig, ImuSensorConfig, LidarSensorConfig,
                      OpticalFlowSensorConfig, RadarSensorConfig, SensorConfig,
                      SensorMount, SensorPose, Simulator, SimulatorConfig)
from minimal import load_ue_walk
from minimal_walk import fixed_view, spawn_g1, walk_to_goal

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


if __name__ == "__main__":
    record()
