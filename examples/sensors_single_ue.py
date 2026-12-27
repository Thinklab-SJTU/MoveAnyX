"""Record the paper's sensor modalities from one UE rig following G1."""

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
    SensorCaptureFuture,
    SensorFrame,
)
from moveanyx.backend.spear import SpearHumanoidConfig
import os
from functools import partial
from pathlib import Path
from unittest.mock import patch
import numpy as np

# Open the sample level and robot assets used in the UE minimal example.
EDITOR = Path("../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor")
PROJECT = Path("results/tutorial_ue_project/CityparkWithEgo.uproject")
# Each sensor writes a numbered NPZ stream under this run directory.
OUTPUT = Path("results/sensors_single_ue")
# Align the camera and flow buffers, and place the ray and motion sensors at the same pose.
WIDTH, HEIGHT, FOV = 480, 270, 60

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

# Preserve native motion vectors and use direct lighting for the comparison.
RENDER_ARGS = {"ExecCmds": "r.MotionBlurQuality 4,r.MotionBlur.Amount 0,"
                          "r.AntiAliasingMethod 0,r.ScreenPercentage 100,"
                          "r.DynamicGlobalIlluminationMethod 0,r.ReflectionMethod 0,"
                          "r.VolumetricFog 0,r.Shadow.Virtual.Enable 0"}
# Use Vulkan for offscreen capture on Linux.
OFFSCREEN_ARGS = {"vulkan": None, "RenderOffscreen": None} if os.name != "nt" else {}
# Offset from the capsule in centimetres so the following rig can see all of G1.
THIRD_PERSON_POSE = SensorPose(x=-230, y=-30, z=105, yaw=8, pitch=-19)

def record():
    # Prepare the level, box and G1 gait.
    OUTPUT.mkdir(parents=True)
    config = SimulatorConfig(backend="spear", editor=EDITOR, project=PROJECT,
                             output_dir=OUTPUT, command_line_args=RENDER_ARGS | OFFSCREEN_ARGS)
    with Simulator(config) as sim:
        world, humanoid = load_ue_walk(sim)

        # Attach the sensors to one rig behind G1 so IMU and GNSS follow the walk.
        g1 = spawn_g1(world, humanoid)
        mount = SensorMount(g1, pose=THIRD_PERSON_POSE)
        image = dict(width=WIDTH, height=HEIGHT, fov=FOV)
        camera = world.actors.sensor("camera", SensorConfig(
            "camera", channels=("rgb", "depth", "normal", "instance"), **image), mount=mount)
        flow = world.actors.sensor("flow", OpticalFlowSensorConfig("flow", **image), mount=mount)
        lidar = world.actors.sensor("lidar", LidarSensorConfig("lidar"), mount=mount)
        radar = world.actors.sensor("radar", RadarSensorConfig("radar"), mount=mount)
        imu = world.actors.sensor("imu", ImuSensorConfig("imu"), mount=mount)
        gnss = world.actors.sensor("gnss", GnssSensorConfig("gnss"), mount=mount)
        # Capture tagged surface vertices in world coordinates for point tracking.
        vertex = world.actors.sensor("vertex", SensorConfig("vertex", channels=("vertex",)))

        # Use the same straight walk as in the three-view example.
        task = walk_to_goal(g1)

        # Label G1 for mesh capture, then record all channels on the same timeline.
        world.spawn_all()
        backend = world.backend
        backend.call(lambda: backend.attach_vertex_tag(g1.value))
        # Let the native motion-vector materials finish warming up before capture.
        world.start()
        world.step(100)
        for sensor in (camera, flow, lidar, radar, imu, gnss):
            sensor.start_data_capture(OUTPUT / sensor.name)
        readback = partial(camera_with_tracks, backend, vertex.value, camera.value)
        with patch.object(camera.value, "capture_async", readback):
            result = world.run(task, max_frames=240)
    print(result.state.value, OUTPUT)


def camera_with_tracks(backend, vertex, camera, *, copy=True):
    # Resolve during end-of-frame readback so depth, IDs and vertices
    # describe the same render state when computing track visibility.
    def read(_):
        frame = backend.capture_point_tracks(vertex, camera, copy=copy)
        tracks = frame.arrays["point_tracking"]
        arrays = {**frame.arrays, **{
            f"track_{key}": {"data": tracks[key]}
            for key in ("world_cm", "visible", "visibility_valid", "chunk_offsets")
        }}
        # Chunk and local vertex index identify each tracked point across frames.
        arrays["track_chunk_keys"] = {"data": np.asarray(tracks["chunk_keys"], dtype=str)}
        return SensorFrame(arrays, frame.metadata)

    return SensorCaptureFuture({}, read)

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
