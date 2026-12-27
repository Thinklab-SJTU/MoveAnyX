"""Record the paper's sensor modalities from one UE rig following G1."""
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from moveanyx import (GnssSensorConfig, ImuSensorConfig, LidarSensorConfig,
                      OpticalFlowSensorConfig, RadarSensorConfig, SensorCaptureFuture,
                      SensorConfig, SensorFrame, SensorMount, Simulator, SimulatorConfig)
from minimal import load_ue_walk
from minimal_walk import spawn_g1, walk_to_goal
from sensors_ue import OFFSCREEN_ARGS, RENDER_ARGS, THIRD_PERSON_POSE

# Open the sample level and robot assets used in the UE minimal example.
EDITOR = Path("../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor")
PROJECT = Path("results/tutorial_ue_project/CityparkWithEgo.uproject")
# Each sensor writes a numbered NPZ stream under this run directory.
OUTPUT = Path("results/sensors_single_ue")
# Align the camera and flow buffers, and place the ray and motion sensors at the same pose.
WIDTH, HEIGHT, FOV = 480, 270, 60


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


if __name__ == "__main__":
    record()
