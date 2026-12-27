"""Record ten synchronized channels from one rig following G1 in Isaac Sim."""

import moveanyx.backend.isaac as isaac
from dataclasses import replace
from pathlib import Path
from moveanyx import (
    Play,
    Reference,
    SensorConfig,
    SensorMount,
    SensorPose,
    Simulator,
    SimulatorConfig,
)

# Use the Isaac Sim 6.0.1 standalone installation and the prepared G1 assets.
ISAAC_ROOT = Path("../isaac-sim-standalone-6.0.1-linux-x86_64")
ASSETS = Path.cwd() / "../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets"
ISAAC_G1_USD = Path.cwd() / "results/tutorial_isaac/G1-ready.usda"
SCENE = Path(isaac.__file__).parent / "assets/validation_world.usda"
# Use the sample gait, or set this path to a newly retargeted G1 clip.
WALK_CLIP = Path.cwd() / "results/tutorial_walk/g1_walk_forward.npz"
# Each sample contains the camera arrays and spatial sensor data on one clock.
OUTPUT = Path("results/sensors_single_isaac")
# Match the single-view rig's image size and horizontal field of view.
WIDTH, HEIGHT, FOV = 480, 270, 68
FOLLOW_POSE = SensorPose(x=-265, y=-125, z=120, pitch=-19, yaw=24)
CHANNELS = ("rgb", "depth", "normal", "instance", "optical_flow", "vertex",
            "lidar", "radar", "imu", "gnss")

def record():
    # Prepare the USD scene and G1 gait.
    OUTPUT.mkdir(parents=True)
    runtime = replace(isaac_runtime(ISAAC_ROOT, OUTPUT),
                      sensor_array_transport="binary")
    with Simulator(SimulatorConfig(backend="isaac", isaac=runtime, output_dir=OUTPUT)) as sim:
        world = sim.load_world(str(SCENE))
        humanoid = isaac.IsaacHumanoidConfig(
            name="g1", usd_path=ISAAC_G1_USD, animation_assets={"walk_forward": WALK_CLIP},
        )

        # Mount one full-channel sensor rig behind G1.
        g1 = world.actors.humanoid("g1", humanoid, ground_location={"X": 0, "Y": 0, "Z": 0})
        camera = world.actors.sensor("camera", SensorConfig(
            "camera", channels=CHANNELS, width=WIDTH, height=HEIGHT, fov=FOV),
            mount=SensorMount(g1, pose=FOLLOW_POSE))

        # Play one traversal of the registered straight-walk clip.
        task = Play(g1, Reference("walk_forward"))

        # Initialize the render products, then record on the task's own timeline.
        world.spawn_all()
        world.start()
        camera.value.capture()
        camera.start_data_capture(OUTPUT / "camera")
        result = world.run(task, max_frames=240, render=False)
        camera.stop_capture()
    print(result.state.value, OUTPUT)

def isaac_runtime(root, out):
    return isaac.IsaacBackendConfig(isaac_root=root, headless=True,
                                    log_dir=out / "runtime", startup_timeout_seconds=600)

if __name__ == "__main__":
    record()
