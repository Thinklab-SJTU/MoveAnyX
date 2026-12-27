"""Record three RGB and depth cameras while G1 walks past the box in Isaac Sim."""
from pathlib import Path

from moveanyx import SensorConfig, SensorMount, SensorPose, Simulator, SimulatorConfig
from minimal_isaac import ISAAC_Y_SIGN, isaac_runtime, load_isaac_walk
from minimal_walk import fixed_view, spawn_g1, walk_to_goal

# Use the same standalone installation and G1 articulation as the minimal example.
ISAAC_ROOT = Path("../isaac-sim-standalone-5.1.0-linux-x86_64")
ISAAC_G1_USD = Path.cwd() / "results/tutorial_isaac/G1-ready.usda"
# Keep the synchronized RGB and depth arrays together for each viewpoint.
OUTPUT = Path("results/sensors_isaac")

# Put the first camera at eye level, relative to the pelvis in centimetres.
FIRST_PERSON_POSE = SensorPose(x=19, z=54, pitch=-20)
# Offset from the pelvis in centimetres so the following camera can see all of G1.
THIRD_PERSON_POSE = SensorPose(x=-230, y=30, z=115, yaw=-8, pitch=-19)


def record():
    # Prepare the USD scene and the G1 gait.
    OUTPUT.mkdir(parents=True)
    runtime = isaac_runtime(ISAAC_ROOT, OUTPUT)
    with Simulator(SimulatorConfig(backend="isaac", isaac=runtime, output_dir=OUTPUT)) as sim:
        world, humanoid = load_isaac_walk(sim, ISAAC_G1_USD)

        # Declare G1 and the three RGB and depth cameras.
        g1 = spawn_g1(world, humanoid)
        sensors = add_sensor_rigs(world, g1)

        # Use one walking task for the three synchronized views.
        task = walk_to_goal(g1)

        # Start camera capture before running the task.
        world.spawn_all()
        for name, camera in sensors:
            camera.start_data_capture(OUTPUT / name / "camera")
        result = world.run(task, max_frames=240)
    print(f"{result.completed_frames} frames saved to {OUTPUT}")


def add_sensor_rigs(world, g1):
    # The first two cameras follow G1. The third watches from a fixed world pose.
    rigs = (
        ("first_person", SensorPose(), SensorMount(g1, pose=FIRST_PERSON_POSE), 85),
        ("third_person", SensorPose(), SensorMount(g1, pose=THIRD_PERSON_POSE), 75),
        ("fixed", fixed_view(ISAAC_Y_SIGN), None, 60),
    )

    sensors = []
    for name, pose, mount, fov in rigs:
        camera = SensorConfig(f"{name}_camera", channels=("rgb", "depth"),
                              pose=pose, width=480, height=270, fov=fov)
        sensors.append((name, world.actors.sensor(camera.name, camera, mount=mount)))
    return sensors


if __name__ == "__main__":
    record()
