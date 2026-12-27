"""Record three RGB and depth cameras while G1 walks past the box in Isaac Sim."""

from pathlib import Path
import moveanyx.backend.isaac as isaac
from moveanyx import Navigate, SensorPose, SensorConfig, SensorMount, Simulator, SimulatorConfig

# Use the same standalone installation and G1 articulation as the minimal example.
ISAAC_ROOT = Path("../isaac-sim-standalone-5.1.0-linux-x86_64")
ISAAC_G1_USD = Path.cwd() / "results/tutorial_isaac/G1-ready.usda"
# Keep the synchronized RGB and depth arrays together for each viewpoint.
OUTPUT = Path("results/sensors_isaac")
# Put the first camera at eye level, relative to the pelvis in centimetres.
FIRST_PERSON_POSE = SensorPose(x=19, z=54, pitch=-20)
# Offset from the pelvis in centimetres so the following camera can see all of G1.
THIRD_PERSON_POSE = SensorPose(x=-230, y=30, z=115, yaw=-8, pitch=-19)

# Read the floor and cube from the adjacent source asset folder.
ASSETS = Path.cwd() / "../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets"
# Flip the lateral offsets to place the camera on the same side in both backends.
ISAAC_Y_SIGN = -1

# World-space XYZ in centimetres. G1 walks 2.7 m along +X at floor level.
START_CM = (-150, 0, 0)
GOAL_CM = (120, 0, 0)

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

def isaac_runtime(root, out):
    return isaac.IsaacBackendConfig(isaac_root=root, headless=True,
                                    log_dir=out / "runtime", startup_timeout_seconds=600)

def load_isaac_walk(sim, robot_usd):
    profile = isaac.IsaacHumanoidConfig(robot="unitree_g1_29dof", usd_path=robot_usd,
        animation_assets={"walk_forward": Path.cwd() / "results/tutorial_walk/g1_walk_forward.npz"})
    return sim.load_world(str(ASSETS / "WalkScene.usda")), profile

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

if __name__ == "__main__":
    record()
