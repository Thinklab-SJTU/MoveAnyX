"""Walk a G1 past a stationary box and record it with Isaac Sim."""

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
import moveanyx.backend.isaac as isaac

# The standalone installation provides the Python that launches the simulator.
ISAAC_ROOT = Path("../isaac-sim-standalone-5.1.0-linux-x86_64")
# Use a new directory for each recording to keep earlier takes.
OUTPUT = Path("results/minimal_isaac")
# The robot USD must match the joints in the sample gait.
ISAAC_G1_USD = Path.cwd() / "results/tutorial_isaac/G1-ready.usda"
# Read the floor and cube from the adjacent source asset folder.
ASSETS = Path.cwd() / "../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets"
# Flip the lateral offsets to place the camera on the same side in both backends.
ISAAC_Y_SIGN = -1

# World-space XYZ in centimetres. G1 walks 2.7 m along +X at floor level.
START_CM = (-150, 0, 0)
GOAL_CM = (120, 0, 0)

def isaac_runtime(root, out):
    return isaac.IsaacBackendConfig(isaac_root=root, headless=True,
                                    log_dir=out / "runtime", startup_timeout_seconds=600)


def load_isaac_walk(sim, robot_usd):
    profile = isaac.IsaacHumanoidConfig(robot="unitree_g1_29dof", usd_path=robot_usd,
        animation_assets={"walk_forward": Path.cwd() / "results/tutorial_walk/g1_walk_forward.npz"})
    return sim.load_world(str(ASSETS / "WalkScene.usda")), profile


def build():
    out = OUTPUT
    out.mkdir(parents=True)
    config = SimulatorConfig(backend="isaac", output_dir=out,
                             isaac=isaac_runtime(ISAAC_ROOT, out))
    with Simulator(config) as sim:
        world, profile = load_isaac_walk(sim, ISAAC_G1_USD)
        # Declare G1 and a fixed camera.
        g1 = world.actors.humanoid("g1", profile, embodiment="g1",
                                   ground_location=dict(zip("XYZ", START_CM)))
        camera = world.actors.sensor("rgb", SensorConfig(
            "rgb", pose=fixed_view(ISAAC_Y_SIGN), width=960, height=540, fov=60,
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
