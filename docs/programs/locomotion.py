"""Walk a route using the installed G1 locomotion assets."""
from pathlib import Path
from moveanyx import CaptureConfig, Navigate, Recording, SensorConfig, Sequence, Simulator
from moveanyx.backend.configuration import make_humanoid, make_simulator
from backend_settings import HERE, read_settings

# Store the route video here. Pick a new directory when comparing another route.
OUTPUT = Path("results/locomotion")


def record():
    # Prepare the world and bind the G1 gait.
    cfg = read_settings()
    OUTPUT.mkdir(parents=True)
    simulator, level, view = make_simulator(cfg, OUTPUT, base_dir=HERE)
    profile = make_humanoid(cfg, base_dir=HERE)
    with Simulator(simulator) as sim:
        world = sim.load_world(level, fix_map=True)
        # Declare G1 and its overview camera.
        walker = world.actors.humanoid("g1", profile, embodiment=cfg["embodiment"],
                                      ground_location=dict(zip("XYZ", cfg["start"])))
        camera = world.actors.sensor("overview", SensorConfig("overview", pose=view,
                                     width=960, height=540, fov=75))

        # Each Navigate leg starts where the previous leg ended.
        task = Sequence(tuple(
            Navigate(walker, tuple(point), speed_cm_s=100, acceptance_radius_cm=25)
            for point in cfg["waypoints"]
        ))

        # Run the route and record the camera.
        video = OUTPUT / "rgb.mp4"
        capture = CaptureConfig((Recording(camera, video, fps=30),))
        world.spawn_all()
        result = world.run(task, capture=capture, max_frames=900)
    print(result.state.value, video)


if __name__ == "__main__":
    record()
