"""Play an animation already bound to the chosen embodiment's skeleton."""
from pathlib import Path
from moveanyx import CaptureConfig, Play, Recording, Reference, SensorConfig, Simulator
from moveanyx.backend.configuration import make_humanoid, make_simulator
from backend_settings import HERE, read_settings

# Use a different directory to keep the previous source or humanoid comparison.
OUTPUT = Path("results/replay")


def record():
    # Prepare the world and bind the source clip to the chosen skeleton.
    cfg = read_settings()
    OUTPUT.mkdir(parents=True)
    simulator, level, view = make_simulator(cfg, OUTPUT, base_dir=HERE)
    profile = make_humanoid(cfg, base_dir=HERE)
    with Simulator(simulator) as sim:
        world = sim.load_world(level)
        # Declare the humanoid and its overview camera.
        actor = world.actors.humanoid("ego", profile, embodiment=cfg["embodiment"],
                                      ground_location=dict(zip("XYZ", cfg["start"])))
        camera = world.actors.sensor("overview", SensorConfig("overview", pose=view,
                                     width=960, height=540, fov=75))

        # Reference names the animation from the humanoid profile.
        task = Play(actor, (Reference(cfg["action"]),))

        # Play the clip and record the camera.
        video = OUTPUT / "rgb.mp4"
        capture = CaptureConfig((Recording(camera, video, fps=30),))
        world.spawn_all()
        result = world.run(task, capture=capture, max_frames=1800)
    print(result.state.value, video)


if __name__ == "__main__":
    record()
