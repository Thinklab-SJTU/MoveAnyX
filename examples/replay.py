"""Play an animation already bound to the chosen embodiment's skeleton."""

from pathlib import Path
from moveanyx import CaptureConfig, Play, Recording, Reference, SensorConfig, Simulator
from moveanyx.backend.configuration import make_humanoid, make_simulator

# Set the input paths and task options before running the example.
SETTINGS = {'backend': 'spear',
 'editor': '../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor',
 'project': 'results/tutorial_ue_project/CityparkWithEgo.uproject',
 'level': '/Game/MoveAnyXMinimal/MinimalFloor',
 'isaac_root': '../isaac-sim-standalone-5.1.0-linux-x86_64',
 'isaac_level': '../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets/WalkScene.usda',
 'embodiment': 'g1',
 'character': '/Script/Engine.Character',
 'animations': {'clip': '/Game/MoveAnyX/Replay/G1Replay.G1Replay'},
 'isaac_humanoid': {'robot': 'unitree_g1_29dof',
                    'usd_path': 'results/tutorial_isaac/G1-ready.usda',
                    'animation_assets': {'clip': 'results/retarget/unitree_g1.npz'}},
 'spear_humanoid': {'skeletal_mesh_path': '/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF'},
 'start': [-350, -250, 0],
 'action': 'clip'}

# Use a different directory to keep the previous source or humanoid comparison.
OUTPUT = Path("results/replay")

# Run from the checkout root so checked-in and copied examples use the same paths.
HERE = Path.cwd()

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

def read_settings():
    return dict(SETTINGS)

if __name__ == "__main__":
    record()
