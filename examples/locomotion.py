"""Walk a route using the installed G1 locomotion assets."""

from pathlib import Path
from moveanyx import CaptureConfig, Navigate, Recording, SensorConfig, Sequence, Simulator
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
 'animations': {'walk_forward': '/Game/MoveAnyXMinimal/g1/Clips/walk.walk',
                'motion_walk_forward': '/Game/MoveAnyXMinimal/g1/Clips/walk.walk'},
 'isaac_humanoid': {'robot': 'unitree_g1_29dof',
                    'usd_path': 'results/tutorial_isaac/G1-ready.usda',
                    'animation_assets': {'walk_forward': 'results/tutorial_walk/g1_walk_forward.npz'}},
 'spear_humanoid': {'skeletal_mesh_path': '/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF',
                    'navigation_profile_path': '/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation.DA_Navigation'},
 'bank': '',
 'start': [-150, 0, 0],
 'waypoints': [[120, 0, 0]]}

# Store the route video here. Pick a new directory when comparing another route.
OUTPUT = Path("results/locomotion")

# Run from the checkout root so checked-in and copied examples use the same paths.
HERE = Path.cwd()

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

def read_settings():
    return dict(SETTINGS)

if __name__ == "__main__":
    record()
