"""Carry a box with G1 using a freshly prepared motion."""

from pathlib import Path
from dataclasses import replace
import os
from moveanyx import (
    HiphiAction,
    SensorPose,
    Adaptation,
    CaptureConfig,
    HiphiHoiNavRequest,
    Interact,
    ObjectMotionGoal,
    Recording,
    Route,
    SensorConfig,
    Simulator,
    TaskSpec,
)
from moveanyx.backend.configuration import make_humanoid, make_simulator
import numpy as np
from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh
from moveanyx.tasks.hoi_profiles import HoiNavReference

# Set the input paths and task options before running the example.
SETTINGS = {'backend': 'spear',
 'editor': '../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor',
 'project': 'results/tutorial_ue_project/CityparkWithEgo.uproject',
 'level': '/Game/MoveAnyXMinimal/MinimalFloor',
 'isaac_root': '../isaac-sim-standalone-5.1.0-linux-x86_64',
 'isaac_level': '../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets/WalkScene.usda',
 'g1_usd': 'results/tutorial_isaac/G1-ready.usda',
 'embodiment': 'g1',
 'character': '/Script/Engine.Character',
 'animations': {'walk_forward': '/Game/MoveAnyXMinimal/g1/Clips/walk.walk',
                'motion_walk_forward': '/Game/MoveAnyXMinimal/g1/Clips/walk.walk'},
 'isaac_humanoid': {'robot': 'unitree_g1_29dof',
                    'usd_path': 'results/tutorial_isaac/G1-ready.usda',
                    'animation_assets': {'walk_forward': 'results/tutorial_walk/g1_walk_forward.npz'}},
 'spear_humanoid': {'skeletal_mesh_path': '/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF'},
 'resources': '../MoveAnyX-Asset-Folders/motion-sources/resources',
 'model': '../MoveAnyX-Asset-Folders/external-models/smplx/SMPLX_NEUTRAL.npz',
 'solver': '../HOI-Retarget',
 'box': '../MoveAnyX-Asset-Folders/motion-sources/resources/HiPHI/object_meshes/Box_H_1.obj',
 'carry': 'results/Carry_0162/replay_path.txt'}

# Keep the adapted motion and camera recording together for this carry.
OUTPUT = Path("results/hoi_nav")

# Run from the checkout root so checked-in and copied examples use the same paths.
HERE = Path.cwd()

# Use the same overview framing for selected and searched carries so both show G1 and the box.
VIEW = SensorPose(x=-70, y=-625, z=151, yaw=111, pitch=-9)
# Keep the UE comparison footage sharp and hide navigation debug axes.
HOI_RENDER_ARGS = {"ExecCmds": "r.MotionBlurQuality 0,r.AntiAliasingMethod 1,"
                               "r.ScreenPercentage 100,MoveAnyX.Navigation.ShowAxes 0"}

def record():
    # Prepare the G1 profile, carry reference and matching box mesh.
    cfg = settings()
    configure_solver()
    out = OUTPUT.resolve()
    out.mkdir(parents=True)
    simulator, level, humanoid = hoi_scene(cfg, out, transition=0.5)
    body = cfg["embodiment"]
    mesh = resource("box")
    replay = resource("carry")
    if replay.suffix == ".txt":
        # Follow the pointer written by convert_carry.py.
        replay = Path(replay.read_text(encoding="utf-8").strip())
    source = HiphiAction(replay=replay, smplx_model=resource("model"))
    vertices, _ = read_object_mesh(mesh)
    size = tuple(np.ptp(vertices, axis=0) * 100)
    # Put the centre of the box half its height above the floor.
    start = (-300, -230, size[2] / 2)
    end = (-100, -230, start[2])
    with Simulator(simulator) as sim:
        world = sim.load_world(level, fix_map=True)
        # Declare the actors and the overview camera.
        g1 = world.actors.humanoid("g1", humanoid, embodiment=body,
                                   ground_location=dict(X=-350, Y=-250, Z=0))
        box = world.actors.box("box", size, location=dict(zip("XYZ", start)))
        camera = world.actors.sensor("rgb", SensorConfig(
            "rgb", pose=VIEW, width=960, height=540, fov=57,
        ))

        # Adapt the carry reference to a route anchored on the box.
        request = HiphiHoiNavRequest(
            source, body, start, end, out / "solver",
            humanoid_config=humanoid, interaction_type="carry", walking_speed_cm_s=55.47,
            task_object_mesh=mesh, source_object_mesh=mesh,
            preserve_native_object_geometry=True, retain_foot_state_during_blends=True,
            task_hand_pose_policy="object_relative_pose_v2",
            foot_lock_enabled=True, foot_grounding_enabled=True,
        )
        motion = world.resources.motion("carry", HoiNavReference(request))
        route = Route((start, end), anchor="object")
        task = TaskSpec(Interact(g1, box, "carry", ObjectMotionGoal(end, route)),
                        motion=motion, adaptation=Adaptation(mode="contact"))

        # Execute the task and record the camera.
        video = out / "rgb.mp4"
        capture = CaptureConfig((Recording(camera, video, fps=30),))
        world.spawn_all()
        result = world.run(task, capture=capture, max_frames=1000)
    print(result.state.value, video)

def settings():
    return dict(SETTINGS)

def resource(key):
    return (HERE / Path(settings()[key]).expanduser()).resolve(strict=True)

def configure_solver():
    """Pass the configured HOI-Retarget checkout to the solver subprocess."""
    solver = resource("solver")
    os.environ["MOVEANYX_HOI_RETARGET_ROOT"] = str(solver)
    os.environ["HOI_RETARGET_ASSETS"] = str(solver / "assets")

def hoi_scene(cfg, out, *, transition=0.0):
    simulator, level, _ = make_simulator(cfg, out, base_dir=HERE, command_line_args=HOI_RENDER_ARGS)
    humanoid = make_humanoid(cfg, base_dir=HERE)
    if cfg["backend"] == "spear":
        humanoid = replace(humanoid, anim_transition=transition)
    return simulator, level, humanoid

if __name__ == "__main__":
    record()
