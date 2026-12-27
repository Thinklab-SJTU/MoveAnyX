"""Retarget one annotated HiPHI carry cycle and print its replay directory."""

from pathlib import Path
from dataclasses import replace
import os
from moveanyx.backend.configuration import make_humanoid, make_simulator
from moveanyx import HiphiAction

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
 'ue_resources': '../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/resources',
 'ue_replay_binding': {'importer': 'Plugins/MoveAnyX/Tools/import_hoi_retarget_to_ue.py',
                       'destination': '/Game/WalkAnywhereRuntime/HiPHI/tutorial',
                       'source_template': 'Support/G1Retarget/smplx_ue_bind_pose.json',
                       'target_rig': 'Support/G1Retarget/g1/g1_mocap_29dof.xml',
                       'target_local_reference': 'Support/G1Retarget/g1_reference_local_rotations.json',
                       'source': {'embodiment': 'smplx',
                                  'mesh': '/Game/SMPL_ACTIONS/SMPL_walk_001.SMPL_walk_001',
                                  'pelvis_calibration_mount': 'smplx:third_person',
                                  'use_legacy_adapter': True,
                                  'import_options': {'skip_missing_bones': False,
                                                     'rotation_basis': 'smplx_blender_to_ue',
                                                     'translation_scale': 0.01}},
                       'target': {'embodiment': 'g1',
                                  'mesh': '/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF',
                                  'use_legacy_adapter': True,
                                  'import_options': {'skip_missing_bones': True,
                                                     'rotation_basis': 'identity',
                                                     'translation_scale': 0.01}}}}

# Choose the exact HiPHI animation and annotated carry cycle.
SOURCE_MOTION = Path("HiPHI/motions/Bringing-carry_0162/motion_actor.bvh")
CYCLE = 3
# Write the retarget result, including the synchronized object track, here.
OUTPUT = Path("results/Carry_0162")

# Run from the checkout root so checked-in and copied examples use the same paths.
HERE = Path.cwd()

# Keep the UE comparison footage sharp and hide navigation debug axes.
HOI_RENDER_ARGS = {"ExecCmds": "r.MotionBlurQuality 0,r.AntiAliasingMethod 1,"
                               "r.ScreenPercentage 100,MoveAnyX.Navigation.ShowAxes 0"}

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

def prepare():
    configure_solver()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    assets = resource("resources")
    action = HiphiAction(
        sample=assets / SOURCE_MOTION,
        cycle=CYCLE,
        smplx_model=resource("model"),
        cache_dir=OUTPUT.resolve() / "conversion",
    )
    replay = action.resolve_replay()
    cfg = settings()
    if cfg["backend"] == "spear":
        from moveanyx.backend.spear.replay.asset_import import bind_hiphi_replay

        simulator, _, _ = hoi_scene(cfg, OUTPUT.resolve())
        replay = bind_hiphi_replay(replay, simulator, cfg["ue_replay_binding"],
                                  base_dir=resource("ue_resources"))
    # Store the exact run directory so carry.py can consume it.
    pointer = OUTPUT / "replay_path.txt"
    with pointer.open("x", encoding="utf-8") as stream:
        stream.write(str(replay) + "\n")
    print(replay)


if __name__ == "__main__":
    prepare()
