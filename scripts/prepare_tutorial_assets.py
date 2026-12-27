"""Prepare the tutorial's original walk for Isaac Sim or install it in Unreal."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from moveanyx.motion.articulation import ArticulationClip
from moveanyx.retarget import MotionSource, prepare_motion_source
from scripts.retarget_multi_humanoid import retarget


REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO.parent / "MoveAnyX-Asset-Folders"
UE_SAMPLE = ASSETS / "ue/MoveAnyX-SampleAssets"
ROBOT = UE_SAMPLE / "resources/registration/models/g1"
SUPPORT = UE_SAMPLE / "resources/Support/G1Retarget"
ISAAC_SAMPLE = ASSETS / "isaac/MoveAnyX-G1-Assets"
ISAAC_PHYSICS = ASSETS / "isaac-g1-physics-6.0.1/MoveAnyX-G1-Assets/physics/g1.usda"
MODEL = ASSETS / "external-models/smplx/SMPLX_NEUTRAL.npz"
MESH = "/Game/WalkAnywhereWorlds/G1Skeletal/SK_G1_29DoF.SK_G1_29DoF"


def prepare_walk(args):
    model = args.model.resolve(strict=True)
    source_file = args.source.resolve(strict=True)
    blender = args.blender.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = MotionSource(source_file, "mixamo-fbx", metadata={
        "blender": str(blender),
        "model": str(model),
        "foot_contact": True,
    })
    canonical = prepare_motion_source(source, out / "source")
    output = out / "g1_walk_forward.npz"
    report = retarget(SimpleNamespace(
        robot="unitree_g1", input=canonical.path, output=output,
        smplx_model_root=model.parent.parent, smplx_model_file=model, gmr_root=args.gmr_root,
        hoi_retarget_root=None, robot_xml=ROBOT / "robot.xml",
        ik_profile=ROBOT / "ik.json", solver_package="gmr",
        source_profile="smplx", root_heading_degrees=0.,
        solver="daqp", target_fps=30., ground_each_frame=True,
    ))
    if not report["passed"]:
        raise RuntimeError(f"G1 retargeting failed. See {output.with_suffix('.json')}")
    ArticulationClip.load(output)
    print(output)


def bind_isaac(args):
    physics = args.physics_usd.resolve(strict=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    text = (ISAAC_SAMPLE / "G1.usda").read_text(encoding="utf-8")
    reference = f"@{physics.as_posix()}@"
    if physics == ISAAC_PHYSICS.resolve():
        # The tutorial gait targets the base 29-joint model.
        reference += '''
    variants = {
        string left_hand = "None"
        string right_hand = "None"
    }
'''
    text = text.replace("@./physics/g1.usda@", reference)
    visual = (ISAAC_SAMPLE / "g1_visual.usda").resolve(strict=True)
    text = text.replace("@./g1_visual.usda@", f"@{visual.as_posix()}@")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    print(output)


def install_ue(args):
    from moveanyx.backend.spear.replay.asset_import import (
        run_editor_import_jobs, write_articulation_tracks,
    )

    project = args.project.resolve(strict=True)
    editor = args.editor.resolve(strict=True)
    importer = (project.parent / "Plugins/MoveAnyX/Tools/import_hoi_retarget_to_ue.py").resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    track_file = out / "tracks.json"
    write_articulation_tracks(args.clip, track_file, args.robot_xml, args.reference)
    job = dict(track_json=str(track_file), destination=args.animation, reference_skeletal_mesh=args.mesh,
               translation_scale=args.translation_scale, loop=not args.animation_only)
    if not args.animation_only:
        job["navigation"] = {"asset": args.navigation_profile, "clip_yaw_offset": args.clip_yaw_offset}
    report, = run_editor_import_jobs(project, editor, importer, [job], out)
    print(report["animation"])
    if not args.animation_only:
        print(report["navigation"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(required=True)
    walk = operations.add_parser("walk", help="Retarget the original Mixamo FBX")
    walk.set_defaults(run=prepare_walk)
    walk.add_argument("--blender", type=Path, required=True)
    walk.add_argument("--gmr-root", type=Path, default=REPO.parent / "GMR")
    walk.add_argument("--model", type=Path, default=MODEL)
    walk.add_argument("--source", type=Path,
                      default=ASSETS / "motion-sources/resources/Motions/Mixamo/walk_forward.fbx")
    walk.add_argument("--output", type=Path, default=Path("results/tutorial_walk"))

    isaac = operations.add_parser("isaac", help="Bind the visual USD to an installed G1 articulation")
    isaac.set_defaults(run=bind_isaac)
    isaac.add_argument("--physics-usd", type=Path,
        default=ISAAC_PHYSICS)
    isaac.add_argument("--output", type=Path, default=Path("results/tutorial_isaac/G1-ready.usda"))

    ue = operations.add_parser("ue", help="Install a joint clip on a UE skeletal mesh")
    ue.set_defaults(run=install_ue)
    ue.add_argument("--editor", required=True, type=Path)
    ue.add_argument("--project", type=Path, default=Path("results/tutorial_ue_project/CityparkWithEgo.uproject"))
    ue.add_argument("--clip", type=Path, default=Path("results/tutorial_walk/g1_walk_forward.npz"))
    ue.add_argument("--mesh", default=MESH)
    # The tutorial G1 rig uses the authored G1 reference axes and mesh scale.
    ue.add_argument("--robot-xml", type=Path, default=ROBOT / "robot.xml")
    ue.add_argument("--reference", type=Path, default=SUPPORT / "g1_reference_local_rotations.json")
    ue.add_argument("--translation-scale", type=float, default=0.01)
    ue.add_argument("--animation", default="/Game/MoveAnyXMinimal/g1/Clips/walk")
    ue.add_argument("--navigation-profile",
                    default="/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation")
    ue.add_argument("--animation-only", action="store_true", help="Skip the locomotion profile")
    ue.add_argument("--clip-yaw-offset", type=float, default=0.)
    ue.add_argument("--output", type=Path, default=Path("results/tutorial_walk_ue"))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
