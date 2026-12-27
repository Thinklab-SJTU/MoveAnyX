"""Install fresh animation tracks against the configured UE skeletal mesh."""

from fractions import Fraction
import json
import os
from pathlib import Path

import unreal


def install_animation(job, tools):
    mesh = unreal.load_asset(job["reference_skeletal_mesh"])
    if not isinstance(mesh, unreal.SkeletalMesh):
        raise ValueError(f"Missing skeletal mesh: {job['reference_skeletal_mesh']}")
    skeleton = mesh.get_editor_property("skeleton")
    track_file = Path(job["track_json"]).resolve(strict=True)
    payload = json.loads(track_file.read_text(encoding="utf-8"))
    if payload["format"] != "unreal-animation-tracks-v1":
        raise ValueError(f"Unsupported track format: {track_file}")
    frames = int(payload["frames"])
    rate = Fraction(payload["fps"]).limit_denominator(1001)
    if frames < 2 or rate <= 0:
        raise ValueError(f"Invalid source animation clock: {track_file}")
    basis = job.get("rotation_basis", "identity")
    if basis not in ("identity", "smplx_blender_to_ue"):
        raise ValueError(f"Unknown rotation basis: {basis}")
    reflected = basis == "smplx_blender_to_ue"

    destination = job["destination"].rstrip("/")
    if unreal.EditorAssetLibrary.does_asset_exist(destination):
        raise FileExistsError(destination)
    folder, name = destination.rsplit("/", 1)
    factory = unreal.AnimSequenceFactory()
    factory.set_editor_property("target_skeleton", skeleton)
    factory.set_editor_property("preview_skeletal_mesh", mesh)
    animation = tools.create_asset(name, folder, unreal.AnimSequence, factory)
    if not isinstance(animation, unreal.AnimSequence):
        raise RuntimeError(f"Could not create {destination}")

    scale = float(job.get("translation_scale", 1.0))
    controller = animation.controller
    controller.open_bracket("Import MoveAnyX bone tracks", False)
    try:
        controller.remove_all_bone_tracks(False)
        controller.set_frame_rate(unreal.FrameRate(rate.numerator, rate.denominator), False)
        controller.set_number_of_frames(unreal.FrameNumber(frames - 1), False)
        for track in payload["tracks"]:
            bone = track["name"]
            if not controller.add_bone_curve(bone, False):
                if job.get("skip_missing_bones", False):
                    continue
                raise ValueError(f"Missing bone in {mesh.get_path_name()}: {bone}")
            rest = unreal.WalkAnywhereSkeletalLibrary.get_reference_bone_transform(mesh, bone)
            rotations = [
                unreal.Quat(-x, y, -z, w) if reflected else unreal.Quat(x, y, z, w)
                for w, x, y, z in track["rotations_wxyz"]
            ]
            positions = [rest.translation] * frames
            if track["positions_cm"] is not None:
                positions = [
                    unreal.Vector(x * scale, -z * scale, -y * scale) if reflected
                    else unreal.Vector(x * scale, y * scale, z * scale)
                    for x, y, z in track["positions_cm"]
                ]
            if len(rotations) != frames or len(positions) != frames:
                raise ValueError(f"{bone} does not match the source animation clock")
            if not controller.set_bone_track_keys(
                bone, positions, rotations, [rest.scale3d] * frames, False
            ):
                raise RuntimeError(f"Could not install bone track: {bone}")
    finally:
        controller.close_bracket(False)

    if job.get("loop", False):
        animation.set_editor_property("loop", True)
    animation.set_editor_property("enable_root_motion", False)
    manager = getattr(unreal, "AssetCompilingManager", None)
    if manager is not None:
        manager.get().finish_all_compilation()
    if abs(animation.get_play_length() - (frames - 1) / float(rate)) > 1e-4:
        raise ValueError(f"Unreal changed the source clock for {destination}")
    if not unreal.EditorAssetLibrary.save_loaded_asset(animation):
        raise RuntimeError(f"Could not save {destination}")
    return animation, dict(
        animation=animation.get_path_name(), reference_mesh=mesh.get_path_name(),
        track_json=str(track_file), source_frames=frames, source_fps=float(payload["fps"]),
        skeleton=skeleton.get_path_name(),
        compressed_sampled_keys=int(animation.get_editor_property("number_of_sampled_keys")),
    )


def install_navigation(spec, animation, tools):
    path = spec["asset"]
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        raise FileExistsError(path)
    folder, name = path.rsplit("/", 1)
    cls = unreal.load_class(None, "/Script/MoveAnyX.HumanoidNavigationProfile")
    factory = unreal.DataAssetFactory()
    factory.set_editor_property("data_asset_class", cls)
    profile = tools.create_asset(name, folder, cls, factory)
    if profile is None:
        raise RuntimeError(f"Could not create navigation profile {path}")
    profile.set_editor_property("forward_walk", animation)
    profile.set_editor_property("clip_yaw_offset", float(spec.get("clip_yaw_offset", 0.0)))
    if not unreal.EditorAssetLibrary.save_loaded_asset(profile):
        raise RuntimeError(f"Could not save navigation profile {path}")
    return profile.get_path_name()


def main():
    manifest = Path(os.environ["MOVEANYX_UE_IMPORT_MANIFEST"]).resolve(strict=True)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    report_path = manifest.with_name("ue_import_report.json")
    if report_path.exists():
        raise FileExistsError(report_path)
    rows = []
    for job in json.loads(manifest.read_text(encoding="utf-8"))["jobs"]:
        animation, row = install_animation(job, tools)
        if "navigation" in job:
            row["navigation"] = install_navigation(job["navigation"], animation, tools)
        rows.append(row)
    with report_path.open("x", encoding="utf-8") as report:
        json.dump({"results": rows}, report, indent=2)


if __name__ == "__main__":
    main()
