"""Generate and bind UE assets for a fresh paired HiPHI replay."""
import json
import math
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.motion.articulation import ArticulationClip
from moveanyx.replay.tracks import PairedSkeletalTracks


def _source_tracks(replay, output, template):
    from moveanyx.retarget._skeleton_io.contract import SMPLXMotion
    from moveanyx.retarget._skeleton_io.math3d import quat_from_rotvec
    from moveanyx.retarget._skeleton_io.model import HumanoidProfile, Motion, Skeleton, load_internal, save_internal
    from moveanyx.retarget._skeleton_io.targets import _as_internal
    from moveanyx.retarget._skeleton_io.unreal import write_unreal_tracks

    with np.load(replay.parent / "smplx_fitted.npz") as fit:
        count = len(fit["root_orient"])
        pose = np.concatenate((fit["root_orient"], fit["pose_body"], np.zeros((count, 9)),
                               fit["left_hand_pose"], fit["right_hand_pose"]), axis=1)
        motion = SMPLXMotion(quat_from_rotvec(pose.reshape(count, 55, 3)), fit["trans"],
                            float(fit["mocap_frame_rate"]), str(fit["gender"]), fit["betas"])
    if template.suffix == ".json":
        rest = json.loads(template.read_text(encoding="utf-8"))
        skeleton = Skeleton(tuple(rest["names"]), np.asarray(rest["parents"], dtype=int),
                            np.asarray(rest["rest_offsets"], dtype=float),
                            np.asarray(rest["rest_rotations"], dtype=float))
        identity = np.tile([1., 0., 0., 0.], (1, len(skeleton.names), 1))
        bind_pose = Motion(skeleton, identity, np.zeros((1, 3)), motion.fps)
        profile = HumanoidProfile({})
    else:
        bind_pose, profile = load_internal(template)
    internal = output.with_suffix(".npz")
    save_internal(internal, _as_internal(motion, bind_pose), profile)
    write_unreal_tracks(internal, output, target_fps=motion.fps)


def write_articulation_tracks(clip_path, output, xml, local_reference):
    """Read named joint motion and export calibrated local UE bone tracks."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml))
    order = tuple(model.joint(i).name for i in range(model.njnt)
                  if model.jnt_qposadr[i] >= 7)
    clip = ArticulationClip.load(clip_path, joint_order=order)
    if set(clip.dof_names) != set(order) or len(order) + 7 != model.nq:
        raise ValueError("The trajectory does not match the configured MuJoCo rig")
    columns = [7 + clip.dof_names.index(name) for name in order]
    qpos = clip.qpos[:, [*range(7), *columns]]
    fps = clip.fps
    body_names = [model.body(i).name for i in range(1, model.nbody)]
    parents = model.body_parentid[1:]
    reference = json.loads(local_reference.read_text(encoding="utf-8"))
    reference_world = [Rotation.identity()]
    for name, parent in zip(body_names, parents, strict=True):
        reference_world.append(reference_world[parent] * Rotation.from_quat(reference[name]))

    state = mujoco.MjData(model)
    reflect = np.diag([1., -1., 1.])
    state.qpos[:] = 0.
    state.qpos[3] = 1.
    mujoco.mj_forward(model, state)
    reference_basis = np.stack([r.as_matrix() for r in reference_world])
    aligned_rest = reflect @ state.xmat.reshape(-1, 3, 3) @ reflect
    alignment = np.swapaxes(aligned_rest, 1, 2) @ reference_basis
    rotations = np.empty((len(qpos), len(body_names), 4))
    for frame, pose in enumerate(qpos):
        state.qpos[:] = pose
        mujoco.mj_forward(model, state)
        world = (reflect @ state.xmat.reshape(-1, 3, 3) @ reflect) @ alignment
        world[0] = np.eye(3)
        local = np.swapaxes(world[parents], 1, 2) @ world[1:]
        rotations[frame] = Rotation.from_matrix(local).as_quat()[:, [3, 0, 1, 2]]
    signs = np.where(np.sum(rotations[1:] * rotations[:-1], axis=2) < 0, -1, 1)
    rotations[1:] *= np.cumprod(signs, axis=0)[..., None]
    root_cm = (qpos[:, :3] * [100., -100., 100.]).tolist()
    tracks = [
        dict(name=name, positions_cm=root_cm if i == 0 else None,
             rotations_wxyz=rotations[:, i].tolist())
        for i, name in enumerate(body_names)
    ]
    output.write_text(json.dumps(dict(format="unreal-animation-tracks-v1",
                                     frames=len(qpos), fps=fps, tracks=tracks)), encoding="utf-8")


def run_editor_import_jobs(project, editor, importer, jobs, output):
    """Import tracks in the installed plugin's editor process and read its report."""
    request = output / "ue_import_manifest.json"
    request.write_text(json.dumps(dict(schema=1, jobs=jobs), indent=2), encoding="utf-8")
    env = {**os.environ, "MOVEANYX_UE_IMPORT_MANIFEST": str(request)}
    cli = editor.with_name("UnrealEditor-Cmd.exe") if os.name == "nt" else editor
    plugins = []
    descriptor = json.loads(project.read_text(encoding="utf-8-sig"))
    for directory in descriptor.get("AdditionalPluginDirectories", ()):
        root = (project.parent / directory).resolve(strict=True)
        plugins.extend(f"-PLUGIN={file}" for file in sorted(root.glob("*/*.uplugin")))
    command = [str(cli), str(project), "-run=pythonscript", f"-script={importer}", "-nullrhi",
               "-unattended", "-nop4", "-nosplash", "-NoSound", "-NoShaderCompile", "-DDC=NoZen",
               f"-abslog={output / 'unreal.log'}", *plugins]
    with (output / "import.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, env=env, cwd=project.parent, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    report = output / "ue_import_report.json"
    if not report.is_file():
        raise RuntimeError(f"UE animation import failed ({result.returncode}). See {output}")
    return json.loads(report.read_text(encoding="utf-8"))["results"]


def bind_hiphi_replay(replay, simulator, settings, *, base_dir):
    """Run the project's editor importer and validate the assets on this replay clock."""
    replay = Path(replay).resolve()
    manifest_path = replay / "g1_replay.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = replay / "ue_animation_import"
    output.mkdir()
    project = Path(simulator.project).resolve()
    editor = Path(simulator.editor).resolve()

    def resolve(value):
        return (Path(base_dir) / value).resolve(strict=True)
    importer = (project.parent / settings["importer"]).resolve(strict=True)
    source_tracks = output / "source_tracks.json"
    target_tracks = output / "target_tracks.json"
    _source_tracks(replay, source_tracks, resolve(settings["source_template"]))
    write_articulation_tracks(replay / "g1_trajectory.npz", target_tracks,
                              resolve(settings["target_rig"]),
                              resolve(settings["target_local_reference"]))

    prefix = f"{settings['destination']}/{uuid4().hex}"
    jobs, bindings = [], {}
    for role, track in zip(("source", "target"), (source_tracks, target_tracks), strict=True):
        slot = dict(settings[role])
        import_options = slot.pop("import_options")
        dest = f"{prefix}_{role}"
        animation = f"{dest}.{dest.rsplit('/', 1)[-1]}"
        jobs.append(dict(import_options, track_json=str(track), destination=dest,
                         reference_skeletal_mesh=slot["mesh"]))
        bindings[role] = dict(slot, animation=animation)
    PairedSkeletalTracks.from_manifest({**manifest, "skeletal_replay": bindings})
    rows = {row["animation"]: row for row in
            run_editor_import_jobs(project, editor, importer, jobs, output)}
    for role, job in zip(("source", "target"), jobs, strict=True):
        slot = bindings[role]
        row = rows.get(slot["animation"], {})
        if (row.get("reference_mesh") != slot["mesh"] or row.get("track_json") != job["track_json"]
                or row.get("source_frames") != manifest["frames"]
                or not math.isclose(row.get("source_fps", 0.), manifest["fps"])
                or not row.get("skeleton") or row.get("compressed_sampled_keys", 0) < 2):
            raise ValueError(f"Invalid UE animation import for {role}. See {output / 'ue_import_report.json'}")
    manifest.update(replay_representation="skeletal_mesh", skeletal_replay=bindings)
    pending = output / "bound_replay.json"
    pending.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    pending.replace(manifest_path)
    return replay
