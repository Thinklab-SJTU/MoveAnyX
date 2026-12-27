"""Play an exported articulated pose track and its rigid prop in Isaac Sim."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from moveanyx._cleanup import cleanup_all


def _write_pose_replay(folder, poses, rig, surface, embodiment):
    """Adapt the shared final pose packet to the existing named replay reader."""
    with np.load(poses, allow_pickle=False) as track:
        required = {"qpos", "finger_angles", "finger_joint_names"}
        if not required.issubset(track.files):
            raise ValueError("Isaac pose replay requires exported body and finger joint tracks")
        if tuple(track["names"].tolist()) != tuple(rig.names):
            raise ValueError("Pose replay needs the calibrated rig used for this export")
        qpos, fingers = track["qpos"], track["finger_angles"]
        finger_names = tuple(track["finger_joint_names"].tolist())
        objects, fps = track["objects"], float(track["fps"])

    body_names = tuple(rig.joint_names[index] for index in rig.body_ids)
    expected_fingers = tuple(rig.joint_names[index] for index in rig.finger_ids)
    if not finger_names or finger_names != expected_fingers:
        raise ValueError("Exported finger names differ from the calibrated rig")
    frames = len(objects)
    if qpos.shape != (frames, 7 + len(body_names)) or fingers.shape != (frames, len(finger_names)):
        raise ValueError("Body, finger and object tracks must share one frame clock")
    if frames < 2 or objects.shape not in ((frames, 7), (frames, 10)):
        raise ValueError("Isaac pose replay requires one prop track with at least two frames")
    if objects.shape[1] == 10 and not np.allclose(objects[:, 7:], objects[0, 7:]):
        raise ValueError("Isaac rigid prop replay requires a constant scale")

    # The common surface already includes the prop scale. Encode the package's
    # centimetre convention and reverse the winding when reflecting its Y axis.
    vertices = np.asarray(surface.vertices) * (100., -100., 100.)
    triangles = np.asarray(surface.faces)[:, [0, 2, 1]]
    np.savez(folder / "joints.npz", qpos=np.column_stack((qpos, fingers)),
             dof_names=np.asarray(body_names + finger_names, dtype=str), fps=fps)
    objects[:, :7].astype("<f4").tofile(folder / "prop.bin")
    manifest = folder / "articulated_replay.json"
    manifest.write_text(json.dumps({
        "embodiment": embodiment,
        "frames": frames,
        "fps": fps,
        "joint_trajectory_file": "joints.npz",
        "object_transforms_file": "prop.bin",
        "object_part_indices": [0],
        "target_meshes": [{"role": "target_object", "vertices": vertices.tolist(),
                           "triangles": triangles.ravel().tolist()}],
        "task_hand_pose_policy": "authored_animation_v1",
    }), encoding="utf-8")
    return manifest, frames


@contextmanager
def replay_articulated_poses(backend, poses, humanoid, *, rig, surface):
    """Yield an iterator that applies each exported robot and prop frame.

    Use the same calibrated rig and scaled local prop surface used during
    export. The Isaac humanoid must reference a USD articulation with every
    recorded body and finger DoF. Use joint_aliases for name differences.
    Step the running world after each iteration to capture the applied frame.
    """
    if humanoid.execution_mode != "kinematic_replay":
        raise ValueError("Exact pose replay requires kinematic_replay")
    with TemporaryDirectory(prefix="moveanyx-pose-replay-") as directory:
        manifest, frame_count = _write_pose_replay(Path(directory), poses, rig, surface,
                                                   humanoid.robot)
        actor = backend.spawn_hoi_nav_replay(
            manifest, humanoid.robot, humanoid_config=humanoid, foot_grounding_enabled=False,
        )

        def apply_frames():
            for frame in range(frame_count):
                yield backend.set_hoi_nav_replay_frame(
                    actor, frame, location_cm=(0., 0., 0.), yaw_degrees=0.,
                )

        frames = apply_frames()
        try:
            yield frames
        except BaseException as exc:
            cleanup_all(frames.close, lambda: backend.destroy_hoi_nav_replay(actor), primary=exc)
            raise
        else:
            cleanup_all(frames.close, lambda: backend.destroy_hoi_nav_replay(actor))
