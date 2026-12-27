"""Canonical source writers shared by MoveAnyX retarget backends."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np


SMPLX_HOI_FORMAT = "walkanywhere-smplx-hoi-v1"


def _frames(name: str, value: Any, frame_count: int, width: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (frame_count, width):
        raise ValueError(f"{name} must have shape ({frame_count}, {width}), got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite values")
    return result


def write_smplx_hoi_source(
    path: Path,
    *,
    trans: Any,
    betas: Any,
    object_pos: Any,
    object_rot_wxyz: Any | None = None,
    object_rotvec: Any | None = None,
    poses: Any | None = None,
    root_orient: Any | None = None,
    pose_body: Any | None = None,
    fps: float = 30.0,
    gender: str = "neutral",
    contact_human: Any | None = None,
    object_contact: Any | None = None,
    contact_points_object: Any | None = None,
    contact_normals_object: Any | None = None,
    contact_point_links: tuple[str, ...] | list[str] | None = None,
    reference_pelvis_world: Any | None = None,
) -> Path:
    """Write the native source consumed by :class:`HoiRetargetBackend`.

    Coordinates are the standard SMPL-X z-up frame in metres. Rotations are
    axis-angle except ``object_rot_wxyz``. Exactly one object-rotation form must
    be supplied. Contact arrays are optional because a HoiNav job can inject
    its contact intervals in the solver process.
    """

    if fps <= 0:
        raise ValueError("fps must be positive")
    if not str(gender).strip():
        raise ValueError("gender must not be empty")
    trans_array = np.asarray(trans, dtype=np.float32)
    if trans_array.ndim != 2 or trans_array.shape[1] != 3 or trans_array.shape[0] < 1:
        raise ValueError(f"trans must have shape (T, 3), got {trans_array.shape}")
    frame_count = trans_array.shape[0]
    trans_array = _frames("trans", trans_array, frame_count, 3)

    if poses is not None:
        poses_array = np.asarray(poses, dtype=np.float32)
        if poses_array.ndim != 2 or poses_array.shape[0] != frame_count or poses_array.shape[1] < 66:
            raise ValueError(f"poses must have shape ({frame_count}, >=66), got {poses_array.shape}")
        if root_orient is None:
            root_orient = poses_array[:, :3]
        if pose_body is None:
            pose_body = poses_array[:, 3:66]
    else:
        poses_array = None
    if root_orient is None or pose_body is None:
        raise ValueError("provide poses or both root_orient and pose_body")
    root_array = _frames("root_orient", root_orient, frame_count, 3)
    body_array = _frames("pose_body", pose_body, frame_count, 63)

    beta_array = np.asarray(betas, dtype=np.float32)
    if beta_array.ndim == 2:
        beta_array = beta_array[0]
    beta_array = beta_array.reshape(-1)
    if beta_array.size < 1 or not np.all(np.isfinite(beta_array)):
        raise ValueError("betas must contain finite shape coefficients")
    object_pos_array = _frames("object_pos", object_pos, frame_count, 3)
    if (object_rot_wxyz is None) == (object_rotvec is None):
        raise ValueError("provide exactly one of object_rot_wxyz or object_rotvec")
    if object_rot_wxyz is not None:
        object_rotation_key = "object_rot_wxyz"
        object_rotation = _frames("object_rot_wxyz", object_rot_wxyz, frame_count, 4)
        norm = np.linalg.norm(object_rotation, axis=1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("object_rot_wxyz contains a zero quaternion")
        object_rotation = object_rotation / norm
    else:
        object_rotation_key = "object_rotvec"
        object_rotation = _frames("object_rotvec", object_rotvec, frame_count, 3)

    payload: dict[str, Any] = {
        "format": np.array(SMPLX_HOI_FORMAT),
        "gender": np.array(str(gender)),
        "mocap_frame_rate": np.array(float(fps), dtype=np.float32),
        "trans": trans_array,
        "root_orient": root_array,
        "pose_body": body_array,
        "betas": beta_array,
        "object_pos": object_pos_array,
        object_rotation_key: object_rotation,
    }
    if poses_array is not None:
        payload["poses"] = poses_array
        if poses_array.shape[1] >= 165:
            payload["hand_pose"] = np.concatenate(
                (poses_array[:, 75:120], poses_array[:, 120:165]), axis=1,
            )
            # Project AMASS files are evaluated with SMPL-X's default
            # non-flat hand mean; the stored axis angles are offsets from it.
            payload["hand_pose_basis"] = np.array("smplx_mean_relative")
    if reference_pelvis_world is not None:
        payload["reference_pelvis_world"] = _frames(
            "reference_pelvis_world", reference_pelvis_world, frame_count, 3
        )
    if contact_human is not None:
        contacts = np.asarray(contact_human, dtype=np.int32)
        if contacts.shape != (frame_count, 52):
            raise ValueError(
                f"contact_human must have shape ({frame_count}, 52), got {contacts.shape}"
            )
        payload["contact_human"] = contacts
    if object_contact is not None:
        contacts = np.asarray(object_contact, dtype=np.int32).reshape(-1, 1)
        if contacts.shape != (frame_count, 1):
            raise ValueError(
                f"object_contact must have shape ({frame_count}, 1), got {contacts.shape}"
            )
        payload["obj_contact"] = contacts
    if contact_points_object is not None:
        points = np.asarray(contact_points_object, dtype=np.float32)
        if points.ndim != 3 or points.shape[0] != frame_count or points.shape[2] != 3:
            raise ValueError(
                "contact_points_object must have shape "
                f"({frame_count}, C, 3), got {points.shape}"
            )
        if not np.all(np.isfinite(points)):
            raise ValueError("contact_points_object contains non-finite values")
        links = tuple(str(value) for value in (contact_point_links or ()))
        if len(links) != points.shape[1] or any(not value for value in links):
            raise ValueError(
                "contact_point_links must contain one non-empty name per contact point column"
            )
        payload["contact_points_object"] = points
        payload["contact_point_links"] = np.asarray(links)
        if contact_normals_object is not None:
            normals = np.asarray(contact_normals_object, dtype=np.float32)
            if normals.shape != points.shape or not np.all(np.isfinite(normals)):
                raise ValueError(
                    "contact_normals_object must be finite and match "
                    f"contact_points_object, got {normals.shape} versus {points.shape}"
                )
            lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
            if np.any(lengths < 1e-8):
                raise ValueError("contact_normals_object contains a zero vector")
            payload["contact_normals_object"] = normals / lengths
    elif contact_point_links:
        raise ValueError("contact_point_links requires contact_points_object")
    elif contact_normals_object is not None:
        raise ValueError("contact_normals_object requires contact_points_object")

    destination = path.expanduser().resolve()
    if destination.suffix.lower() != ".npz":
        raise ValueError("MoveAnyX SMPL-X HOI source path must end in .npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.stem + ".", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **payload)
        Path(temporary_name).replace(destination)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return destination


def convert_smplx_npz_to_hoi_source(
    source_path: Path,
    destination: Path,
    *,
    object_pos: Any,
    object_rot_wxyz: Any | None = None,
    object_rotvec: Any | None = None,
    fps: float | None = None,
    gender: str | None = None,
    contact_points_object: Any | None = None,
    contact_normals_object: Any | None = None,
    contact_point_links: tuple[str, ...] | list[str] | None = None,
    reference_pelvis_world: Any | None = None,
) -> Path:
    """Combine an existing SMPL-X parameter NPZ with a HoiNav object track."""

    with np.load(source_path.expanduser().resolve(), allow_pickle=True) as source:
        keys = set(source.files)
        trans_key = "trans" if "trans" in keys else "transl"
        kwargs: dict[str, Any] = {
            "trans": np.asarray(source[trans_key]),
            "betas": np.asarray(source["betas"]),
            "object_pos": object_pos,
            "object_rot_wxyz": object_rot_wxyz,
            "object_rotvec": object_rotvec,
            "fps": float(
                fps
                if fps is not None
                else np.asarray(
                    source["mocap_frame_rate"]
                    if "mocap_frame_rate" in keys
                    else (source["fps"] if "fps" in keys else 30.0)
                ).reshape(-1)[0]
            ),
            "gender": str(
                gender
                if gender is not None
                else np.asarray(source["gender"] if "gender" in keys else "neutral").reshape(-1)[0]
            ),
            "contact_points_object": contact_points_object,
            "contact_normals_object": contact_normals_object,
            "contact_point_links": contact_point_links,
            "reference_pelvis_world": reference_pelvis_world,
        }
        if "poses" in keys:
            kwargs["poses"] = np.asarray(source["poses"])
        else:
            root_key = "root_orient" if "root_orient" in keys else "global_orient"
            body_key = "pose_body" if "pose_body" in keys else "body_pose"
            kwargs["root_orient"] = np.asarray(source[root_key])
            kwargs["pose_body"] = np.asarray(source[body_key])
        return write_smplx_hoi_source(destination, **kwargs)
