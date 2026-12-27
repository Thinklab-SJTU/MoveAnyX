"""Solver-process bridge adding MoveAnyX's native SMPL-X HOI source.

This module intentionally imports the heavy upstream stack.  It is launched by
``HoiRetargetBackend`` in the dedicated solver Python and is never imported by
the MoveAnyX runtime process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


_FORMAT_MARKER = "walkanywhere-smplx-hoi-v1"
_LEFT_ALIASES = {"left_hand", "left_palm", "l_hand", "l_palm"}
_RIGHT_ALIASES = {"right_hand", "right_palm", "r_hand", "r_palm"}


def _array(payload: Any, *names: str, required: bool = True) -> np.ndarray | None:
    for name in names:
        if name in payload:
            return np.asarray(payload[name])
    if required:
        raise ValueError("SMPL-X HOI source is missing " + "/".join(names))
    return None


def _scalar(payload: Any, *names: str, default: Any = None) -> Any:
    value = _array(payload, *names, required=False)
    if value is None:
        return default
    return value.reshape(-1)[0].item()


def _canonical_smplx_data(input_path: str) -> dict[str, Any]:
    payload = np.load(input_path, allow_pickle=True)
    marker = str(_scalar(payload, "format", default=""))
    if marker != _FORMAT_MARKER:
        raise ValueError(
            f"{input_path} is not a MoveAnyX SMPL-X HOI source; expected format={_FORMAT_MARKER!r}"
        )

    poses = _array(payload, "poses", required=False)
    root_orient = _array(payload, "root_orient", "global_orient", required=False)
    pose_body = _array(payload, "pose_body", "body_pose", required=False)
    if poses is not None:
        poses = np.asarray(poses, dtype=np.float32)
        if poses.ndim != 2 or poses.shape[1] < 66:
            raise ValueError(f"poses must have shape (T, >=66), got {poses.shape}")
        if root_orient is None:
            root_orient = poses[:, :3]
        if pose_body is None:
            pose_body = poses[:, 3:66]
    if root_orient is None or pose_body is None:
        raise ValueError("source needs poses or both root_orient and pose_body")

    trans = np.asarray(_array(payload, "trans", "transl"), dtype=np.float32)
    root_orient = np.asarray(root_orient, dtype=np.float32)
    pose_body = np.asarray(pose_body, dtype=np.float32)
    frame_count = trans.shape[0]
    if trans.shape != (frame_count, 3):
        raise ValueError(f"trans must have shape (T, 3), got {trans.shape}")
    if root_orient.shape != (frame_count, 3):
        raise ValueError(f"root_orient must have shape (T, 3), got {root_orient.shape}")
    if pose_body.shape != (frame_count, 63):
        raise ValueError(f"pose_body must have shape (T, 63), got {pose_body.shape}")

    betas = np.asarray(_array(payload, "betas"), dtype=np.float32)
    if betas.ndim == 2:
        betas = betas[0]
    betas = betas.reshape(-1)
    if not betas.size:
        raise ValueError("betas must not be empty")

    obj_pos = np.asarray(_array(payload, "object_pos", "obj_pos"), dtype=np.float32)
    obj_rot = np.asarray(
        _array(payload, "object_rot_wxyz", "object_rotvec", "obj_rot"),
        dtype=np.float32,
    )
    if obj_pos.shape != (frame_count, 3):
        raise ValueError(f"object_pos must have shape (T, 3), got {obj_pos.shape}")
    if obj_rot.shape not in ((frame_count, 3), (frame_count, 4)):
        raise ValueError(f"object rotation must have shape (T, 3|4), got {obj_rot.shape}")

    contact_human, obj_contact = _contacts(frame_count)
    embedded_contact = _array(payload, "contact_human", required=False)
    embedded_object_contact = _array(payload, "obj_contact", "object_contact", required=False)
    if contact_human is None and embedded_contact is not None:
        contact_human = np.asarray(embedded_contact, dtype=np.int32)
    if obj_contact is None and embedded_object_contact is not None:
        obj_contact = np.asarray(embedded_object_contact, dtype=np.int32).reshape(frame_count, 1)
    if contact_human is None:
        contact_human = np.zeros((frame_count, 52), dtype=np.int32)
    if obj_contact is None:
        obj_contact = np.any(contact_human != 0, axis=1).astype(np.int32).reshape(-1, 1)
    if contact_human.shape != (frame_count, 52):
        raise ValueError(f"contact_human must have shape (T, 52), got {contact_human.shape}")

    obj_state = np.concatenate([obj_pos, obj_rot], axis=1)
    result = {
        "gender": np.array(str(_scalar(payload, "gender", default="neutral"))),
        "betas": betas,
        "mocap_frame_rate": np.array(
            float(_scalar(payload, "mocap_frame_rate", "fps", default=30.0)),
            dtype=np.float32,
        ),
        "trans": trans,
        "root_orient": root_orient,
        "pose_body": pose_body,
        "obj_state": obj_state.astype(np.float32),
        "obj_contact": obj_contact,
        "contact_human": contact_human,
    }
    hand_pose = _array(payload, "hand_pose", required=False)
    if hand_pose is None and poses is not None and poses.shape[1] >= 165:
        hand_pose = np.concatenate((poses[:, 75:120], poses[:, 120:165]), axis=1)
    if hand_pose is not None:
        hand_pose = np.asarray(hand_pose, dtype=np.float32)
        if hand_pose.shape != (frame_count, 90):
            raise ValueError(
                f"hand_pose must have shape ({frame_count}, 90), got {hand_pose.shape}"
            )
        result["hand_pose"] = hand_pose
        result["hand_pose_basis"] = np.array(
            str(_scalar(payload, "hand_pose_basis", default="smplx_mean_relative"))
        )
    return result


def _contacts(frame_count: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    sidecar_path = os.environ.get("MOVEANYX_RETARGET_REQUEST")
    if not sidecar_path:
        return None, None
    sidecar = json.loads(Path(sidecar_path).read_text(encoding="utf-8"))
    intervals = sidecar.get("contacts") or []
    if not intervals:
        return None, None

    from hoi_retarget.datasets.intermimic import INTERMIMIC_OMOMO_BODY_NAMES

    contact_human = np.zeros((frame_count, len(INTERMIMIC_OMOMO_BODY_NAMES)), dtype=np.int32)
    object_contact = np.zeros((frame_count, 1), dtype=np.int32)
    for interval in intervals:
        link = str(interval["human_link"]).lower()
        start = max(0, int(interval["start_frame"]))
        end = min(frame_count, int(interval["end_frame"]))
        if end <= start:
            continue
        if link in _LEFT_ALIASES:
            prefix = "L_"
        elif link in _RIGHT_ALIASES:
            prefix = "R_"
        else:
            raise ValueError(
                f"unsupported HoiNav contact human_link {link!r}; use left_hand or right_hand"
            )
        for index, body_name in enumerate(INTERMIMIC_OMOMO_BODY_NAMES):
            if body_name.startswith(prefix) and any(
                finger in body_name for finger in ("Index", "Middle", "Pinky", "Ring", "Thumb")
            ):
                contact_human[start:end, index] = 1
        object_contact[start:end, 0] = 1
    return contact_human, object_contact


def _install_source_reader() -> None:
    from hoi_retarget.gmr.utils.smpl import get_smplx_data_offline_fast, load_smplx_data
    from hoi_retarget.paths import BODY_MODEL_ROOT
    import hoi_retarget.retargeting.source_data as source_data

    original = source_data._extract_source_data
    original_build = source_data.build_projection_motion_data_with_gmr

    def extract_source_data(
        input_path: str,
        gender: str,
        tgt_fps: int,
        min_object_height: float,
        object_model_path: str | None = None,
    ):
        try:
            payload = np.load(input_path, allow_pickle=True)
            marker = str(_scalar(payload, "format", default=""))
            payload.close()
        except Exception:
            marker = ""
        if marker != _FORMAT_MARKER:
            return original(input_path, gender, tgt_fps, min_object_height, object_model_path)

        smplx_data = _canonical_smplx_data(input_path)
        if gender != "auto":
            smplx_data["gender"] = np.array(gender)
        body_model, smplx_output, actual_human_height, obj_data = load_smplx_data(
            smplx_data, BODY_MODEL_ROOT
        )
        smplx_frames, aligned_fps, object_frames = get_smplx_data_offline_fast(
            smplx_data,
            body_model,
            smplx_output,
            tgt_fps=tgt_fps,
            object_data=obj_data,
        )
        if object_frames is None:
            raise ValueError("MoveAnyX SMPL-X HOI source has no object trajectory")
        object_pos = np.asarray([frame[0] for frame in object_frames], dtype=np.float32)
        object_rot = np.asarray([frame[1] for frame in object_frames], dtype=np.float32)
        object_contact = np.asarray([frame[2] for frame in object_frames], dtype=np.float32).reshape(-1, 1)

        contact_human = np.asarray(smplx_data["contact_human"], dtype=np.int32)
        if contact_human.shape[0] != len(smplx_frames):
            indices = np.round(
                np.linspace(0, contact_human.shape[0] - 1, len(smplx_frames))
            ).astype(int)
            contact_human = contact_human[indices]
        return (
            {
                "smplx_frames": smplx_frames,
                "fps": float(aligned_fps),
                "actual_human_height": actual_human_height,
                "object_pos": object_pos,
                "object_rot": object_rot,
                "object_contact": object_contact,
                "object_ground_contact": (
                    object_pos[:, 2:3] <= float(min_object_height)
                ).astype(np.int8),
                "contact_human": contact_human,
            },
            "walkanywhere_smplx_hoi_gmr",
        )

    source_data._extract_source_data = extract_source_data

    def build_projection_motion_data_with_gmr(*args, **kwargs):
        motion_data, source_name = original_build(*args, **kwargs)
        input_path = kwargs.get("input_path")
        if input_path is None and args:
            input_path = args[0]
        if input_path is None:
            return motion_data, source_name
        try:
            with np.load(input_path, allow_pickle=True) as payload:
                marker = str(_scalar(payload, "format", default=""))
                if marker != _FORMAT_MARKER or "contact_points_object" not in payload:
                    return motion_data, source_name
                explicit = np.asarray(payload["contact_points_object"], dtype=np.float32)
                explicit_normals = (
                    np.asarray(payload["contact_normals_object"], dtype=np.float32)
                    if "contact_normals_object" in payload
                    else None
                )
                explicit_links = [str(value) for value in np.asarray(payload["contact_point_links"]).tolist()]
        except Exception:
            return motion_data, source_name

        output_links = list(motion_data.get("contact_link_names", ()))
        flags = np.asarray(motion_data.get("per_link_contact_flags"), dtype=bool)
        frame_count = int(np.asarray(motion_data["object_pos"]).shape[0])
        if explicit.ndim != 3 or explicit.shape[2] != 3 or flags.shape != (
            frame_count, len(output_links)
        ):
            raise ValueError("invalid explicit object-frame contact targets")
        if explicit.shape[0] != frame_count:
            indices = np.round(np.linspace(0, explicit.shape[0] - 1, frame_count)).astype(int)
            explicit = explicit[indices]

        result = np.full((frame_count, len(output_links), 3), np.nan, dtype=np.float32)
        geometry_scale = float(motion_data.get("object_scale", 1.0))
        for source_column, link in enumerate(explicit_links):
            if link not in output_links:
                continue
            target_column = output_links.index(link)
            active = flags[:, target_column]
            result[active, target_column] = explicit[active, source_column] * geometry_scale
        motion_data["fixed_contact_points_per_frame_in_object_frame"] = result
        canonical_columns = []
        for side in ("left", "right"):
            matches = [
                index for index, name in enumerate(explicit_links)
                if side in name.lower()
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"expected one measured {side} contact column, got {matches}"
                )
            canonical_columns.append(matches[0])
        canonical_points = explicit[:, canonical_columns, :] * geometry_scale
        if explicit_normals is None:
            canonical_source = explicit[:, canonical_columns, :]
            medians = np.nanmedian(canonical_source, axis=0)
            span = np.nanmax(canonical_source, axis=(0, 1)) - np.nanmin(
                canonical_source, axis=(0, 1)
            )
            usable = span > max(float(np.nanmax(span)) * 0.05, 1e-6)
            separation = np.abs(medians[0] - medians[1]) / np.maximum(span, 1e-8)
            separation[~usable] = -np.inf
            normal_axis = int(np.argmax(separation))
            center = 0.5 * (
                float(np.nanmax(canonical_source[..., normal_axis]))
                + float(np.nanmin(canonical_source[..., normal_axis]))
            )
            canonical_normals = np.zeros_like(canonical_source, dtype=np.float32)
            for column in range(canonical_normals.shape[1]):
                sign = 1.0 if float(medians[column, normal_axis]) >= center else -1.0
                canonical_normals[:, column, normal_axis] = sign
            print(
                "[INFO] Inferred missing measured contact normals from opposing "
                f"box faces on local axis {normal_axis}."
            )
        else:
            if explicit_normals.shape != explicit.shape:
                raise ValueError("measured contact normals must match contact point shape")
            canonical_normals = explicit_normals[:, canonical_columns, :]
            normal_lengths = np.linalg.norm(canonical_normals, axis=2, keepdims=True)
            canonical_normals = canonical_normals / np.maximum(normal_lengths, 1e-8)
        # These stable names are consumed by MoveAnyX's runtime contact
        # loader. Keep them alongside the upstream optimizer field so the
        # exact measured box-surface anchors survive the full pipeline.
        motion_data["contact_points_object"] = canonical_points.astype(np.float32)
        motion_data["contact_normals_object"] = canonical_normals.astype(np.float32)
        motion_data["contact_target_source"] = "embedded_measured_surface"
        meta = dict(motion_data.get("meta") or {})
        meta["contact_target_source"] = "embedded_measured_surface"
        motion_data["meta"] = meta
        print(
            "[INFO] Replaced fitted-SMPL-X hand contacts with measured object-surface "
            f"targets ({len(explicit_links)} links)."
        )
        return motion_data, source_name

    source_data.build_projection_motion_data_with_gmr = build_projection_motion_data_with_gmr


def main() -> None:
    _install_source_reader()
    from hoi_retarget.cli import main as upstream_main

    upstream_main()


if __name__ == "__main__":
    main()

