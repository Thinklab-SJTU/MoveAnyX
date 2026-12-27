"""Read the canonical SMPL-X input fields for robot motion preparation."""

import math
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

MEAN_RELATIVE_HANDS = "smplx_mean_relative"
FLAT_MEAN_HANDS = "smplx_flat_mean"


def load_smplx_parameters(
    path: Path, *, fps: float | None = None, start: int | None = None,
    end: int | None = None, hand_pose_basis: str | None = None,
) -> dict[str, np.ndarray]:
    """Read SMPL-X parameters in metres and z-up axes with named pose fields."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        def field(*keys):
            for key in keys:
                if key in archive.files:
                    return archive[key]
            raise ValueError(f"{path}: missing SMPL-X field {keys[0]!r}")

        trans = np.asarray(field("trans", "transl"), dtype=np.float32)
        if trans.ndim != 2 or trans.shape[1] != 3 or not len(trans):
            raise ValueError(f"{path}: trans must have shape (T, 3) with T > 0")
        count = len(trans)
        lo, hi = (0 if start is None else start), (count if end is None else end)
        if not isinstance(lo, Integral) or not isinstance(hi, Integral) or not 0 <= lo < hi <= count:
            raise ValueError(f"{path}: invalid frame interval [{lo}, {hi}) for {count} frames")

        poses = np.asarray(archive["poses"]) if "poses" in archive.files else None
        if poses is not None and (poses.ndim != 2 or poses.shape[0] != count or poses.shape[1] < 66):
            raise ValueError(f"{path}: poses must have shape (T, >=66)")

        if poses is None:
            root, body = field("root_orient", "global_orient"), field("pose_body", "body_pose")
        else:
            root, body = poses[:, :3], poses[:, 3:66]
        zeros = np.zeros((count, 45), dtype=np.float32)
        left = archive["left_hand_pose"] if "left_hand_pose" in archive.files else zeros
        right = archive["right_hand_pose"] if "right_hand_pose" in archive.files else zeros
        if poses is not None:
            if poses.shape[1] >= 120:
                left = poses[:, 75:120]
            if poses.shape[1] >= 165:
                right = poses[:, 120:165]

        values = {}
        for key, value, width in (
            ("trans", trans, 3), ("root_orient", root, 3), ("pose_body", body, 63),
            ("left_hand_pose", left, 45), ("right_hand_pose", right, 45),
        ):
            value = np.asarray(value, dtype=np.float32)
            if value.shape != (count, width) or not np.isfinite(value).all():
                raise ValueError(f"{path}: {key} must have shape ({count}, {width}) with finite values")
            values[key] = value[lo:hi].copy()

        betas = np.asarray(field("betas"), dtype=np.float32).reshape(-1)
        if not betas.size or not np.isfinite(betas).all():
            raise ValueError(f"{path}: betas must contain finite SMPL-X shape coefficients")
        rate = float(field("mocap_frame_rate", "mocap_framerate", "fps").item() if fps is None else fps)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{path}: fps must be finite and positive")

        def text_scalar(key, default):
            value = archive[key].item() if key in archive.files else default
            return value.decode("utf-8") if isinstance(value, bytes) else str(value)

        gender = text_scalar("gender", "neutral").strip().lower()
        if gender not in {"neutral", "male", "female"}:
            raise ValueError(f"{path}: unsupported SMPL-X gender {gender!r}")
        basis = hand_pose_basis or text_scalar("hand_pose_basis", MEAN_RELATIVE_HANDS)
        if basis not in {MEAN_RELATIVE_HANDS, FLAT_MEAN_HANDS}:
            raise ValueError(f"{path}: unsupported hand pose basis {basis!r}")
        return dict(values, betas=betas, gender=np.array(gender),
                    mocap_frame_rate=np.array(rate), hand_pose_basis=np.array(basis))


def smplx_forward_kinematics(model, parameters):
    """Exact 55-joint SMPL-X FK for the flat-hand-mean, zero-expression fit profile.

    This computes model joints before skinning; regressing deformed vertices is
    not an equivalent operation. Outputs retain the fitted native coordinate frame.
    """
    rest = np.asarray(model['v_template'], float) + np.einsum(
        'vci,i->vc', model['shapedirs'][:, :, :10], parameters['betas'])
    joints = np.asarray(model['J_regressor']) @ rest
    parents = np.asarray(model['kintree_table'][0], dtype=np.int64).copy()
    parents[0] = -1
    n = len(parameters['trans'])
    pose = np.concatenate((parameters['root_orient'].reshape(n, 1, 3),
        parameters['pose_body'].reshape(n, 21, 3), np.zeros((n, 3, 3)),
        parameters['left_hand_pose'].reshape(n, 15, 3),
        parameters['right_hand_pose'].reshape(n, 15, 3)), axis=1)
    local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(n, 55, 3, 3)
    global_rotation = local.copy()
    positions = np.empty((n, 55, 3)); positions[:, 0] = joints[0]
    for k in range(1, 55):
        parent = int(parents[k])
        if not 0 <= parent < k:
            raise ValueError('SMPL-X joints are not in parent-first order')
        positions[:, k] = positions[:, parent] + np.einsum(
            'nij,j->ni', global_rotation[:, parent], joints[k] - joints[parent])
        global_rotation[:, k] = global_rotation[:, parent] @ local[:, k]
    positions += np.asarray(parameters['trans'])[:, None, :]
    return positions, global_rotation, parents
