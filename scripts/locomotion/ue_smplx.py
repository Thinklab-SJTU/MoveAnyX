"""Adapt a sampled neutral SMPL-X AnimSequence to the public parameter contract.

The input is a single clip from export_locomotion_turn_sources.sample. Supply
the neutral SMPL-X NPZ as metadata["model"]. Register per call via adapters=.
No UE installation or robot package is needed to read a sample.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.retarget.adapters import AdaptedMotion, MotionSourceAdapter
from moveanyx.retarget import MotionSource
from moveanyx.retarget.smplx_parameters import FLAT_MEAN_HANDS

BODY = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
        "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
        "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist")
FINGERS = tuple(f"{side}_{finger}{joint}" for side in ("left", "right")
                for finger in ("index", "middle", "pinky", "ring", "thumb")
                for joint in range(1, 4))


class UESMPLXAdapter(MotionSourceAdapter):
    format = "ue-smplx-sample"
    required_options = ("model",)

    def adapt(self, source: MotionSource, work_dir: Path) -> AdaptedMotion:
        clip = json.loads(Path(source.path).read_bytes())
        ref, tracks = clip["reference"], clip["component"]
        n, duration = len(tracks["pelvis"]), float(clip["duration_seconds"])
        if n < 2 or not np.isfinite(duration) or duration <= 0:
            raise ValueError("Expected a sampled sequence with positive duration")
        with np.load(source.metadata["model"], allow_pickle=False) as model:
            pelvis = model["J_regressor"][0] @ model["v_template"]
            parents = model["kintree_table"][0].astype(int)
        right = np.subtract(ref["right_shoulder"][:3], ref["left_shoulder"][:3])
        right[2] = 0
        if np.linalg.norm(right) < 1e-6:
            raise ValueError("Cannot determine the reference forward direction")
        right = right / np.linalg.norm(right)
        up = np.array([0., 0., 1.])
        # UE +Y right -> +Y left. Neutral SMPL-X is Y-up and faces +Z.
        basis = np.stack([np.cross(right, up), -right, up])
        neutral = Rotation.from_quat([.5, .5, .5, .5]).as_matrix()
        world = {}
        local = []
        for j, name in enumerate(BODY + FINGERS):
            idx = j if j < len(BODY) else j + 3  # jaw and eyes
            t = np.asarray(tracks[name], dtype=float)
            if t.shape != (n, 7) or not np.isfinite(t).all():
                raise ValueError(f"Invalid sampled transform for {name}")
            delta = Rotation.from_quat(t[:, 3:]) * Rotation.from_quat(ref[name][3:]).inv()
            world[idx] = Rotation.from_matrix(basis @ delta.as_matrix() @ basis.T @ neutral)
            relative = world[parents[idx]].inv() * world[idx] if idx else world[idx]
            local.append(relative.as_rotvec())
        xyz = np.asarray(tracks["pelvis"])[:, :3] @ basis.T / 100.
        pose = np.stack(local, axis=1)
        path = work_dir / "pose.npz"
        np.savez(path, trans=xyz - pelvis, root_orient=pose[:, 0],
                 pose_body=pose[:, 1:22].reshape(n, 63),
                 left_hand_pose=pose[:, 22:37].reshape(n, 45),
                 right_hand_pose=pose[:, 37:].reshape(n, 45),
                 mocap_frame_rate=(n - 1) / duration, gender="neutral", betas=np.zeros(10))
        return AdaptedMotion(path, FLAT_MEAN_HANDS)
