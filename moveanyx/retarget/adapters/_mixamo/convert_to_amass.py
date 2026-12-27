"""Step 3: Convert fitted SMPL params to AMASS npz for Blender addon.

Input:  smpl_fitted_params.npz  (global_orient, body_pose, transl)
Output: mixamo_fitted_amass.npz (poses, trans, gender, mocap_frame_rate, betas)

AMASS format (SMPL-X, 55 joints × 3 = 165 dims):
  poses = [global_orient(3), body_pose(63), jaw(3), leye(3), reye(3),
           left_hand(45), right_hand(45)]  all axis-angle
  trans = transl

Usage:
  python convert_to_amass.py <fitted_params.npz> <out_amass.npz>
"""
import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Convert fitted SMPL params to AMASS npz")
    parser.add_argument("fitted_npz", help="smpl_fitted_params.npz from Step 2")
    parser.add_argument("out_amass", help="Output AMASS npz path")
    args = parser.parse_args()

    d = np.load(args.fitted_npz)
    global_orient = d["global_orient"]  # (N, 3)
    body_pose = d["body_pose"]  # (N, 21, 3)
    transl = d["transl"]  # (N, 3)
    n_frames = global_orient.shape[0]

    left_hand = (d["left_hand_pose"] if "left_hand_pose" in d
                 else np.zeros((n_frames, 15, 3), dtype=np.float64))
    right_hand = (d["right_hand_pose"] if "right_hand_pose" in d
                  else np.zeros((n_frames, 15, 3), dtype=np.float64))
    if left_hand.shape != (n_frames, 15, 3) or right_hand.shape != (n_frames, 15, 3):
        raise ValueError(
            f"invalid hand poses: left={left_hand.shape}, right={right_hand.shape}"
        )

    # Build full poses array (SMPL-X: 55 joints × 3 = 165)
    # Order: global_orient, body_pose, jaw, leye, reye, left_hand, right_hand
    zero3 = np.zeros((n_frames, 3), dtype=np.float64)

    poses = np.concatenate([
        global_orient.astype(np.float64),                  # (N, 3)
        body_pose.reshape(n_frames, -1).astype(np.float64),  # (N, 63)
        zero3,  # jaw
        zero3,  # leye
        zero3,  # reye
        left_hand.reshape(n_frames, 45).astype(np.float64),
        right_hand.reshape(n_frames, 45).astype(np.float64),
    ], axis=1)  # (N, 165)

    assert poses.shape == (n_frames, 165), \
        f"expected ({n_frames}, 165), got {poses.shape}"

    trans = transl.astype(np.float64)
    betas = np.zeros(10, dtype=np.float32)

    np.savez(
        args.out_amass,
        poses=poses,
        trans=trans,
        gender="neutral",
        mocap_frame_rate=np.float64(d["fps"] if "fps" in d else 30),
        betas=betas,
        hand_pose_source=np.asarray(
            "fitted_input" if "left_hand_pose" in d and "right_hand_pose" in d
            else "neutral_fallback"
        ),
    )

    print(f"[convert] wrote {n_frames} frames -> {args.out_amass}")
    print(f"  poses.shape={poses.shape}, trans.shape={trans.shape}")


if __name__ == "__main__":
    main()
