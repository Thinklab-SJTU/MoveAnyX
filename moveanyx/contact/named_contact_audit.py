"""Verify object-relative arm readback against the replay's declared articulation."""
import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.replay.kinematics import NamedReplayKinematics
from moveanyx.contact.object_relative_contact import arm_bend


def _array(value, shape):
    value = np.asarray(value, dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite contact readback of shape {shape}")
    return value


def _degrees(actual, reference):
    return float(np.max(np.rad2deg((reference.inv() * actual).magnitude())))


def measure_named_arm_pose(trace, replay):
    manifest = replay.manifest
    binding = manifest["articulation_contact"]
    fk = NamedReplayKinematics(replay, binding)
    joints = list(replay.clip.dof_names)
    count = len(fk.rig.names)
    active = fk.active
    fixed = np.setdiff1d(np.arange(len(joints)), active)
    roles = {"pelvis": 0}
    chains = {}
    for side, wrist in fk.wrists.items():
        landmarks = binding["arm_landmarks"][side]
        chain = [fk.rig.names.index(landmarks[role]) for role in ("shoulder", "elbow")] + [wrist]
        roles.update({f"{side}_{role}": index for role, index in zip(("shoulder", "elbow", "wrist"), chain)})
        chains[side] = chain

    root_error = link_error = link_rotation_error = wrist_error = wrist_rotation_error = 0.
    joint_drift = elbow_change = limit_violation = calibration_error = 0.
    for side, calibration in trace[0]["object_relative_native_contacts"].items():
        frame = manifest["object_relative_contacts"][side]["source_calibration_frame"]
        sample = replay.sample(frame)
        prop = next(item["pose"] for item in sample["object_poses"]
                    if item["role"] == binding.get("object_role", "target_object"))
        obj = Rotation.from_quat(np.asarray(prop[3:]) * [-1, 1, -1, 1])
        _, rotations, _, _ = fk.forward(sample["qpos"])
        expected = obj.inv() * Rotation.from_matrix(rotations[fk.wrists[side]])
        calibration_error = max(calibration_error, _degrees(
            Rotation.from_quat(_array(calibration["expected_rotation_xyzw"], (4,))), expected))

    for row in trace:
        pose = row["ground_contact_pose_audit"]
        if (pose["kind"] != "named_joint_object_relative_contact" or pose["role_indices"] != roles
                or pose["parents"] != fk.rig.parents.tolist() or pose["joint_names"] != joints
                or pose["adjustable_joint_indices"] != active.tolist()):
            raise ValueError("Contact readback does not match the declared articulation")
        sample = replay.sample(row["source_frame"], row["blend_frame"], row["blend_alpha"])
        reference = np.asarray(sample["qpos"], dtype=float)
        recorded = _array(pose["reference_positions"], (len(joints),))
        actual = _array(pose["actual_positions"], (len(joints),))
        if not np.allclose(recorded, reference[7:], atol=1e-7, rtol=0):
            raise ValueError("Reference joint positions differ from the sampled motion")
        joint_drift = max(joint_drift, float(abs(actual[fixed] - reference[7:][fixed]).max(initial=0)))
        lower, upper = fk.limits[active].T
        limit_violation = max(limit_violation, float(max((lower-actual[active]).max(), (actual[active]-upper).max())))
        actor = Rotation.from_euler("z", -float(row["actor_yaw_degrees"]), degrees=True)
        source_root = _array(pose["reference_root_world_m"], (3,))
        live_root = _array(pose["actual_root_world_m"], (3,))
        delta = live_root - source_root
        root_error = max(root_error, float(np.linalg.norm(delta) * 100))
        qpos = reference.copy()
        qpos[:3] += actor.inv().apply(delta)
        qpos[7:] = actual
        p, r, _, _ = fk.forward(reference)
        q, s, _, _ = fk.forward(qpos)
        for prefix, positions, matrices in (("reference", p, r), ("solved", q, s)):
            readback = _array(pose[prefix + "_positions_m"], (count, 3))
            orientation = Rotation.from_quat(_array(pose[prefix + "_rotations_xyzw"], (count, 4)))
            link_error = max(link_error, float(100 * np.linalg.norm(readback - positions, axis=1).max()))
            link_rotation_error = max(link_rotation_error, _degrees(orientation, Rotation.from_matrix(matrices)))
        for side, wrist in fk.wrists.items():
            chain = chains[side]
            elbow_change = max(elbow_change, float(np.rad2deg(abs(arm_bend(*p[chain]) - arm_bend(*q[chain])))))
            hand = row["ground_contact_readback"][side]
            world_position = live_root + actor.apply(q[wrist] - q[0])
            live_position = _array(hand["actual_wrist_world_m"], (3,))
            live_rotation = Rotation.from_quat(_array(hand["actual_wrist_world_wxyz"], (4,))[[1, 2, 3, 0]])
            target_error = float(_array(hand["live_target_error_cm"], ()))
            wrist_error = max(wrist_error, float(np.linalg.norm(world_position-live_position)*100), abs(target_error))
            wrist_rotation_error = max(wrist_rotation_error, _degrees(live_rotation, actor * Rotation.from_matrix(s[wrist])))

    return dict(maximum_source_relative_elbow_change_degrees=elbow_change, maximum_root_position_error_cm=root_error,
                maximum_native_joint_position_error_cm=link_error, maximum_link_rotation_error_degrees=link_rotation_error,
                maximum_rendered_wrist_position_error_cm=wrist_error, maximum_rendered_wrist_rotation_error_degrees=wrist_rotation_error,
                maximum_calibration_rotation_error_degrees=calibration_error, maximum_unadjusted_joint_change=joint_drift,
                maximum_joint_limit_violation=limit_violation,
                passed=bool(elbow_change <= 8.+1e-5 and root_error <= .001 and link_error <= .001 and wrist_error <= .001
                            and max(link_rotation_error, wrist_rotation_error, calibration_error) <= .1
                            and joint_drift <= 1e-5 and limit_violation <= 1e-5))
