"""Pure NumPy helpers for the official 29-DoF TWIST2 tracker contract."""

from __future__ import annotations

from math import asin, atan2

import numpy as np


TWIST2_DEFAULT_JOINT_POSITION_29 = np.asarray([
    -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
    -0.2, 0.0, 0.0, 0.4, -0.2, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.4, 0.0, 1.2, 0.0, 0.0, 0.0,
    0.0, -0.4, 0.0, 1.2, 0.0, 0.0, 0.0,
], dtype=np.float32)

TWIST2_ANKLE_VELOCITY_INDICES = np.asarray((4, 5, 10, 11), dtype=np.int64)
TWIST2_MIMIC_SIZE = 35
TWIST2_PROPRIO_SIZE = 92
TWIST2_SINGLE_OBSERVATION_SIZE = 127
TWIST2_HISTORY_LENGTH = 10
TWIST2_POLICY_OBSERVATION_SIZE = 1432
TWIST2_LOWER_BODY_JOINT_COUNT = 15


def compose_twist2_policy_lower_hoi_upper(
    policy_targets_29,
    hoi_reference_joints_29,
    upper_body_blend: float = 1.0,
) -> np.ndarray:
    """Keep TWIST2 legs/waist while following the HOI arms and wrists.

    The canonical 29-DoF G1 order stores both legs and the three waist joints
    first (indices 0..14), followed by the fourteen arm/wrist joints.  This
    helper intentionally leaves the lower-body policy output untouched and
    blends only the upper body toward the interaction reference.
    """
    policy = np.asarray(policy_targets_29, dtype=np.float32).reshape(29)
    reference = np.asarray(hoi_reference_joints_29, dtype=np.float32).reshape(29)
    blend = float(upper_body_blend)
    if not np.isfinite(policy).all() or not np.isfinite(reference).all():
        raise ValueError("TWIST2 and HOI joint targets must contain finite values")
    if not np.isfinite(blend) or not 0.0 <= blend <= 1.0:
        raise ValueError("upper_body_blend must be finite and between zero and one")
    result = policy.copy()
    result[TWIST2_LOWER_BODY_JOINT_COUNT:] = (
        (1.0 - blend) * policy[TWIST2_LOWER_BODY_JOINT_COUNT:]
        + blend * reference[TWIST2_LOWER_BODY_JOINT_COUNT:]
    )
    return result


def compose_hoi_locomotion_reference(
    hoi_qpos,
    locomotion_qpos,
    planar_speed_m_s: float,
    *,
    full_blend_speed_m_s: float = 0.30,
    blend_weight: float | None = None,
) -> tuple[np.ndarray, float]:
    """Combine an HOI upper body with a TWIST-stable locomotion lower body.

    HiPHI's retargeted floating-root trajectories are useful interaction
    references, but their floating-base, leg, and waist trajectory is not
    necessarily a stable gait for TWIST2.  During travel, blend those support
    components into a validated locomotion clip while retaining HiPHI's arms
    and wrists.  At zero blend the original crouch/lift/place pose is preserved.
    """
    hoi = np.asarray(hoi_qpos, dtype=np.float64).reshape(36)
    locomotion = np.asarray(locomotion_qpos, dtype=np.float64).reshape(36)
    speed = float(planar_speed_m_s)
    blend_speed = float(full_blend_speed_m_s)
    if not np.isfinite(hoi).all() or not np.isfinite(locomotion).all():
        raise ValueError("HOI and locomotion qpos must contain finite values")
    if not np.isfinite(speed) or speed < 0.0:
        raise ValueError("planar_speed_m_s must be finite and nonnegative")
    if not np.isfinite(blend_speed) or blend_speed <= 0.0:
        raise ValueError("full_blend_speed_m_s must be finite and positive")
    if blend_weight is None:
        linear = float(np.clip(speed / blend_speed, 0.0, 1.0))
        blend = linear * linear * (3.0 - 2.0 * linear)
    else:
        blend = float(blend_weight)
        if not np.isfinite(blend) or not 0.0 <= blend <= 1.0:
            raise ValueError("blend_weight must be finite and between zero and one")
    result = hoi.copy()
    result[2] = (1.0 - blend) * hoi[2] + blend * locomotion[2]
    locomotion_quaternion = locomotion[3:7].copy()
    if float(np.dot(hoi[3:7], locomotion_quaternion)) < 0.0:
        locomotion_quaternion *= -1.0
    blended_quaternion = (
        (1.0 - blend) * hoi[3:7] + blend * locomotion_quaternion
    )
    result[3:7] = blended_quaternion / max(
        float(np.linalg.norm(blended_quaternion)), 1.0e-12,
    )
    result[7:22] = (
        (1.0 - blend) * hoi[7:22]
        + blend * locomotion[7:22]
    )
    return result, blend


def quaternion_roll_pitch_wxyz(quaternion) -> np.ndarray:
    """Return XYZ roll/pitch from a normalized WXYZ quaternion."""
    value = np.asarray(quaternion, dtype=np.float64)
    value = value / max(float(np.linalg.norm(value)), 1e-12)
    w, x, y, z = value
    roll = atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    return np.asarray((roll, pitch), dtype=np.float32)


def build_twist2_mimic_command(
    local_xy_velocity,
    root_height_m: float,
    root_roll_pitch,
    yaw_rate_rad_s: float,
    reference_joints_29,
) -> np.ndarray:
    """Build TWIST2's 35D motion-reference command."""
    command = np.concatenate((
        np.asarray(local_xy_velocity, dtype=np.float32).reshape(2),
        np.asarray((root_height_m,), dtype=np.float32),
        np.asarray(root_roll_pitch, dtype=np.float32).reshape(2),
        np.asarray((yaw_rate_rad_s,), dtype=np.float32),
        np.asarray(reference_joints_29, dtype=np.float32).reshape(29),
    )).astype(np.float32, copy=False)
    if command.shape != (TWIST2_MIMIC_SIZE,) or not np.isfinite(command).all():
        raise ValueError("TWIST2 mimic command must be 35 finite floats")
    return command


def build_twist2_policy_observation(
    mimic_command,
    local_angular_velocity,
    root_quaternion_wxyz,
    joint_positions_29,
    joint_velocities_29,
    last_raw_action_29,
    history,
) -> tuple[np.ndarray, np.ndarray]:
    """Build official 1432D input and return the updated 10x127 history.

    The returned policy input uses history *before* inserting the current
    observation, matching HumanoidArena's TWIST2 provider timing.
    """
    mimic = np.asarray(mimic_command, dtype=np.float32).reshape(35)
    joint_positions = np.asarray(joint_positions_29, dtype=np.float32).reshape(29)
    joint_velocities = np.asarray(joint_velocities_29, dtype=np.float32).reshape(29).copy()
    joint_velocities[TWIST2_ANKLE_VELOCITY_INDICES] = 0.0
    last_action = np.asarray(last_raw_action_29, dtype=np.float32).reshape(29)
    prior_history = np.asarray(history, dtype=np.float32).reshape(10, 127)
    proprio = np.concatenate((
        np.asarray(local_angular_velocity, dtype=np.float32).reshape(3) * 0.25,
        quaternion_roll_pitch_wxyz(root_quaternion_wxyz),
        joint_positions - TWIST2_DEFAULT_JOINT_POSITION_29,
        joint_velocities * 0.05,
        last_action,
    )).astype(np.float32, copy=False)
    current = np.concatenate((mimic, proprio)).astype(np.float32, copy=False)
    observation = np.concatenate((current, prior_history.reshape(-1), mimic)).astype(
        np.float32, copy=False,
    )
    updated_history = np.roll(prior_history, -1, axis=0)
    updated_history[-1] = current
    if proprio.shape != (TWIST2_PROPRIO_SIZE,):
        raise AssertionError(f"TWIST2 proprio shape is {proprio.shape}, expected (92,)")
    if observation.shape != (TWIST2_POLICY_OBSERVATION_SIZE,):
        raise AssertionError(
            f"TWIST2 observation shape is {observation.shape}, expected (1432,)"
        )
    if not np.isfinite(observation).all():
        raise ValueError("TWIST2 policy observation contains non-finite values")
    return observation, updated_history
