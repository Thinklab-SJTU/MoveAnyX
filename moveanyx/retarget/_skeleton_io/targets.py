"""Bind canonical SMPL-X motion to the template used for UE playback."""
import numpy as np

from .contract import SMPLX_JOINTS, SMPLXMotion
from .math3d import forward_kinematics, qinv, qmul
from .model import Motion


def _as_internal(motion: SMPLXMotion, template: Motion) -> Motion:
    index = template.skeleton.index
    missing = [name for name in SMPLX_JOINTS if name not in index]
    if missing:
        raise ValueError("SMPL-X template is missing: " + ", ".join(missing))
    pelvis = index["pelvis"]
    rotations = np.broadcast_to(
        np.array([1.0, 0.0, 0.0, 0.0]),
        (motion.frames, len(template.skeleton.names), 4),
    ).copy()
    rotations[:, [index[name] for name in SMPLX_JOINTS]] = motion.rotations
    identity = np.broadcast_to(
        np.array([1.0, 0.0, 0.0, 0.0]),
        (1, len(template.skeleton.names), 4),
    ).copy()
    rest_positions, rest_globals = forward_kinematics(
        template.skeleton, identity, np.zeros((1, 3)))
    parent = int(template.skeleton.parents[pelvis])
    parent_global = (np.array([1.0, 0.0, 0.0, 0.0]) if parent < 0
                     else rest_globals[0, parent])
    local = qmul(qinv(np.broadcast_to(parent_global, (motion.frames, 4))),
                 motion.rotations[:, 0])
    rotations[:, pelvis] = qmul(
        qinv(np.broadcast_to(template.skeleton.rest_rotations[pelvis],
                             (motion.frames, 4))), local)
    # The internal root translation is the offset needed to place the pelvis
    # at the canonical trajectory, independent of synthetic root height.
    root_translation = motion.translation - rest_positions[0, pelvis]
    return Motion(template.skeleton, rotations, root_translation, motion.fps)
