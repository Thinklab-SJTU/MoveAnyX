"""Source-clock SMPL-X initialization for robots with a registered URDF."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import floating_model

_registry_lock = Lock()


def _source_frames(params, model):
    import smplx
    import torch
    from smplx.joint_names import JOINT_NAMES

    n = len(params["root_orient"])
    body = smplx.SMPLX(str(model), gender=str(params["gender"]), use_pca=False,
                       flat_hand_mean=True, num_betas=len(params["betas"]), batch_size=n)

    def tensor(name):
        return torch.tensor(params[name], dtype=torch.float32)

    with torch.no_grad():
        result = body(global_orient=tensor("root_orient"), body_pose=tensor("pose_body"),
                      left_hand_pose=tensor("left_hand_pose"), right_hand_pose=tensor("right_hand_pose"),
                      transl=tensor("trans"), betas=tensor("betas").reshape(1, -1).expand(n, -1),
                      return_full_pose=True)
    local = Rotation.from_rotvec(result.full_pose.numpy().reshape(-1, 3)).as_matrix()
    world = local.reshape(n, -1, 3, 3)
    parents = body.parents.numpy()
    for i, parent in enumerate(parents):
        if parent >= 0:
            world[:, i] = world[:, parent] @ world[:, i]
    quat = Rotation.from_matrix(world.reshape(-1, 3, 3)).as_quat().reshape(n, -1, 4)
    joints = result.joints.numpy()
    for points, quaternions in zip(joints, np.roll(quat, 1, axis=-1)):
        row = {name: (points[i].copy(), quaternions[i].copy())
               for i, name in enumerate(JOINT_NAMES[:len(parents)])}
        for side in ("left", "right"):
            wrist, rotation = row[side + "_wrist"]
            row[side + "_palm"] = ((wrist + row[side + "_middle3"][0]) / 2, rotation.copy())
        yield row


def _initializer(identity, xml, ik_config, solver, height):
    from hoi_retarget.gmr.motion_retarget import GeneralMotionRetargeting, IK_CONFIG_DICT, ROBOT_XML_DICT

    # The vendor constructor takes a registered name. Scope the two registry
    # entries to its construction, including when a dependency raises.
    configs = IK_CONFIG_DICT["smplx"]
    previous = ROBOT_XML_DICT.get(identity), configs.get(identity)
    try:
        ROBOT_XML_DICT[identity] = xml
        configs[identity] = Path(ik_config).resolve(strict=True)
        return GeneralMotionRetargeting("smplx", identity, verbose=False, solver=solver,
                                         actual_human_height=height)
    finally:
        for table, old in zip((ROBOT_XML_DICT, configs), previous):
            if old is None:
                table.pop(identity, None)
            else:
                table[identity] = old


def nominal(fitted, *, model, urdf, profile, ik_config, kinematics, calibration=None, solver="daqp"):
    """Initialize one fitted clip. Kinematics accepts a joint list or a joints NPZ."""
    from ..robot.model import RobotModel

    robot = RobotModel(urdf, profile)
    if isinstance(fitted, (str, Path)):
        with np.load(fitted, allow_pickle=False) as archive:
            fitted = dict(archive)
    if isinstance(kinematics, (str, Path)):
        with np.load(kinematics, allow_pickle=False) as archive:
            kinematics = archive["joints"].tolist()
    names = list(kinematics)
    if len(set(names)) != len(names) or set(names) != set(robot.joint_names):
        raise ValueError("Kinematics must declare each physical joint exactly once")
    calibration = calibration or {}
    height = calibration.get("actual_human_height", float(1.66 + .1 * fitted["betas"][0]))
    with TemporaryDirectory() as tmp:
        xml = Path(tmp) / "robot.xml"
        with _registry_lock:
            mj, locked = floating_model(robot, xml, calibration.get("extra_frames", ()))
            engine = _initializer(robot.profile.identity, xml, ik_config, solver, height)
        qpos = np.stack([engine.retarget(frame, offset_to_ground=False)
                         for frame in _source_frames(fitted, model)])
        if qpos.shape != (len(fitted["root_orient"]), mj.nq) or not np.isfinite(qpos).all():
            raise ValueError("GMR returned an invalid trajectory")
        angles = [np.full(len(qpos), locked[name]) if name in locked
                  else qpos[:, mj.joint(name).qposadr[0]] for name in names]
    return dict(dof_names=np.array(names), dof_pos=np.stack(angles, axis=1),
                root_pos=qpos[:, :3], root_rot_xyzw=qpos[:, [4, 5, 6, 3]],
                fps=float(fitted["mocap_frame_rate"]))
