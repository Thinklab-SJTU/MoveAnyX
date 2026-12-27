"""Map a named articulation replay to its configured mechanical model."""

import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.motion.profiled_kinematics import ProfiledKinematics


class NamedReplayKinematics:
    def __init__(self, replay, binding):
        self.rig = ProfiledKinematics(replay._package_file(binding["kinematics_file"]))
        self.clip_to_joint = np.asarray([self.rig.joints.index(name) for name in replay.clip.dof_names])
        wrist_links = binding["wrist_links"]
        self.wrists = {side: self.rig.names.index(wrist_links[side]) for side in ("left", "right")}
        drivers = set()
        for link in self.wrists.values():
            while link > 0:
                drivers.update(op[0] for op in self.rig.operations[link])
                link = self.rig.parents[link]
        if not drivers or not drivers.issubset(self.clip_to_joint):
            raise ValueError("Named contact replay must drive every joint on both wrist chains")
        self.active = np.flatnonzero(np.isin(self.clip_to_joint, list(drivers)))
        self.limits = self.rig.limits[self.clip_to_joint]
        if not np.all(self.limits[self.active, 0] < self.limits[self.active, 1]):
            raise ValueError("Active contact joints require a nonempty position range")

    def forward(self, qpos):
        joints = self.rig.reference_angles.copy()
        joints[self.clip_to_joint] = qpos[7:]
        root = np.eye(4)
        root[:3, 3] = qpos[:3]
        root[:3, :3] = Rotation.from_quat(qpos[3:7], scalar_first=True).as_matrix()
        world = self.rig.forward(joints[None], root[None])[0]
        return world[:, :3, 3], world[:, :3, :3], None, None
