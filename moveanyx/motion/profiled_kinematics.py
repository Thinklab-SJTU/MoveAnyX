"""Forward kinematics for the configured mechanical robot bodies."""

import numpy as np
from scipy.spatial.transform import Rotation


class ProfiledKinematics:
    """Load the explicit joint, parent and mimic associations of a robot."""

    def __init__(self, path):
        with np.load(path,allow_pickle=False) as file:
            data = {key: file[key] for key in file.files}
        self.names = tuple(data["names"].tolist())
        self.joints = tuple(data["joints"].tolist())
        self.parents = data["parents"]
        self.rest = data["rest"]
        self.reference_angles = data["reference_angles"]
        self.limits = data["limits"]
        if len(set(self.names))!=len(self.names) or len(set(self.joints))!=len(self.joints):
            raise ValueError("Duplicate bone/joint names")
        if self.parents.shape!=(len(self.names),) or self.parents[0]!=-1 or any(
            parent<0 or parent>=index for index,parent in enumerate(self.parents[1:],start=1)
        ):
            raise ValueError("Invalid mechanical hierarchy")
        if self.rest.shape!=(len(self.names),4,4) or not np.isfinite(self.rest).all():
            raise ValueError("Invalid mechanical rest transforms")
        if self.reference_angles.shape!=(len(self.joints),) or self.limits.shape!=(len(self.joints),2):
            raise ValueError("Invalid joint reference or limits")
        self.rest_local = np.linalg.solve(self.rest[self.parents[1:]],self.rest[1:])
        self.operations = [[] for _ in self.names]
        for index, (body, driver, factor, kind, axis, anchor) in enumerate(zip(
            data["joint_body"],data["joint_driver"],data["joint_scale"],
            data["joint_kind"],data["joint_axis"],data["joint_anchor"],strict=True
        )):
            if body<=0 or body>=len(self.names) or driver<0 or driver>=len(self.joints):
                raise ValueError(f"Invalid articulated link or driver at joint {index}")
            if kind not in ("hinge","slide") or not np.isclose(np.linalg.norm(axis),1):
                raise ValueError(f"Invalid mechanical axis at joint {index}")
            self.operations[body].append((driver,factor,kind,axis,anchor))

    def forward(self, angles, root):
        """Return global, right-handed poses in metres for the requested joint angles."""
        angles, root = np.asarray(angles,dtype=float),np.asarray(root,dtype=float)
        if (angles.ndim!=2 or angles.shape[1]!=len(self.joints)
                or root.shape!=(len(angles),4,4) or not np.isfinite(angles).all() or not np.isfinite(root).all()):
            raise ValueError("Expected finite aligned joint and floating-root trajectories")
        delta = angles-self.reference_angles
        pose = np.empty((len(angles),len(self.names),4,4))
        pose[:,0] = root
        for body,parent in enumerate(self.parents[1:],start=1):
            pose[:,body] = pose[:,parent] @ self.rest_local[body-1]
            for driver,factor,kind,axis,anchor in self.operations[body]:
                amount = delta[:,driver,None]*factor*axis
                operation = np.repeat(np.eye(4)[None],len(angles),axis=0)
                if kind=="hinge":
                    rotation = Rotation.from_rotvec(amount).as_matrix()
                    operation[:,:3,:3] = rotation
                    operation[:,:3,3] = anchor-rotation@anchor
                else:
                    operation[:,:3,3] = amount
                pose[:,body] = pose[:,body] @ operation
        return pose

    def flexion_bound(self, chain, link, operation, bend_direction):
        """Intersect a mechanical hinge range with its geometric straight position."""
        driver, factor, _, local_axis, anchor = operation
        transform = self.rest[link]
        origin = transform[:3, :3] @ anchor + transform[:3, 3]
        axis = (transform[:3, :3] @ local_axis) * np.sign(factor)
        position = chain.index(link)

        def segment(nodes, inward):
            for node in nodes:
                vector = inward * (self.rest[node, :3, 3] - origin)
                projected = vector - (vector @ axis) * axis
                if np.linalg.norm(projected) > .01:
                    return projected
            return None

        proximal = segment(chain[position + 1:], -1.)
        distal = segment(reversed(chain[:position]), 1.)
        if proximal is None or distal is None:
            return None
        rest_flexion = np.arctan2(axis @ np.cross(proximal, distal), proximal @ distal)
        straight = self.reference_angles[driver] - rest_flexion / abs(factor)
        if abs(rest_flexion) >= np.deg2rad(20.):
            direction = np.sign(rest_flexion)
        else:
            direction = np.sign(np.cross(axis, proximal) @ bend_direction)
        if direction == 0.:
            return None
        lower, upper = self.limits[driver]
        if direction > 0.:
            lower = max(lower, straight)
        else:
            upper = min(upper, straight)
        if lower > upper:
            raise ValueError(f"Mechanical limits exclude the anatomical flexion range of {self.joints[driver]}")
        return (lower, upper), straight, direction * abs(factor)
