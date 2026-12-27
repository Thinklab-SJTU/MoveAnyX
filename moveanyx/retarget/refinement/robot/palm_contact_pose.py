"""Native axes and constraints for the upper-body and hand contact pass."""

import numpy as np
import torch

from .native import NativeRobotRig


def arm_vectors(rig, position, rotation, object_rotation, side):
    points = []
    for item in rig.profile.data["arm_landmarks"][side]:
        name = item["link"]
        index = rig.names.index(name)
        offset = np.asarray(item.get("xyz", [0.0, 0.0, 0.0]), float)
        if item.get("axis_point_joint"):
            joint = rig.robot.joints[item["axis_point_joint"]]
            offset = joint.axis * float(joint.axis @ (-joint.rotation.T @ joint.xyz))
        offset = rig.bind[name].T @ offset
        offset = torch.as_tensor(offset, device=position.device, dtype=position.dtype)
        points.append(position[:, index] + (rotation[:, index] @ offset[:, None]).squeeze(-1))
    points = torch.stack(points, dim=1)
    directions = (points[:, 1:] - points[:, :-1]) @ object_rotation
    return directions / torch.linalg.vector_norm(directions, dim=-1, keepdim=True).clamp_min(1e-12)


def descendants(parents, joints):
    changed = set(joints)
    for index, parent in enumerate(parents):
        if parent in changed:
            changed.add(index)
    return changed


def torso_chain(parents, palms, names):
    """Find the shared upper chain structurally, while keeping the locomotion tree off limits."""

    def ancestors(index):
        chain = set()
        while index >= 0:
            chain.add(index)
            index = parents[index]
        return chain

    common = ancestors(palms[0]) & ancestors(palms[1])
    protected = {
        index
        for index, name in enumerate(names)
        if parents[index] < 0
        or any(word in name.lower() for word in ("pelvis", "hip", "knee", "ankle", "foot"))
    }
    return sorted(joint for joint in common if not descendants(parents, [joint]) & protected)


class MechanicalArms:
    """Use the native joint axes, constraints and mimic joints from the model."""

    def __init__(self, baseline, resources, profile, device):
        groups = ("arm_constant_bias", "wrists", "fingers")
        self.rig = NativeRobotRig(baseline, resources, profile, refinement_groups=groups)
        self.data, self.world = self.rig.data, self.rig.seed_world
        self.names, self.parents = self.rig.names, self.rig.parents
        self.palms = [
            self.names.index(self.rig.profile.data["contacts"][side]["link"])
            for side in ("left", "right")
        ]
        torso_bones = torso_chain(self.parents, self.palms, self.names)
        torso = np.flatnonzero(np.isin(self.rig.bone_ids, torso_bones))
        if len(torso):
            active = np.union1d(self.rig.refinement_joints, torso)
            if self.rig.seed_residual_degrees[:, active].max(initial=0) > 0.02:
                raise ValueError("Upper-chain calibration differs from the authored joint pose")
            self.rig.refinement_joints = active
        self.t = lambda value: torch.as_tensor(value, device=device, dtype=torch.float32)
        self.context = self.rig.tensors(device, torch.float32)
        self.positions, self.rotations = self.context["p"], self.context["r"]
        self.active = self.rig.refinement_joints
        self.seed = self.context["seed"][:, self.active]
        self.min = (self.context["lower"][self.active] - self.seed).clamp_max(0.0)
        self.max = (self.context["upper"][self.active] - self.seed).clamp_min(0.0)
        fingers = np.isin(self.active, self.rig.finger_ids)
        wrists = np.isin(self.active, self.rig.robot.groups["wrists"])
        torso_mask = np.isin(self.active, torso)
        self.limit = self.t(
            np.deg2rad(np.select((fingers, wrists, torso_mask), (48.0, 36.0, 9.0), default=34.0))
        )
        mimic = [
            bone
            for bone, (driver, _, _) in zip(self.rig.mimic_bones, self.rig.mimic_expressions)
            if driver in self.active
        ]
        changed = descendants(self.parents, [*self.rig.bone_ids[self.active], *mimic])
        self.locked = sorted(set(range(len(self.names))) - changed)

    def corrections_from(self, packet):
        np.testing.assert_array_equal(self.data["names"], packet["names"])
        np.testing.assert_array_equal(self.data["objects"], packet["objects"])
        angles = self.context["seed"].cpu().numpy().copy()
        angles[:, self.rig.body_ids] = packet["qpos"][:, 7:]
        angles[:, self.rig.finger_ids] = packet["finger_angles"]
        return angles[:, self.active] - self.seed.cpu().numpy()

    def angles(self, correction):
        result = self.context["seed"].clone()
        result[:, self.active] = self.seed + correction.clamp(self.min, self.max)
        return result

    def forward(self, correction):
        return self.rig.forward(self.angles(correction), self.context)

    def arm_directions(self, positions, rotations, basis, side):
        return arm_vectors(self.rig, positions, rotations, basis, side)

    def encode(self, positions, rotations):
        world = self.rig.packet_world(positions, rotations)
        world[:, self.locked] = self.world[:, self.locked]
        return world

    def export(self, correction, positions, rotations):
        result = self.rig.export(self.angles(correction), positions, rotations)
        result["world"][:, self.locked] = self.world[:, self.locked]
        body_columns = np.flatnonzero(~np.isin(self.rig.body_ids, self.active)) + 7
        frozen_columns = np.r_[np.arange(7), body_columns]
        result["qpos"][:, frozen_columns] = self.data["qpos"][:, frozen_columns]
        return result
