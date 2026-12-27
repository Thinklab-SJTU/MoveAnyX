"""Native kinematics described by the robot profile and static binding.

The baseline's native transforms, root trajectory and bind geometry are retained.
This adapter is independent of the direct URDF FK and is checked against it.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .model import RobotModel, RobotProfile

F = np.diag([1.0, -1.0, 1.0])


def rotations(q):
    q = np.asarray(q)
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


class NativeRobotRig:
    def __init__(self, model, resources, profile, *, refinement_groups=()):
        self.resource_path = Path(resources)
        if not isinstance(model, Mapping):
            raise TypeError("Native kinematics require an in-memory pose packet")
        self.profile = profile if isinstance(profile, RobotProfile) else RobotProfile.load(profile)
        self.cfg = json.loads(self.resource_path.read_bytes())
        keys = self.profile.data["native_bindings"]

        def resource(name):
            value = Path(self.cfg[keys[name]])
            return value if value.is_absolute() else self.resource_path.parent / value

        self.robot = RobotModel(resource("urdf"), self.profile)
        self.data = {k: v.copy() for k, v in model.items()}
        self.seed_world = self.data["world"]
        self.names = self.data["names"].tolist()
        self.parents = self.data["parents"].astype(int)
        self.count, self.bone_count = len(self.seed_world), len(self.names)
        self.binding_path = resource("skin")
        skin = json.loads(self.binding_path.read_bytes())
        if self.names != [b["name"] for b in skin["skin_bones"]]:
            raise ValueError("Native skin/baseline bone order mismatch")
        self.seed_p = self.seed_world[:, :, :3] * [0.01, -0.01, 0.01]
        self.seed_r = F @ rotations(self.seed_world[:, :, 3:7]) @ F
        ref_r = F @ rotations([b["rotation_xyzw"] for b in skin["skin_bones"]]) @ F
        self.local_seed, self.local_ref = self.seed_r.copy(), ref_r.copy()
        self.offsets = np.zeros((self.bone_count, 3))
        self.free = {i for i, p in enumerate(self.parents) if p < 0} | {
            self.names.index(n) for n in keys.get("free_bones", []) if n in self.names
        }
        self.maximum_seed_offset_drift_m = 0.0
        for i, parent in enumerate(self.parents):
            if parent < 0:
                continue
            if parent >= i:
                raise ValueError("Expected topological native bone order")
            self.local_seed[:, i] = self.seed_r[:, parent].transpose(0, 2, 1) @ self.seed_r[:, i]
            self.local_ref[i] = ref_r[parent].T @ ref_r[i]
            local = np.einsum(
                "tij,tj->ti",
                self.seed_r[:, parent].transpose(0, 2, 1),
                self.seed_p[:, i] - self.seed_p[:, parent],
            )
            self.offsets[i] = local[0]
            if i not in self.free:
                self.maximum_seed_offset_drift_m = max(
                    self.maximum_seed_offset_drift_m,
                    float(np.linalg.norm(local - local[:1], axis=-1).max()),
                )
        if self.maximum_seed_offset_drift_m > 1e-7:
            raise ValueError("Changing physical bone offsets")
        mechanical = json.loads(resource("mechanical").read_bytes())
        reference = np.asarray(mechanical["reference_qpos"], float)
        body = self.profile.data["joint_groups"]["body"]
        if reference.shape != (7 + len(body),):
            raise ValueError("Mechanical reference qpos must match declared body joint order")
        body_ids = [self.robot.joint_index[n] for n in body]
        # Static calibration and runtime FK use the same bind convention.
        # Retain SciPy arithmetic for the reference rotation to avoid amplifying
        # rounding differences in the nonsmooth contact objective.
        values = dict(zip(body, reference[7:]))
        reference_r = {
            self.robot.root_link: Rotation.from_quat(reference[3:7][[1, 2, 3, 0]]).as_matrix()
        }
        for joint in self.robot.ordered_joints:
            value = values.get(joint.name, 0.0)
            if joint.mimic is not None:
                index, factor, offset = self.robot.expressions[joint.name]
                value = values.get(self.robot.joint_names[index], 0.0) * factor + offset
            reference_r[joint.child] = (
                reference_r[joint.parent]
                @ joint.rotation
                @ Rotation.from_rotvec(joint.axis * value).as_matrix()
            )
        self.bind = {}
        for bone in mechanical["pose"]["bones"]:
            name = bone["name"]
            if name in self.robot.link_index:
                self.bind[name] = reference_r[name].T @ F @ rotations(bone["rotation_xyzw"]) @ F
        by_child = {j.child: j for j in self.robot.ordered_joints}
        for i, name in enumerate(self.names):
            if name in self.bind or i in self.free:
                continue
            j = by_child.get(name)
            parent = self.parents[i]
            if j is None or self.names[parent] != j.parent or j.parent not in self.bind:
                raise ValueError("Native/physical parent mismatch: " + name)
            self.bind[name] = j.rotation.T @ self.bind[j.parent] @ self.local_ref[i]
        self.joint_names = self.robot.joint_names
        self.body_ids = np.array(body_ids, int)
        self.finger_ids = self.robot.groups["fingers"]
        axes, rests, bone_ids, seed, residuals = [], [], [], [], []
        qpos = self.data["qpos"]
        if qpos.shape != (self.count, 7 + len(body)):
            raise ValueError("Baseline qpos differs from declared body order")
        body_column = {name: i for i, name in enumerate(body)}
        for name in self.joint_names:
            joint = self.robot.joints[name]
            i = self.names.index(joint.child)
            if self.names[self.parents[i]] != joint.parent:
                raise ValueError("Native joint hierarchy mismatch: " + name)
            axis = self.bind[joint.child].T @ joint.axis
            axis /= np.linalg.norm(axis)
            rest = self.bind[joint.parent].T @ joint.rotation @ self.bind[joint.child]
            relative = rest.T @ self.local_seed[:, i]
            theta = (
                qpos[:, 7 + body_column[name]]
                if name in body_column
                else Rotation.from_matrix(relative).as_rotvec() @ axis
            )
            ideal = rest @ Rotation.from_rotvec(theta[:, None] * axis).as_matrix()
            residual = np.degrees(
                Rotation.from_matrix(ideal.transpose(0, 2, 1) @ self.local_seed[:, i]).magnitude()
            )
            if joint.kind not in ("revolute", "continuous"):
                raise ValueError("Native bridge currently requires rotational joints")
            axes.append(axis)
            rests.append(rest)
            bone_ids.append(i)
            seed.append(theta)
            residuals.append(residual)
        self.axes, self.rests, self.bone_ids = (
            np.asarray(axes),
            np.asarray(rests),
            np.asarray(bone_ids),
        )
        self.joint_for_bone = dict(zip(bone_ids, range(len(self.joint_names))))
        self.seed_angles, self.seed_residual_degrees = (
            np.stack(seed, axis=1),
            np.stack(residuals, axis=1),
        )
        self.refinement_joints = (
            np.unique(np.concatenate([self.robot.groups[group] for group in refinement_groups]))
            if refinement_groups
            else None
        )
        checked = self.body_ids if self.refinement_joints is None else self.refinement_joints
        tolerance = 1e-4 if self.refinement_joints is None else 0.02
        if self.seed_residual_degrees[:, checked].max(initial=0) > tolerance:
            raise ValueError("Baseline body not reproduced by physical parameters")
        self.mimic_joints = tuple(j for j in self.robot.ordered_joints if j.mimic is not None)
        mimic_axes, mimic_rests, mimic_bones, expressions = [], [], [], []
        for joint in self.mimic_joints:
            if joint.kind not in ("revolute", "continuous"):
                raise ValueError("Native bridge currently requires rotational mimic joints")
            i = self.names.index(joint.child)
            if self.names[self.parents[i]] != joint.parent:
                raise ValueError("Native mimic hierarchy mismatch: " + joint.name)
            axis = self.bind[joint.child].T @ joint.axis
            axis /= np.linalg.norm(axis)
            rest = self.bind[joint.parent].T @ joint.rotation @ self.bind[joint.child]
            index, factor, offset = self.robot.expressions[joint.name]
            theta = self.seed_angles[:, index] * factor + offset
            ideal = rest @ Rotation.from_rotvec(theta[:, None] * axis).as_matrix()
            residual = np.degrees(
                Rotation.from_matrix(ideal.transpose(0, 2, 1) @ self.local_seed[:, i]).magnitude()
            )
            if residual.max(initial=0) > 1e-4:
                raise ValueError("Baseline violates declared mimic coupling: " + joint.name)
            mimic_axes.append(axis)
            mimic_rests.append(rest)
            mimic_bones.append(i)
            expressions.append((index, factor, offset))
        self.mimic_axes, self.mimic_rests = np.asarray(mimic_axes), np.asarray(mimic_rests)
        self.mimic_expressions = expressions
        self.mimic_bones = np.asarray(mimic_bones, dtype=int)
        self.mimic_for_bone = {bone: index for index, bone in enumerate(self.mimic_bones)}
        self.lower, self.upper, self.velocity = (
            self.robot.lower,
            self.robot.upper,
            self.robot.velocity,
        )

    def tensors(self, device="cpu", dtype=torch.float64):
        def t(x):
            return torch.as_tensor(x, device=device, dtype=dtype)

        x, y, z = t(self.axes).unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
        result = dict(
            p=t(self.seed_p),
            r=t(self.seed_r),
            local=t(self.local_seed),
            offsets=t(self.offsets),
            rest=t(self.rests),
            K=skew,
            K2=skew @ skew,
            lower=t(self.lower),
            upper=t(self.upper),
            velocity=t(self.velocity),
            seed=t(self.seed_angles),
        )
        if self.mimic_joints:
            x, y, z = t(self.mimic_axes).unbind(-1)
            zero = torch.zeros_like(x)
            skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
            result.update(
                mimic_rest=t(self.mimic_rests),
                mimic_K=skew,
                mimic_K2=skew @ skew,
                mimic_driver=torch.tensor(
                    [v[0] for v in self.mimic_expressions], device=device, dtype=torch.long
                ),
                mimic_factor=t([v[1] for v in self.mimic_expressions]),
                mimic_offset=t([v[2] for v in self.mimic_expressions]),
            )
        return result

    def forward(self, angles, context):
        if tuple(angles.shape) != (self.count, len(self.joint_names)):
            raise ValueError("All source frames and configured joints required")
        eye = torch.eye(3, device=angles.device, dtype=angles.dtype)
        reference = context["seed"] if self.refinement_joints is not None else None
        if reference is not None:
            # Apply calibrated joint-axis corrections to the actual imported pose.
            # Unedited tracks retain even their small compression residuals.
            angles = angles - reference
        turn = (
            eye
            + torch.sin(angles)[..., None, None] * context["K"]
            + (1 - torch.cos(angles))[..., None, None] * context["K2"]
        )
        rest = context["rest"] if reference is None else context["local"][:, self.bone_ids]
        motors = rest @ turn
        if self.mimic_joints:
            coupled = angles[:, context["mimic_driver"]] * context["mimic_factor"]
            if reference is None:
                coupled = coupled + context["mimic_offset"]
            mimic_turn = (
                eye
                + torch.sin(coupled)[..., None, None] * context["mimic_K"]
                + (1 - torch.cos(coupled))[..., None, None] * context["mimic_K2"]
            )
            mimic_rest = (
                context["mimic_rest"]
                if reference is None
                else context["local"][:, self.mimic_bones]
            )
            mimic_motors = mimic_rest @ mimic_turn
        positions, rotations_out = [], []
        for i, parent in enumerate(self.parents):
            if i in self.free:
                positions.append(context["p"][:, i])
                rotations_out.append(context["r"][:, i])
                continue
            local = (
                motors[:, self.joint_for_bone[i]]
                if i in self.joint_for_bone
                else context["local"][:, i]
            )
            if i in self.mimic_for_bone:
                local = mimic_motors[:, self.mimic_for_bone[i]]
            positions.append(
                positions[parent]
                + (rotations_out[parent] @ context["offsets"][i, :, None]).squeeze(-1)
            )
            rotations_out.append(rotations_out[parent] @ local)
        return torch.stack(positions, 1), torch.stack(rotations_out, 1)

    def packet_world(self, positions, rotations_out):
        result = self.seed_world.copy()
        result[:, :, :3] = positions.detach().cpu().numpy() * [100.0, -100.0, 100.0]
        r = rotations_out.detach().cpu().numpy()
        result[:, :, 3:7] = (
            Rotation.from_matrix((F @ r @ F).reshape(-1, 3, 3))
            .as_quat()
            .reshape(self.count, self.bone_count, 4)
        )
        return result

    def export(self, angles, positions, rotations_out):
        values = angles.detach().cpu().numpy()
        result = dict(self.data)
        result["world"] = self.packet_world(positions, rotations_out)
        result["qpos"] = self.data["qpos"].copy()
        result["qpos"][:, 7:] = values[:, self.body_ids]
        result["finger_joint_names"] = np.array(
            [self.joint_names[i] for i in self.finger_ids], dtype=str
        )
        result["finger_angles"] = values[:, self.finger_ids]
        return result
