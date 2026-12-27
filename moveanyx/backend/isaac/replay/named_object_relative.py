"""Object-frame material constraints for an explicitly bound rigid-hand articulation."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from moveanyx.contact.contact_clearance import box_clearance_offset
from moveanyx.contact.contact_residual import contact_residual_m
from moveanyx.contact.grasp_material import select_support_material
from moveanyx.contact.object_relative_contact import arm_bend
from moveanyx.contact.object_relative_surface import surface_map
from moveanyx.replay.kinematics import NamedReplayKinematics


class NamedObjectRelativeContact:
    def __init__(self, replay, geometry, binding):
        self.fk = NamedReplayKinematics(replay, binding)
        self.geometry = geometry
        self.object_role = binding.get("object_role", "target_object")
        manifest = replay.manifest
        parts = [replay.meshes[i] for i in replay.object_indices
                 if replay.meshes[i].get("role", f"object_{i}") == self.object_role]
        if len(parts) != 1:
            raise ValueError(f"Expected one manipulated part with role {self.object_role!r}")
        self.vertices = np.asarray(parts[0]["vertices"], dtype=float) * [.01, -.01, .01]
        self.lower, self.upper = self.vertices.min(0), self.vertices.max(0)
        self.surface_map = (surface_map(manifest, self.object_role)
                            if manifest.get("object_relative_surface_kind") == "triangle_material_v1" else None)
        self.weights = np.asarray(manifest["interaction_contact_weights"], dtype=float)
        if (self.weights.shape != (replay.frames, 2) or not np.isfinite(self.weights).all()
                or self.weights.min() < 0 or self.weights.max() > 1):
            raise ValueError("Expected original per-frame bilateral contact weights in [0, 1]")
        self.role_indices = {"pelvis": 0}
        self.contacts = {}
        self.calibration = {}
        self.arms = {}
        for column, (side, wrist) in enumerate(self.fk.wrists.items()):
            landmarks = binding["arm_landmarks"][side]
            shoulder, elbow = [self.fk.rig.names.index(landmarks[role]) for role in ("shoulder", "elbow")]
            chain = []
            link = wrist
            while link >= 0:
                chain.append(link)
                link = self.fk.rig.parents[link]
            if elbow not in chain[1:] or shoulder not in chain[chain.index(elbow)+1:]:
                raise ValueError(f"Expected shoulder, elbow and wrist on one ordered {side} arm chain")
            self.arms[side] = [shoulder, elbow, wrist]
            self.role_indices.update({side+"_"+role: i for role, i in
                                      zip(("shoulder", "elbow", "wrist"), self.arms[side], strict=True)})
            active = np.flatnonzero(self.weights[:, column] >= .99)
            if not len(active):
                continue
            contract = manifest["object_relative_contacts"][side]
            frame = int(contract["source_calibration_frame"])
            if frame not in active:
                raise ValueError(f"{side} material calibration must use an observed grasp frame")
            sample = replay.sample(frame)
            p, r, _, _ = self.fk.forward(sample["qpos"])
            prop = next(item["pose"] for item in sample["object_poses"] if item["role"] == self.object_role)
            op = np.asarray(prop[:3]) * [.01, -.01, .01]
            ro = Rotation.from_quat(np.asarray(prop[3:]) * [-1, 1, -1, 1]).as_matrix()
            if self.surface_map is not None:
                _, anchor, normal = self.surface_map.resolve(contract)
            else:
                normalized = np.asarray(contract["normalized_surface"], dtype=float)
                axis, sign = int(contract["face_axis"]), int(contract["face_sign"])
                if (normalized.shape != (3,) or not np.isfinite(normalized).all() or np.any(abs(normalized) > 1.)
                        or axis not in (0, 1, 2) or sign not in (-1, 1) or not np.isclose(normalized[axis], sign)):
                    raise ValueError(f"Invalid observed box face for {side}")
                anchor = (self.lower + self.upper + normalized * (self.upper - self.lower)) / 2
                normal = np.eye(3)[axis] * sign
            local = (geometry[side] @ r[wrist].T + p[wrist] - op) @ ro
            point = np.asarray(contract.get("source_point", anchor), dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError("Expected a finite source material position")
            if self.surface_map is None:
                normal_in_wrist = r[wrist].T @ ro @ normal
                reference_lever = r[wrist].T @ (op + ro @ point - p[wrist])
                material = select_support_material(geometry[side], normal_in_wrist, reference_lever)
            else:
                material = int(np.argmin(np.linalg.norm(local - point, axis=1)))
            mode = contract.get("rotation_mode", "rigid")
            if mode not in ("rigid", "authored"):
                raise ValueError(f"Unknown wrist rotation contract: {mode}")
            orientation = ro.T @ r[wrist]
            self.contacts[side] = dict(material=material, anchor=anchor, residual=contact_residual_m(contract, normal),
                                       source_material_local=local[material], wrist_rotation=orientation, rotation_mode=mode)
            self.calibration[side] = dict(material_vertex=material, calibration_frame=frame,
                                          expected_rotation_xyzw=Rotation.from_matrix(orientation).as_quat().tolist())

    def adapt(self, source_qpos, object_position, object_rotation, task_offset, root_offset, *,
              source_frame, source_frame_b, source_blend_alpha):
        reference = np.array(source_qpos, dtype=float, copy=True)
        reference[:3] += root_offset
        p, r, _, _ = self.fk.forward(reference)
        prop = object_position + task_offset
        metrics, goals = {}, {}
        for column, (side, wrist) in enumerate(self.fk.wrists.items()):
            weights = self.weights[:, column]
            a, b = np.interp([source_frame, source_frame_b], np.arange(len(weights)), weights)
            alpha = (1. - source_blend_alpha) * a + source_blend_alpha * b
            metrics[side] = dict(alpha=float(alpha), reference_wrist_wxyz=Rotation.from_matrix(r[wrist]).as_quat()[[3,0,1,2]].tolist())
            contact = self.contacts.get(side)
            if contact is None:
                continue
            weight = 1. if alpha >= .99 else alpha
            lever = self.geometry[side][contact["material"]]
            surface = prop + object_rotation @ contact["anchor"]
            destination = surface + object_rotation @ contact["residual"]
            original = p[wrist] + r[wrist] @ lever
            if self.surface_map is None:
                # Preserve the authored approach relative to this hand's own
                # contact frame when the target prop dimensions change.
                authored_local = (original - root_offset - object_position) @ object_rotation
                approach = authored_local - contact["source_material_local"]
                material = destination + (1. - weight) * (object_rotation @ approach)
            else:
                material = original + weight * (destination - original)
            desired = (object_rotation @ contact["wrist_rotation"] if contact["rotation_mode"] == "rigid" else r[wrist])
            delta = Rotation.from_matrix(desired @ r[wrist].T).as_rotvec()
            orientation = Rotation.from_rotvec(weight * delta).as_matrix() @ r[wrist]
            position = material - orientation @ lever
            if weight < 1. and self.surface_map is None:
                local = (self.geometry[side] @ orientation.T + position - prop) @ object_rotation
                position += object_rotation @ box_clearance_offset(local, self.lower, self.upper)
            goals[side] = (position, orientation)
            metrics[side].update(anchor_local_m=contact["anchor"].tolist(), surface_m=surface.tolist())

        indices = self.fk.active
        reference_angles = reference[7 + indices]
        qpos = reference.copy()
        reference_bend = {side: arm_bend(*p[chain]) for side, chain in self.arms.items()}

        def residual(values):
            qpos[7 + indices] = values
            current, rotations, _, _ = self.fk.forward(qpos)
            terms = [.001 * (values - reference_angles)]
            for side, wrist in self.fk.wrists.items():
                target, orientation = goals.get(side, (p[wrist], r[wrist]))
                angle = arm_bend(*current[self.arms[side]])
                terms.extend((100. * (current[wrist] - target), 10. * (rotations[wrist] - orientation).ravel(),
                              [max(0., abs(angle - reference_bend[side]) - np.deg2rad(8.))]))
            return np.concatenate(terms)

        lower, upper = self.fk.limits[indices].T
        solution = least_squares(residual, np.clip(reference_angles, lower, upper), bounds=(lower, upper),
                                 max_nfev=80, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        qpos[7 + indices] = solution.x
        final, _, _, _ = self.fk.forward(qpos)
        for side, wrist in self.fk.wrists.items():
            metrics[side]["target_m"] = final[wrist].tolist()
            metrics[side].setdefault("surface_m", final[wrist].tolist())
        qpos[:3] = source_qpos[:3]
        return qpos, metrics

    def pose_audit(self, reference, actual, joint_names):
        p, r, _, _ = self.fk.forward(reference)
        q, s, _, _ = self.fk.forward(actual)
        return dict(kind="named_joint_object_relative_contact", role_indices=self.role_indices,
                    parents=self.fk.rig.parents.tolist(), joint_names=list(joint_names),
                    adjustable_joint_indices=self.fk.active.tolist(),
                    reference_positions=reference[7:].tolist(), actual_positions=actual[7:].tolist(),
                    reference_positions_m=p.tolist(), solved_positions_m=q.tolist(),
                    reference_rotations_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
                    solved_rotations_xyzw=Rotation.from_matrix(s).as_quat().tolist())
