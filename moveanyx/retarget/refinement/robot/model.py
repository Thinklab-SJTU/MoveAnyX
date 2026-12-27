"""Validated URDF topology and batched differentiable FK, independent of robot name.

Coordinates are right-handed metres. Joint arrays are explicitly named; URDF
document order, qpos order and native-render bone order are never conflated.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def vector(text, default):
    result = np.fromstring(text, sep=" ") if text is not None else np.array(default, float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Expected a finite three-vector")
    return result


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    xyz: np.ndarray
    rotation: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity: float
    mimic: tuple | None


@dataclass(frozen=True)
class RobotProfile:
    path: Path
    data: dict

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported robot-profile schema")
        for key in ("id", "joint_groups", "contacts", "feet", "native_bindings"):
            if key not in data:
                raise ValueError("Missing profile field: " + key)
        if set(data["contacts"]) != {"left", "right"} or set(data["feet"]) != {"left", "right"}:
            raise ValueError("Declare both hand and foot roles")
        return cls(path, data)

    @property
    def identity(self):
        return self.data["id"]

    @property
    def sha256(self):
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


class RobotModel:
    """One rooted URDF tree, including fixed links and optional mimic joints."""

    def __init__(self, urdf, profile):
        self.path = Path(urdf).resolve()
        self.profile = profile if isinstance(profile, RobotProfile) else RobotProfile.load(profile)
        tree = ET.parse(self.path).getroot()
        self.urdf_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        names = [node.get("name") for node in tree.findall("link")]
        if not names or len(set(names)) != len(names) or any(not n for n in names):
            raise ValueError("URDF links must be nonempty and unique")
        self.links = {node.get("name"): node for node in tree.findall("link")}
        joints = {}
        children = set()
        for node in tree.findall("joint"):
            name = node.get("name")
            kind = node.get("type")
            if kind not in ("fixed", "revolute", "continuous", "prismatic"):
                raise ValueError("Unsupported joint type: " + str(kind))
            parent, child = node.find("parent").get("link"), node.find("child").get("link")
            if (
                not name
                or name in joints
                or child in children
                or parent not in self.links
                or child not in self.links
            ):
                raise ValueError("Duplicate joint/child or unknown link: " + str(name))
            children.add(child)
            origin, axis, limit = node.find("origin"), node.find("axis"), node.find("limit")
            xyz = vector(origin.get("xyz") if origin is not None else None, [0, 0, 0])
            rpy = vector(origin.get("rpy") if origin is not None else None, [0, 0, 0])
            direction = vector(axis.get("xyz") if axis is not None else None, [1, 0, 0])
            if kind != "fixed" and np.linalg.norm(direction) < 1e-12:
                raise ValueError("Zero physical joint axis: " + name)
            direction = direction / max(np.linalg.norm(direction), 1e-12)
            lo, hi, speed = -np.inf, np.inf, np.nan
            if kind in ("revolute", "prismatic"):
                if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                    raise ValueError("Missing physical position limits: " + name)
                lo, hi = float(limit.get("lower")), float(limit.get("upper"))
                if not np.isfinite([lo, hi]).all() or lo >= hi:
                    raise ValueError("Invalid position limits: " + name)
            if limit is not None and limit.get("velocity") is not None:
                speed = float(limit.get("velocity"))
                if not np.isfinite(speed) or speed <= 0:
                    raise ValueError("Invalid velocity limit: " + name)
            mimic = node.find("mimic")
            relation = (
                None
                if mimic is None
                else (
                    mimic.get("joint"),
                    float(mimic.get("multiplier", 1)),
                    float(mimic.get("offset", 0)),
                )
            )
            if relation is not None and (kind == "fixed" or not np.isfinite(relation[1:]).all()):
                raise ValueError("Invalid mimic relation: " + name)
            joints[name] = Joint(
                name,
                kind,
                parent,
                child,
                xyz,
                Rotation.from_euler("xyz", rpy).as_matrix(),
                direction,
                lo,
                hi,
                speed,
                relation,
            )
        roots = set(names) - children
        if len(roots) != 1:
            raise ValueError("URDF must have exactly one root")
        self.root_link = roots.pop()
        if self.profile.data.get("root_link") != self.root_link:
            raise ValueError("Profile and URDF root differ")
        remaining, ordered, known = dict(joints), [], {self.root_link}
        while remaining:
            available = [n for n, j in remaining.items() if j.parent in known]
            if not available:
                raise ValueError("Disconnected or cyclic URDF")
            for name in available:
                joint = remaining.pop(name)
                ordered.append(joint)
                known.add(joint.child)
        if known != set(names):
            raise ValueError("Disconnected link")
        self.joints = joints
        self.ordered_joints = tuple(ordered)
        self.names = (self.root_link,) + tuple(j.child for j in ordered)
        self.link_index = {n: i for i, n in enumerate(self.names)}
        self.parents = np.array([-1] + [self.link_index[j.parent] for j in ordered])
        independent = {n for n, j in joints.items() if j.kind != "fixed" and j.mimic is None}
        declared = self.profile.data.get("joint_order")
        self.joint_names = tuple(
            declared if declared is not None else [j.name for j in ordered if j.name in independent]
        )
        if (
            len(set(self.joint_names)) != len(self.joint_names)
            or set(self.joint_names) != independent
        ):
            raise ValueError("Joint order must name every independent physical joint exactly once")
        self.joint_index = {n: i for i, n in enumerate(self.joint_names)}
        # Flatten mimic chains, detecting cycles independently of link topology.
        self.expressions = {}

        def expression(name, stack=()):
            if name in stack or name not in joints or joints[name].kind == "fixed":
                raise ValueError("Invalid or cyclic mimic chain: " + name)
            joint = joints[name]
            if joint.mimic is None:
                return self.joint_index[name], 1.0, 0.0
            source, factor, offset = joint.mimic
            if joints.get(source) is None or joints[source].kind != joint.kind:
                raise ValueError("Mimic source has incompatible joint type")
            index, mult, bias = expression(source, stack + (name,))
            return index, factor * mult, factor * bias + offset

        for name, joint in joints.items():
            if joint.kind != "fixed":
                self.expressions[name] = expression(name)
        self.groups = {}
        for group, members in self.profile.data["joint_groups"].items():
            if len(members) != len(set(members)) or not set(members) <= independent:
                raise ValueError("Invalid joint group: " + group)
            self.groups[group] = np.array([self.joint_index[n] for n in members], dtype=int)
        body = set(self.profile.data["joint_groups"].get("body", []))
        fingers = set(self.profile.data["joint_groups"].get("fingers", []))
        if body & fingers or body | fingers != independent:
            raise ValueError("Body and finger groups must partition independent physical joints")
        if not set(self.profile.data["joint_groups"].get("wrists", [])) <= body:
            raise ValueError("Wrist group must belong to body joints")
        if self.profile.data.get("hand_configuration") == "fixed" and fingers:
            raise ValueError("Fixed-hand profile declares movable finger joints")
        for side, links in self.profile.data.get("hand_surface_links", {}).items():
            if not links or not set(links) <= set(self.links):
                raise ValueError("Unknown or empty hand surface links for " + side)
        for roles in (self.profile.data["contacts"], self.profile.data["feet"]):
            for role in roles.values():
                if role["link"] not in self.links:
                    raise ValueError("Unknown contact/foot link: " + role["link"])
                vector(" ".join(map(str, role.get("xyz", [0, 0, 0]))), [0, 0, 0])
        self.lower = np.array([joints[n].lower for n in self.joint_names])
        self.upper = np.array([joints[n].upper for n in self.joint_names])
        self.velocity = np.array([joints[n].velocity for n in self.joint_names])
        # A coupled finger is not another control coordinate. Its physical
        # position/rate limits also constrain the independent driving joint.
        self.mimic_constraints = []
        for name, joint in joints.items():
            if joint.mimic is None:
                continue
            index, factor, offset = self.expressions[name]
            if factor == 0:
                if not joint.lower <= offset <= joint.upper:
                    raise ValueError("Constant mimic angle violates physical limits: " + name)
            else:
                bounds = sorted(((joint.lower - offset) / factor, (joint.upper - offset) / factor))
                self.lower[index] = max(self.lower[index], bounds[0])
                self.upper[index] = min(self.upper[index], bounds[1])
                if self.lower[index] > self.upper[index]:
                    raise ValueError("Incompatible coupled joint limits: " + name)
                if np.isfinite(joint.velocity):
                    self.velocity[index] = np.fmin(
                        self.velocity[index], joint.velocity / abs(factor)
                    )
            self.mimic_constraints.append(
                dict(joint=name, driver=self.joint_names[index], multiplier=factor, offset=offset)
            )
        for side, points in self.profile.data.get("arm_landmarks", {}).items():
            if len(points) != 3:
                raise ValueError("Declare shoulder, elbow and wrist proxies for " + side)
            for point in points:
                if point["link"] not in self.links:
                    raise ValueError("Unknown anatomical proxy link")
                if point.get("axis_point_joint"):
                    joint = joints.get(point["axis_point_joint"])
                    if (
                        joint is None
                        or joint.child != point["link"]
                        or joint.kind not in ("revolute", "continuous")
                    ):
                        raise ValueError("Anatomical proxy must refer to its physical hinge axis")

    def tensors(self, device="cpu", dtype=torch.float64):
        def t(value):
            return torch.as_tensor(np.asarray(value), device=device, dtype=dtype)

        return {
            j.name: dict(xyz=t(j.xyz), rotation=t(j.rotation), axis=t(j.axis))
            for j in self.ordered_joints
        }

    def forward(self, angles, context=None, root_position=None, root_rotation=None):
        if angles.ndim != 2 or angles.shape[1] != len(self.joint_names):
            raise ValueError("Expected frame-by-declared-joint angles")
        if not torch.isfinite(angles).all():
            raise ValueError("Nonfinite joint angles")
        count = len(angles)
        context = self.tensors(angles.device, angles.dtype) if context is None else context
        eye = torch.eye(3, device=angles.device, dtype=angles.dtype)
        p0 = angles.new_zeros((count, 3)) if root_position is None else root_position
        r0 = eye.expand(count, 3, 3) if root_rotation is None else root_rotation
        if p0.shape != (count, 3) or r0.shape != (count, 3, 3):
            raise ValueError("Root trajectory shape mismatch")
        positions, orientations = [p0], [r0]
        for joint in self.ordered_joints:
            ctx = context[joint.name]
            parent = self.link_index[joint.parent]
            p = positions[parent] + (orientations[parent] @ ctx["xyz"][:, None]).squeeze(-1)
            rotation = orientations[parent] @ ctx["rotation"]
            if joint.kind != "fixed":
                index, factor, offset = self.expressions[joint.name]
                value = angles[:, index] * factor + offset
                if joint.kind == "prismatic":
                    p = p + (rotation @ (value[:, None] * ctx["axis"])[..., None]).squeeze(-1)
                else:
                    x, y, z = ctx["axis"].unbind()
                    zero = x * 0
                    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
                    turn = (
                        eye
                        + torch.sin(value)[:, None, None] * skew
                        + (1 - torch.cos(value))[:, None, None] * (skew @ skew)
                    )
                    rotation = rotation @ turn
            positions.append(p)
            orientations.append(rotation.expand(count, 3, 3))
        return torch.stack(positions, 1), torch.stack(orientations, 1)

    def contact_points(self, positions, rotations):
        result = {}
        for side, item in self.profile.data["contacts"].items():
            index = self.link_index[item["link"]]
            offset = positions.new_tensor(item.get("xyz", [0, 0, 0]))
            result[side] = positions[:, index] + (rotations[:, index] @ offset[:, None]).squeeze(-1)
        return result

    def metadata(self):
        return dict(
            robot=self.profile.identity,
            urdf=str(self.path),
            urdf_sha256=self.urdf_sha256,
            profile_sha256=self.profile.sha256,
            root_link=self.root_link,
            joint_names=list(self.joint_names),
            groups={n: v.tolist() for n, v in self.groups.items()},
            links=len(self.names),
            physical_joint_count=len(self.joint_names),
            mimic_constraints=self.mimic_constraints,
            unknown_velocity_joints=[
                n for n, v in zip(self.joint_names, self.velocity) if not np.isfinite(v)
            ],
        )
