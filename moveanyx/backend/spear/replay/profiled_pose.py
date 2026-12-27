"""Apply model-relative FK samples to a live SPEAR skeletal mesh."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def _fields(value):
    return {key.lower(): item for key, item in value.items()}


def _return_value(value):
    return _fields(value).get("returnvalue", value)


def _read_transform(value):
    fields = _fields(_return_value(value))
    vector = lambda key, names: [_fields(fields[key])[name] for name in names]
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(vector("rotation", "xyzw")).as_matrix()
    result[:3, :3] *= vector("scale3d", "xyz")
    result[:3, 3] = vector("translation", "xyz")
    return result


def _write_transform(matrix):
    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    if np.any(scale <= 0):
        raise ValueError("Cannot apply a singular skeletal transform")
    rotation = linear / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < 0:
        raise ValueError("Skeletal transform must not contain shear or reflection")
    return dict(Translation=dict(zip("XYZ", matrix[:3, 3].tolist())),
                Rotation=dict(zip("XYZW", Rotation.from_matrix(rotation).as_quat().tolist())),
                Scale3D=dict(zip("XYZ", scale.tolist())))


@dataclass(frozen=True)
class PoseCalibration:
    names: tuple[str, ...]
    parent_indices: np.ndarray
    reference_components: np.ndarray
    external_parent_components: np.ndarray

    @classmethod
    def from_mesh(cls, mesh, names):
        """Read the asset bind pose, including any imported armature root."""
        known = {name.casefold(): i for i, name in enumerate(names)}
        rest = {}

        def reference(name):
            key = name.casefold()
            if not name or key == "none":
                return np.eye(4)
            if key not in rest:
                index = int(mesh.GetBoneIndex(BoneName=name))
                if index < 0:
                    raise ValueError(f"UE mesh has no bone {name!r}")
                parent = str(mesh.GetParentBone(BoneName=name))
                local = _read_transform(mesh.GetRefPoseTransform(BoneIndex=index))
                rest[key] = reference(parent) @ local
            return rest[key]

        parents = tuple(str(mesh.GetParentBone(BoneName=name)) for name in names)
        return cls(
            tuple(names), np.asarray([known.get(name.casefold(), -1) for name in parents]),
            np.stack([reference(name) for name in names]),
            np.stack([reference(parent) for parent in parents]),
        )

    def apply_fk(self, rest_m, poses_m, *, align_link_origins=False):
        """Convert right-handed metre FK to Unreal parent-local transforms."""
        count = len(self.names)
        rest_m, poses_m = np.asarray(rest_m), np.asarray(poses_m)
        if rest_m.shape != (count, 4, 4) or poses_m.ndim != 4 or poses_m.shape[1:] != rest_m.shape:
            raise ValueError("Robot FK must have shape (frames, configured bones, 4, 4)")
        if not np.isfinite(rest_m).all() or not np.isfinite(poses_m).all():
            raise ValueError("Robot FK contains non-finite values")
        basis = np.diag([100., -100., 100., 1.])
        delta = basis @ poses_m @ np.linalg.inv(rest_m) @ np.linalg.inv(basis)
        component = delta @ self.reference_components
        if align_link_origins:
            # A navigation FBX may have its bind pose translated to the
            # capsule origin. Keep the asset's bone axes and put each matched
            # mechanical link at its actual solved position.
            component[..., :3, 3] = poses_m[..., :3, 3]*[100.,-100.,100.]
        parent = np.broadcast_to(self.external_parent_components, component.shape).copy()
        mapped = self.parent_indices >= 0
        parent[:, mapped] = component[:, self.parent_indices[mapped]]
        return np.linalg.solve(parent, component)


class SpearProfiledPose:
    """One temporary native render skeleton driven by validated local poses."""

    def __init__(self, backend, humanoid, names):
        self.backend = backend
        self.runtime = None
        service = backend.game.unreal_service
        native = backend._entity_actor(humanoid)
        reference = service.get_component_by_class(actor=native, uclass="USkeletalMeshComponent")
        if reference is None:
            raise ValueError("Humanoid must have a skeletal mesh component")
        self.calibration = PoseCalibration.from_mesh(reference, names)
        runtime = service.spawn_actor(uclass="AProfiledHumanoidPoseActor")
        try:
            if not runtime.BindSkeleton(Reference=reference, BoneNames=list(names)):
                raise RuntimeError(str(runtime.GetLastPoseError()))
        except BaseException:
            service.destroy_actor(actor=runtime)
            raise
        self.runtime = runtime

    @property
    def mesh(self):
        return self.runtime.GetPoseMesh()

    def apply(self, component_to_world, local_bones):
        if not self.runtime.ApplyPose(
            MeshTransform=_write_transform(component_to_world),
            LocalBones=[_write_transform(matrix) for matrix in local_bones],
        ):
            raise RuntimeError(str(self.runtime.GetLastPoseError()))

    def close(self):
        if self.runtime is not None:
            self.backend.destroy_actor(self.runtime)
            self.runtime = None


class SpearSkeletalReplay:
    """Play explicit UE parent-local transforms on a configured humanoid mesh.

    The caller owns the world clock and acknowledges each selected frame.
    """

    def __init__(self, backend, humanoid, path):
        with np.load(path, allow_pickle=False) as track:
            names = track["bone_names"]
            self.fps = float(track["fps"].item())
            self.mesh_to_world = np.asarray(track["mesh_to_world"], dtype=float)
            self.bone_to_parent = np.asarray(track["bone_to_parent"], dtype=float)
        if names.ndim != 1 or names.dtype.kind != "U" or not names.size:
            raise ValueError("bone_names must be a vector of Unreal skeletal bone names")
        names = tuple(names.tolist())
        if any(not name.strip() or name.casefold() == "none" for name in names):
            raise ValueError("bone_names contains an empty or reserved name")
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError("bone_names must be unique")
        self.frames = len(self.mesh_to_world) if self.mesh_to_world.ndim else 0
        if (not np.isfinite(self.fps) or self.fps <= 0 or not self.frames
                or self.mesh_to_world.shape != (self.frames, 4, 4)
                or self.bone_to_parent.shape != (self.frames, len(names), 4, 4)):
            raise ValueError("Skeletal replay requires positive fps and one mesh and bone pose per frame")
        for values in (self.mesh_to_world, self.bone_to_parent):
            if not np.isfinite(values).all() or not np.allclose(values[..., 3, :], [0, 0, 0, 1]):
                raise ValueError("Skeletal replay tracks must contain finite affine transforms")
        self.pose = SpearProfiledPose(backend, humanoid, names)
        try:
            self.set_frame(0)
        except BaseException:
            self.close()
            raise

    @property
    def mesh(self):
        return self.pose.mesh

    def set_frame(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < self.frames:
            raise IndexError("Skeletal replay frame is out of range")
        self.pose.apply(self.mesh_to_world[index], self.bone_to_parent[index])

    def close(self):
        self.pose.close()
