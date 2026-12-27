"""Read and sample replay artifacts without a simulator backend."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from moveanyx.quaternions import slerp_wxyz
from moveanyx.motion.articulation import ArticulationClip
from moveanyx.robots.g1 import G1_JOINT_NAMES_29


def replay_object_indices(manifest: Mapping[str, Any]) -> tuple[int, ...]:
    """Packed mesh indices in the order used by the object's pose readback."""
    meshes = manifest.get("target_meshes", ())
    if "object_part_indices" not in manifest:
        # Early paired files identified body geometry with the legacy G1 tag.
        return tuple(i for i, part in enumerate(meshes)
                     if isinstance(part.get("role"), str) and part["role"].lower() != "g1")
    values = manifest["object_part_indices"]
    if not isinstance(values, (list, tuple)):
        raise ValueError("object_part_indices must be an array")
    indices = []
    for value in values:
        if (type(value) not in (int, float) or not 0 <= value < len(meshes)
                or int(value) != value or value in indices):
            raise ValueError("Object part indices must be distinct mesh indices")
        indices.append(int(value))
    return tuple(indices)


@dataclass(frozen=True)
class PairedSkeletalTracks:
    """Asset bindings for the source and target slots in paired UE replay."""

    source_mesh: str
    source_animation: str
    target_mesh: str
    target_animation: str
    source_pelvis_mount: str | None
    object_transforms_file: str
    source_embodiment: str = "smplx"
    target_embodiment: str = "g1"
    target_pelvis_mount: str | None = None
    grasp_reference_track: str = "source"

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> PairedSkeletalTracks:
        assets = manifest.get("skeletal_replay")
        if not isinstance(assets, dict):
            raise ValueError("Skeletal replay needs source and target tracks")
        if "source" in assets or "target" in assets:
            source, target = assets.get("source"), assets.get("target")
            if not isinstance(source, dict) or not isinstance(target, dict):
                raise ValueError("Skeletal replay needs both named tracks")
            paths = (source.get("mesh"), source.get("animation"), target.get("mesh"), target.get("animation"))
            source_embodiment = normalize_replay_embodiment(source.get("embodiment", "smplx"))
            target_embodiment = normalize_replay_embodiment(target.get("embodiment", "g1"))
            if source_embodiment == target_embodiment:
                raise ValueError("Paired skeletal tracks must declare distinct embodiment names")
            for slot in (source, target):
                if "pelvis_calibration_mount" in slot:
                    mount = slot["pelvis_calibration_mount"]
                    if not isinstance(mount, str) or not mount.strip():
                        raise ValueError("Pelvis calibration needs a named mount track")
                if "mesh_to_actor_xyzw" in slot:
                    q = np.asarray(slot["mesh_to_actor_xyzw"], dtype=float)
                    if q.shape != (4,) or not np.isclose(q @ q, 1., atol=1e-4, rtol=0.):
                        raise ValueError("mesh_to_actor_xyzw must be a finite unit quaternion")
                if "alignment_cm" in slot:
                    xyz = np.asarray(slot["alignment_cm"], dtype=float)
                    if xyz.shape != (3,) or not np.isfinite(xyz).all():
                        raise ValueError("alignment_cm must contain three finite coordinates")
            pelvis_mount = source.get("pelvis_calibration_mount")
            target_mount = target.get("pelvis_calibration_mount")
        else:
            paths = tuple(assets.get(key) for key in (
                "smplx_mesh", "smplx_animation", "g1_mesh", "g1_animation"))
            pelvis_mount = "smplx:third_person"
            target_mount = None
            source_embodiment, target_embodiment = "smplx", "g1"
        if any(not isinstance(path, str) or not path.strip() for path in paths):
            raise ValueError("Skeletal replay needs a mesh and animation on each track")
        object_file = manifest.get("object_transforms_file", "g1_transforms.bin")
        if (not isinstance(object_file, str) or not object_file
                or any(char in object_file for char in ("/", "\\", ":"))
                or object_file in (".", "..")):
            raise ValueError("Object transform track must be a file in the replay package")
        grasp_reference = assets.get("grasp_reference_track", "source")
        if grasp_reference not in ("source", "target"):
            raise ValueError("grasp_reference_track must name a source or target track")
        return cls(*paths, pelvis_mount, object_file, source_embodiment, target_embodiment, target_mount, grasp_reference)


def normalize_replay_embodiment(embodiment: Any) -> str:
    name = getattr(embodiment, "value", embodiment)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Replay embodiment must be a non-empty name")
    return name.strip().casefold()


def is_legacy_g1_embodiment(embodiment: Any) -> bool:
    """Identify robots that can consume the historical G1 joint layout."""
    return normalize_replay_embodiment(embodiment) in {
        "g1", "g1_29dof", "unitree_g1", "unitree_g1_29dof",
    }


def replay_camera_channel(channels, embodiment, view: str) -> str | None:
    """Return the recorded key, matching owner identity as the replay resolver does."""
    owner = normalize_replay_embodiment(embodiment) if embodiment else None
    candidates = (f"{owner}:{view}", view) if owner else (view,)
    for candidate in candidates:
        matches = [key for key in channels if key.casefold() == candidate.casefold()]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous replay camera channel {candidate!r}")
        if matches:
            return matches[0]
    return None


def paired_replay_embodiments(manifest: Mapping[str, Any]) -> tuple[str, str]:
    """Source and target identities in track order, including old unnamed packages."""
    assets = manifest.get("skeletal_replay")
    tracks = (PairedSkeletalTracks.from_manifest(manifest)
              if isinstance(assets, dict) and ("source" in assets or "target" in assets) else None)
    return (tracks.source_embodiment, tracks.target_embodiment) if tracks else ("smplx", "g1")


def paired_replay_track(manifest: Mapping[str, Any], embodiment: Any) -> str:
    """Return the execution slot selected by a manifest's declared identity."""
    selected = normalize_replay_embodiment(embodiment)
    names = paired_replay_embodiments(manifest)
    for name, role in zip(names, ("source", "target"), strict=True):
        if selected == name:
            return role
    raise ValueError(f"Replay has no track for {selected!r}; available tracks are {', '.join(names)}")


def replay_track_role(manifest: Mapping[str, Any], embodiment: Any) -> str:
    """Single-track packages have one owner and no comparison partner."""
    if "skeletal_replay" not in manifest:
        if "joint_trajectory_file" in manifest:
            # Older standalone joint streams bind to the caller's configured articulation.
            role, legacy_owner = "target", embodiment
        elif manifest.get("representation") == "smplx_vertex_mesh":
            role, legacy_owner = "source", "smplx"
        else:
            return paired_replay_track(manifest, embodiment)
        owner = normalize_replay_embodiment(manifest.get("embodiment", legacy_owner))
        if owner != normalize_replay_embodiment(embodiment):
            raise ValueError(f"Requested body does not match {role} trajectory {owner!r}")
        return role
    return paired_replay_track(manifest, embodiment)


def pelvis_reference_poses(package: Path, manifest: Mapping[str, Any], role: str) -> np.ndarray | None:
    """Read the calibrated actor-space XYZ/XYZW for a track that declares a pelvis mount."""
    slots = manifest.get("skeletal_replay", {})
    if "source" in slots or "target" in slots:
        tracks = PairedSkeletalTracks.from_manifest(manifest)
        mount = tracks.source_pelvis_mount if role == "source" else tracks.target_pelvis_mount
    else:
        mount = manifest.get("pelvis_calibration_mount", "smplx:third_person") if role == "source" else None
    names = manifest.get("camera_mounts", ())
    if mount is None or not isinstance(names, (list, tuple)) or mount not in names:
        return None
    filename = manifest.get("camera_mounts_file")
    if not filename:
        raise ValueError("Replay declares a pelvis camera mount but no camera_mounts_file")
    path = (package / filename).resolve()
    if not path.is_relative_to(package.resolve()):
        raise ValueError("Pelvis reference track escapes replay package")
    frames = int(manifest["frames"] if "frames" in manifest else len(manifest["root_centres"]))
    values = np.fromfile(path, dtype="<f4")
    if values.size != frames * len(names) * 7:
        raise ValueError(f"Invalid pelvis reference size for {path.name}")
    return values.reshape(frames, len(names), 7)[:, names.index(mount)].astype(float)


def paired_track_uses_legacy_adapter(manifest: Mapping[str, Any], role: str) -> bool:
    """Existing caches advertise the legacy slot implicitly, custom tracks opt in."""
    if role not in ("source", "target"):
        raise ValueError("Replay adapter must be selected on the source or target track")
    assets = manifest.get("skeletal_replay")
    slot = assets.get(role) if isinstance(assets, dict) else None
    if not isinstance(slot, dict):
        return True
    enabled = slot.get("use_legacy_adapter", "embodiment" not in slot)
    if not isinstance(enabled, bool):
        raise ValueError(f"{role}.use_legacy_adapter must be a boolean")
    if enabled and role == "target" and not is_legacy_g1_embodiment(slot.get("embodiment", "g1")):
        raise ValueError("The legacy G1 replay adapter requires a G1 target")
    return enabled


def paired_contact_model(manifest: Mapping[str, Any], role: str) -> str:
    """Resolve landmark IK by default; historical target packages supplied a 29-DoF stream."""
    legacy = paired_track_uses_legacy_adapter(manifest, role)
    slot = (manifest.get("skeletal_replay") or {}).get(role, {})
    if "contact_model" in slot:
        model = slot["contact_model"]
        if model not in ("skeletal_landmarks", "g1_29dof"):
            raise ValueError(f"Unknown paired contact model {model!r}")
        if model == "g1_29dof":
            if role != "target":
                raise ValueError("The legacy 29-DoF qpos stream belongs to the target track")
            if not is_legacy_g1_embodiment(slot.get("embodiment", "g1")):
                raise ValueError("The g1_29dof contact model requires a G1 target")
        return model
    return "g1_29dof" if legacy and role == "target" else "skeletal_landmarks"


def articulated_replay_manifest(path: str | Path) -> Path | None:
    """Find a named articulation package without interpreting legacy G1 caches."""
    path = Path(path).expanduser().resolve()
    candidate = path / "articulated_replay.json" if path.is_dir() else path
    return candidate if candidate.name == "articulated_replay.json" and candidate.is_file() else None


def paired_articulation_manifests(root: Path, manifest: Mapping[str, Any]) -> dict[str, Path]:
    """Read optional articulation bindings from the paired replay descriptors."""
    root = root.resolve()
    slots = manifest.get("skeletal_replay") or {}
    bindings = {}
    for role in ("source", "target"):
        slot = slots.get(role)
        if not isinstance(slot, dict) or "articulation_manifest" not in slot:
            continue
        name = Path(slot["articulation_manifest"])
        path = (root / name).resolve()
        if name.anchor or not path.is_relative_to(root):
            raise ValueError("Articulation manifest escapes the paired replay directory")
        if path.name != "articulated_replay.json":
            raise ValueError("An articulation binding must point to an articulated_replay.json file")
        if not path.is_file():
            raise FileNotFoundError(path)
        bindings[role] = path
    return bindings


def resolve_replay_track(replay: str | Path, embodiment: str) -> tuple[Path, str]:
    """Resolve the requested track without using the last actor spawned by this backend."""
    path = Path(replay).expanduser().resolve()
    named = articulated_replay_manifest(path)
    paired = path / "g1_replay.json" if path.is_dir() else path
    human = path / "human_replay.json" if path.is_dir() else path
    selected = normalize_replay_embodiment(embodiment)
    paired_manifest = None
    if paired.is_file() and paired.name == "g1_replay.json":
        paired_manifest = json.loads(paired.read_text(encoding="utf-8"))
        if selected in paired_replay_embodiments(paired_manifest):
            role = paired_replay_track(paired_manifest, selected)
            bound = paired_articulation_manifests(paired.parent, paired_manifest).get(role)
            if bound is not None:
                owner = json.loads(bound.read_text(encoding="utf-8")).get("embodiment", selected)
                if normalize_replay_embodiment(owner) != selected:
                    raise ValueError(f"Requested body does not match articulation track {owner!r}")
                return bound, "named_articulation_with_object_transforms"
    identity = json.loads(named.read_text(encoding="utf-8")).get("embodiment") if named else None
    matches_named = (identity is not None
                     and normalize_replay_embodiment(identity) == selected)
    if matches_named or (named and (path == named or not (paired.is_file() or human.is_file()))):
        if identity is not None and not matches_named:
            raise ValueError(f"Requested body does not match articulation track {identity!r}")
        return named, "named_articulation_with_object_transforms"
    if paired_manifest is not None:
        manifest = paired_manifest
        role = replay_track_role(manifest, embodiment)
        if role == "source":
            if "source" not in (manifest.get("skeletal_replay") or {}) and human.is_file():
                return human, "smplx_vertex_mesh"
            return paired, "smplx_vertex_mesh"
        if named and not identity:
            return named, "named_articulation_with_object_transforms"
        if not paired_track_uses_legacy_adapter(manifest, role):
            raise ValueError("Named target requires an articulated_replay.json joint trajectory")
        return paired, "g1_qpos_with_object_transforms"
    if human.is_file() and human.name == "human_replay.json":
        manifest = json.loads(human.read_text(encoding="utf-8"))
        manifest.setdefault("representation", "smplx_vertex_mesh")
        if named and identity is None and normalize_replay_embodiment(embodiment) != normalize_replay_embodiment(manifest.get('embodiment', 'smplx')):
            return named, "named_articulation_with_object_transforms"
        replay_track_role(manifest, embodiment)
        return human, "smplx_vertex_mesh"
    # Older clients can pass a worker-owned legacy package directory.
    role = paired_replay_track({}, embodiment)
    return (human if role == "source" else path,
            "smplx_vertex_mesh" if role == "source" else "g1_qpos_with_object_transforms")


class ArticulatedHoiNavReplay:
    """Read named articulation tracks and existing HiPHI G1 caches."""

    def __init__(self, path: str | Path):
        named_manifest = articulated_replay_manifest(path)
        manifest_path = named_manifest or Path(path).expanduser().resolve()
        if manifest_path.is_dir():
            manifest_path = manifest_path / "g1_replay.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        if named_manifest is None and manifest_path.name != "g1_replay.json":
            raise ValueError(f"Unknown articulation replay manifest: {manifest_path}")
        self.manifest_path = manifest_path
        self.root = manifest_path.parent
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.named_articulation = named_manifest is not None
        self.frames = int(self.manifest.get("frames", 0))
        self.fps = float(self.manifest.get("fps", 0.0))
        if self.frames < 2 or self.fps <= 0.0:
            raise ValueError(f"invalid G1 replay dimensions: {manifest_path}")
        if self.named_articulation:
            clip_path = self._package_file(self.manifest["joint_trajectory_file"])
            clip_candidates = (clip_path,)
        else:
            clip_candidates = (
                self.root / "g1_trajectory.npz",
                self.root / "g1_contact_qpos.npz",
                self.root / "g1_gmr.npz",
            )
        clip_path = next((item for item in clip_candidates if item.is_file()), None)
        if clip_path is None:
            raise FileNotFoundError(
                f"G1 replay has no qpos trajectory beside {manifest_path}"
            )
        # Only the identified G1 package format may supply its documented joint order.
        joint_order = () if self.named_articulation else G1_JOINT_NAMES_29
        self.clip = ArticulationClip.load(clip_path, joint_order=joint_order)
        if self.clip.frames != self.frames or abs(self.clip.fps - self.fps) > 1e-4:
            raise ValueError("G1 replay manifest and qpos trajectory disagree")
        self.meshes = tuple(self.manifest.get("target_meshes", ()))
        self.object_indices = replay_object_indices(self.manifest)
        self.transforms = self._load_transforms()
        self.camera_mount_names = tuple(str(item) for item in self.manifest.get("camera_mounts", ()))
        self.camera_mounts = self._load_camera_mounts()

    @property
    def representation(self) -> str:
        return ("named_articulation_with_object_transforms" if self.named_articulation
                else "g1_qpos_with_object_transforms")

    def root_poses_ue_cm(self) -> np.ndarray:
        """Map native XYZ/WXYZ to UE centimetres and XYZW, including handedness."""
        q = self.clip.qpos
        return np.column_stack((q[:, :3] * [100., -100., 100.],
                                q[:, [4, 5, 6, 3]] * [-1., 1., -1., 1.]))

    def _package_file(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Replay track escapes package root: {name}")
        return path

    def _load_transforms(self) -> np.ndarray | None:
        name = self.manifest.get("object_transforms_file")
        if self.named_articulation and self.meshes and not name:
            raise ValueError("Named articulation replay with objects requires an object transform track")
        path = self._package_file(name or "g1_transforms.bin")
        if name and not path.is_file():
            raise FileNotFoundError(path)
        if not path.is_file() or not self.meshes:
            return None
        values = np.fromfile(path, dtype="<f4")
        expected = self.frames * len(self.meshes) * 7
        if values.size != expected:
            raise ValueError(
                f"invalid g1_transforms.bin size {values.size}; expected {expected}"
            )
        return values.reshape(self.frames, len(self.meshes), 7).astype(np.float64)

    def _load_camera_mounts(self) -> np.ndarray | None:
        name = self.manifest.get("camera_mounts_file")
        if not name or not self.camera_mount_names:
            return None
        path = self._package_file(str(name))
        if not path.is_file():
            raise FileNotFoundError(path)
        values = np.fromfile(path, dtype="<f4")
        expected = self.frames * len(self.camera_mount_names) * 7
        if values.size != expected:
            raise ValueError(
                f"invalid camera mounts size {values.size}; expected {expected}"
            )
        return values.reshape(self.frames, len(self.camera_mount_names), 7).astype(np.float64)

    @staticmethod
    def _blend_pose(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
        """Blend qpos-style XYZ + WXYZ."""
        value = (1.0 - alpha) * a + alpha * b
        value[3:7] = slerp_wxyz(a[3:7], b[3:7], alpha)
        return value

    @staticmethod
    def _blend_xyzw_pose(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
        """Blend replay-transform XYZ + XYZW."""
        value = (1.0 - alpha) * a + alpha * b
        wxyz = slerp_wxyz(a[[6, 3, 4, 5]], b[[6, 3, 4, 5]], alpha)
        value[3:7] = wxyz[[1, 2, 3, 0]]
        return value

    def sample(self, frame_a: float, frame_b: float | None = None, alpha: float = 0.0) -> dict[str, Any]:
        first = float(np.clip(frame_a, 0.0, self.frames - 1.0))
        second = first if frame_b is None else float(
            np.clip(frame_b, 0.0, self.frames - 1.0)
        )
        blend = float(np.clip(alpha, 0.0, 1.0))
        def sample_qpos(frame: float) -> np.ndarray:
            lower = int(np.floor(frame))
            upper = min(lower + 1, self.frames - 1)
            return self._blend_pose(
                self.clip.qpos[lower], self.clip.qpos[upper], frame - lower,
            )

        def sample_transform(values: np.ndarray, frame: float) -> np.ndarray:
            lower = int(np.floor(frame))
            upper = min(lower + 1, self.frames - 1)
            return self._blend_xyzw_pose(
                values[lower], values[upper], frame - lower,
            )

        qpos_a, qpos_b = sample_qpos(first), sample_qpos(second)
        qpos = self._blend_pose(qpos_a, qpos_b, blend)
        # Joint angles are Euclidean and should not be normalized with the quaternion.
        qpos[7:] = ((1.0 - blend) * qpos_a[7:]
                    + blend * qpos_b[7:])
        object_poses: list[dict[str, Any]] = []
        target_poses: list[list[float]] = []
        if self.transforms is not None:
            transforms_a = np.stack([
                sample_transform(self.transforms[:, index], first)
                for index in range(len(self.meshes))
            ])
            transforms_b = np.stack([
                sample_transform(self.transforms[:, index], second)
                for index in range(len(self.meshes))
            ])
            transforms = np.stack([
                self._blend_xyzw_pose(a, b, blend)
                for a, b in zip(transforms_a, transforms_b)
            ])
            for index in range(len(self.meshes)):
                target_poses.append(transforms[index].tolist())
            for index in self.object_indices:
                pose = transforms[index]
                role = str(self.meshes[index].get("role", f"object_{index}"))
                object_poses.append({"role": role, "pose": pose.tolist()})
        mounts: dict[str, list[float]] = {}
        if self.camera_mounts is not None:
            for index, name in enumerate(self.camera_mount_names):
                mount_a = sample_transform(self.camera_mounts[:, index], first)
                mount_b = sample_transform(self.camera_mounts[:, index], second)
                mounts[name] = self._blend_xyzw_pose(
                    mount_a, mount_b, blend,
                ).tolist()
        return {
            "sample_a": first,
            "sample_b": second,
            "blend_alpha": blend,
            "qpos": qpos.tolist(),
            "target_poses": target_poses,
            "object_poses": object_poses,
            "camera_mounts": mounts,
        }




def blend_pose_xyzw(a,b,alpha):
    result=(1-alpha)*np.asarray(a,dtype=float)+alpha*np.asarray(b,dtype=float)
    q=slerp_wxyz(np.asarray(a)[[6,3,4,5]],np.asarray(b)[[6,3,4,5]],alpha)
    result[3:]=q[[1,2,3,0]]
    return result


class SourceMeshReplay:
    """Human-only packages use human_replay.json; legacy paired caches remain readable."""
    def __init__(self,path):
        path=Path(path).expanduser().resolve()
        if path.is_dir():
            path=next((path/name for name in ('human_replay.json','g1_replay.json') if (path/name).is_file()),path/'human_replay.json')
        self.root=path.parent;self.manifest_path=path
        self.manifest=json.loads(path.read_text(encoding='utf-8'))
        m=self.manifest;self.frames=int(m['frames']);self.fps=float(m['fps'])
        self.vertices=int(m['source_vertices'])
        if self.frames<2 or self.vertices<3 or not np.isfinite(self.fps) or self.fps<=0:
            raise ValueError('Invalid human replay dimensions')
        self.faces=np.asarray(m['source_triangles'],dtype=np.int32).reshape(-1,3)
        if not len(self.faces) or self.faces.min()<0 or self.faces.max()>=self.vertices:
            raise ValueError('Invalid human mesh topology')
        self.source=self._array(m.get('source_vertices_file','source_vertices.bin'),(self.frames,self.vertices,3))
        self.meshes=tuple(m.get('target_meshes',()))
        self.object_indices=replay_object_indices(m)
        self.transforms=self._array(m.get('object_transforms_file','g1_transforms.bin'),
                                    (self.frames,len(self.meshes),7)) if self.meshes else None
        self.camera_mount_names=tuple(m.get('camera_mounts',()))
        self.camera_mounts=self._array(m['camera_mounts_file'],(self.frames,len(self.camera_mount_names),7)) if self.camera_mount_names else None
        # No articulation file or 36-dimensional robot trajectory is read here.

    def _array(self,name,shape):
        file=(self.root/name).resolve()
        if not file.is_relative_to(self.root):raise ValueError('Human replay input escapes package root')
        if not file.is_file() or file.stat().st_size!=int(np.prod(shape))*4:
            raise ValueError('Invalid human replay binary: '+str(file))
        data=np.memmap(file,dtype='<f4',mode='r',shape=shape)
        if not np.isfinite(data).all():raise ValueError('Nonfinite human replay data: '+str(file))
        return data

    def _sample_track(self,values,frame):
        frame=float(np.clip(frame,0,self.frames-1));lo=int(frame);hi=min(lo+1,self.frames-1)
        return blend_pose_xyzw(values[lo],values[hi],frame-lo)

    def sample(self,frame_a,frame_b=None,alpha=0.):
        if not np.isfinite([frame_a,frame_a if frame_b is None else frame_b,alpha]).all() or not 0<=alpha<=1:
            raise ValueError('Invalid human replay sample/blend')
        frame_b=frame_a if frame_b is None else frame_b
        transforms=[blend_pose_xyzw(self._sample_track(self.transforms[:,i],frame_a),
                    self._sample_track(self.transforms[:,i],frame_b),alpha).tolist() for i in range(len(self.meshes))]
        mounts={name:blend_pose_xyzw(self._sample_track(self.camera_mounts[:,i],frame_a),
                    self._sample_track(self.camera_mounts[:,i],frame_b),alpha).tolist() for i,name in enumerate(self.camera_mount_names)}
        return {'sample_a':float(frame_a),'sample_b':float(frame_b),'blend_alpha':float(alpha),
                'target_poses':transforms,'camera_mounts':mounts,
                'object_poses':[{'role':self.meshes[i].get('role',f'object_{i}'),'pose':transforms[i]} for i in self.object_indices]}

    def close(self):
        """Release read-only mappings, including Windows file locks, after playback."""
        for name in ('source', 'transforms', 'camera_mounts'):
            values = getattr(self, name, None)
            if isinstance(values, np.memmap):
                values._mmap.close()
            setattr(self, name, None)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()
