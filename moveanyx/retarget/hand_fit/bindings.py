"""Adapters for calibrated joint descriptors and UE skin influence arrays."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class HandSkin:
    """One side of a skin. Local coordinates use right-handed metres."""

    map: np.ndarray
    ids: np.ndarray
    weights: np.ndarray
    local: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        if self.ids.ndim != 2 or self.ids.shape != self.weights.shape or not self.ids.size:
            raise ValueError("Expected nonempty, aligned influences and weights")
        if self.local.shape != (*self.ids.shape, 3) or not np.isfinite(self.local).all():
            raise ValueError("Invalid link-local coordinates")
        if np.any(self.weights < 0) or not np.allclose(self.weights.sum(1), 1, atol=2e-6):
            raise ValueError("Invalid skin weights")
        if self.ids.min() < 0 or self.ids.max() >= len(self.map):
            raise ValueError("Invalid skin bone index")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or not self.faces.size:
            raise ValueError("Expected a nonempty triangle index")
        if self.faces.min() < 0 or self.faces.max() >= len(self.ids):
            raise ValueError("Invalid skin triangle index")

    def points(self, frame):
        """Skin all vertices at one UE frame, returning right-handed metres."""
        bones = frame[self.map]
        reflection = np.diag([1., -1., 1.])
        rotations = reflection @ Rotation.from_quat(bones[:, 3:7]).as_matrix() @ reflection
        positions = bones[:, :3] * [.01, -.01, .01]
        scaled = self.local * bones[self.ids, 7:10]
        p = np.einsum("vnij,vnj->vni", rotations[self.ids], scaled)
        return np.sum(self.weights[:, :, None] * (p + positions[self.ids]), axis=1)


def load_skins(binding_file: str | Path, names) -> tuple[HandSkin, HandSkin]:
    """Read a UE binding.json. Resolve relative buffers beside the binding."""
    path = Path(binding_file)
    binding = json.loads(path.read_bytes())
    names = list(names)
    mapping = np.array([names.index(b["name"]) for b in binding["skin_bones"]])

    def read(side):
        fields = binding[side]
        shape = (fields["vertices"], fields["influences_per_vertex"])

        def array(key, dtype):
            return np.fromfile(path.parent / fields[key], dtype)

        return HandSkin(
            mapping,
            array("influence_bones_file", "<i4").reshape(shape),
            array("influence_weights_file", "<f4").reshape(shape),
            array("influence_local_positions_file", "<f4").reshape(*shape, 3) * [.01, -.01, .01],
            array("triangles_file", "<i4").reshape(-1, 3),
        )

    return read("left"), read("right")


def load_coefficients(path: str | Path) -> dict[str, np.ndarray]:
    """Read a single calibrated NPZ. No model selection by name or global cache."""
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _supports(vertices):
    # Retain actual extremal vertices, in the frozen sampler's sorted order.
    i = np.arange(96) + .5
    z = 1 - 2 * i / len(i)
    c = (1 - z * z)**.5
    t = np.pi * (5**.5 - 1) * i
    dirs = np.stack([c * np.cos(t), c * np.sin(t), z], axis=1)
    axes = np.concatenate([np.eye(3), -np.eye(3), dirs])
    return np.unique(vertices[(vertices @ axes.T).argmax(0)], axis=0).astype(np.float32)


def with_skin_supports(model, packet, skins):
    """Return new descriptors with sparse supports from the supplied full skins."""
    result = dict(model)
    for skin in skins:
        indexes = skin.map[skin.ids]
        for b in np.unique(indexes[skin.weights > .5]):
            vertices = skin.local[(indexes == b) & (skin.weights > .5)]
            vertices = vertices * [100., -100., 100.] * packet["world"][0, b, 7:10]
            result[f"v{b}"] = _supports(vertices)
    return result


def from_native_rig(rig, packet, skins):
    """Extract hinge axes, limits, couplings and supports from a calibrated rig.

    Accepts the NativeRobotRig interface. Calibration is done by the caller.
    """
    if not np.array_equal(packet["names"], rig.names):
        raise ValueError("Native rig and pose bone order differ")
    fingers = packet["finger_joint_names"].tolist()
    indexes = [list(rig.joint_names).index(name) for name in fingers]
    limits = np.column_stack((rig.lower, rig.upper))[indexes]
    reflection = np.diag([1., -1., 1.])
    # Angular velocity is an axial vector. Its handedness change includes
    # the determinant of the reflection. Offsets cancel for incremental FK.
    desc = [(rig.bone_ids[i], j, -reflection @ rig.axes[i]) for j, i in enumerate(indexes)]
    for bone, axis, (i, factor, _) in zip(
        rig.mimic_bones, rig.mimic_axes, rig.mimic_expressions, strict=True
    ):
        if i in indexes:
            desc.append((bone, indexes.index(i), (-reflection @ axis) * factor))
    bones, drivers, axes = zip(*sorted(desc, key=lambda row: row[0]))
    model = dict(
        names=packet["names"], joint_names=packet["finger_joint_names"],
        bone=np.asarray(bones), driver=np.asarray(drivers), axis=np.asarray(axes), limits=limits,
    )
    return with_skin_supports(model, packet, skins)
