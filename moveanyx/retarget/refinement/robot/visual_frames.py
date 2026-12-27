"""Rigid URDF visual bases from the native zero-state skin binding.

The body hinge calibration is authoritative for driven body joints. Fixed
attachments and native hand links use the same zero-state recursion on every
skeleton. This module never infers bases from a particular replay posture.
"""

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(node, name):
    raw = node.get(name, "0 0 0") if node is not None else "0 0 0"
    return np.asarray(raw.split(), float).reshape(3)


def complete(packet, model, binding_path, urdf_path):
    """Return a new calibration. All mesh vertices stay in physical metres."""
    bones = json.loads(Path(binding_path).read_bytes())["skin_bones"]
    names = [b["name"] for b in bones]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate name in skin skeleton")
    np.testing.assert_array_equal(packet["names"], names)
    np.testing.assert_array_equal(model["names"], names)
    np.testing.assert_array_equal(packet["parents"], [b["parent"] for b in bones])
    scale = np.array([b["scale"] for b in bones], float)
    if np.any(scale <= 0.0) or not np.isfinite(scale).all():
        raise ValueError("Unexpected reflection or invalid scale in skin")
    # The import scale belongs to the skin's local vertex coordinates.
    # A second multiplication on already metric URDF geometry is incorrect.
    np.testing.assert_allclose(
        packet["world"][..., 7:10],
        np.broadcast_to(scale, packet["world"][..., 7:10].shape),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    rot = Rotation.from_quat([b["rotation_xyzw"] for b in bones]).as_matrix()
    pos = 0.01 * np.array([b["position_cm"] for b in bones], float)
    xml = ElementTree.parse(urdf_path)
    links = {link.get("name"): link for link in xml.findall("link")}
    joints = {j.find("child").get("link"): j for j in xml.findall("joint")}
    if len(joints) != len(xml.findall("joint")):
        raise ValueError("More than one parent in kinematic tree")
    required = {n for n, link in links.items() if link.findall("visual")}
    if not required.issubset(names):
        raise ValueError(f"Untracked visual links: {required.difference(names)}")
    native = dict(zip(model["frame_keys"], model["frames"], strict=True))
    driven = set(model["index"])
    basis = {}
    for i, name in enumerate(names):
        if name not in links:
            # Pure import nodes have no physical link or collision geometry.
            continue
        if i in driven or name not in joints:
            basis[name] = native[name]
            continue
        joint = joints[name]
        parent = joint.find("parent").get("link")
        j = int(bones[i]["parent"])
        if j < 0 or j >= i or names[j] != parent:
            raise ValueError(f"Native and URDF parents disagree for {name}")
        origin = joint.find("origin")
        parent_axes = rot[j] @ basis[parent]
        delta = pos[i] - pos[j] - parent_axes @ _vector(origin, "xyz")
        if np.linalg.norm(delta) > 2.0e-6:
            raise ValueError(f"Physical bind offset mismatch at {name}: {delta}")
        r0 = Rotation.from_euler("xyz", _vector(origin, "rpy")).as_matrix()
        # rot[i] @ basis[name] maps metric URDF vectors into native world axes.
        candidate = rot[i].T @ parent_axes @ r0
        if name in native and np.max(np.abs(candidate - native[name])) < 1.0e-10:
            candidate = native[name]
        basis[name] = candidate
    frames = np.stack(list(basis.values()))
    np.testing.assert_allclose(np.linalg.det(frames), -1.0, atol=1.0e-7)
    np.testing.assert_allclose(
        frames @ frames.swapaxes(1, 2), np.broadcast_to(np.eye(3), frames.shape), atol=1.0e-7
    )
    return dict(
        model,
        frame_keys=np.asarray(list(basis)),
        frames=frames,
        visual_indices=np.array([i for i, n in enumerate(names) if n in required]),
        bind_scale=scale,
    )


def collision_basis(names, model, visuals, world):
    """Return transforms indexed by bone, with no usable basis for import nodes.

    Pass the physical visuals before appending any tracked scene objects.
    """
    np.testing.assert_array_equal(names, model["names"])
    np.testing.assert_array_equal(sorted(visuals), model["visual_indices"])
    np.testing.assert_allclose(
        world[..., 7:10],
        np.broadcast_to(model["bind_scale"], world[..., 7:10].shape),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    axes = dict(zip(model["frame_keys"], model["frames"], strict=True))
    result = np.full((len(names), 3, 3), np.nan)
    for i in visuals:
        result[i] = axes[names[i]]
    return result
