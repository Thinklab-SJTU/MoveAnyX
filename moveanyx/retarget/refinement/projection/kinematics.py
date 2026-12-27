"""Kinematic trees shared by the initializer and the contact projector."""

from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(values):
    return " ".join(map(str, values))


def body_tree(robot):
    """Bake the declared finger rest into the URDF, including mimic joints."""
    tree = ET.parse(robot.path).getroot()
    settings = robot.profile.data.get("body_solver", {})
    locked = {}
    if settings.get("lock_fingers"):
        rest = settings.get("finger_rest_angles", {})
        fingers = robot.profile.data["joint_groups"]["fingers"]
        if not set(rest).issubset(fingers):
            raise ValueError("Only independent finger joints can have body-stage rest angles")
        for name in fingers:
            i = robot.joint_index[name]
            value = float(rest.get(name, 0))
            if not np.isfinite(value) or not robot.lower[i] <= value <= robot.upper[i]:
                raise ValueError(f"Invalid finger rest for {name}")
            locked[name] = value

    for node in tree.findall("joint"):
        name = node.get("name")
        if name not in robot.expressions:
            continue
        i, factor, offset = robot.expressions[name]
        driver = robot.joint_names[i]
        if driver not in locked:
            continue
        value = locked[driver] * factor + offset
        joint = robot.joints[name]
        if value:
            origin = node.find("origin")
            if origin is None:
                origin = ET.SubElement(node, "origin")
            xyz, rotation = joint.xyz, joint.rotation
            if joint.kind == "prismatic":
                xyz = xyz + rotation @ (joint.axis * value)
            else:
                rotation = rotation @ Rotation.from_rotvec(joint.axis * value).as_matrix()
            origin.set("xyz", _vector(xyz))
            origin.set("rpy", _vector(Rotation.from_matrix(rotation).as_euler("xyz")))
        node.set("type", "fixed")
        for child in list(node):
            if child.tag in ("axis", "limit", "mimic", "dynamics"):
                node.remove(child)
    for link in tree.findall("link"):
        for child in list(link):
            if child.tag in ("visual", "collision"):
                link.remove(child)
    return tree, locked


def floating_model(robot, path, frames):
    """Convert the physical skeleton to a floating-base MuJoCo model for GMR."""
    import mujoco

    tree, locked = body_tree(robot)
    extension = tree.find("mujoco")
    if extension is None:
        extension = ET.SubElement(tree, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    compiler.set("fusestatic", "false")
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    mujoco.mj_saveLastXML(str(path), model)
    converted = ET.parse(path)
    world = converted.find("worldbody")
    bodies = {b.get("name"): b for b in world.iter("body")}
    ET.SubElement(bodies[robot.root_link], "freejoint", name="root_free")
    for item in frames:
        parent = bodies[item["parent"]]
        frame = ET.SubElement(parent, "body", name=item["name"], pos=_vector(item["xyz"]))
        if "rpy" in item:
            quat = Rotation.from_euler("xyz", item["rpy"]).as_quat()
            frame.set("quat", _vector(np.roll(quat, 1)))
        bodies[item["name"]] = frame
    converted.write(path, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(path))
    if model.nq != 7 + len(robot.joint_names) - len(locked):
        raise ValueError("MuJoCo and the profile disagree on the number of physical joints")
    return model, locked


def contact_tree(robot, positions, rotations, path):
    """Expose offset contact points as fixed links for the Pinocchio projector."""
    tree, locked = body_tree(robot)
    # Pinocchio looks up frames by name. Rename only colliding fixed joints.
    used = set(robot.links) | set(robot.joints)
    for joint in tree.findall("joint"):
        name = joint.get("name")
        if name not in robot.links:
            continue
        if joint.get("type") != "fixed":
            raise ValueError(f"Moving joint and link share the name {name}")
        alias = name + "_fixed"
        while alias in used:
            alias += "_"
        used.add(alias)
        joint.set("name", alias)

    names, hands = list(robot.names), []
    for side in ("left", "right"):
        role = robot.profile.data["contacts"][side]
        link = role["link"]
        xyz = np.asarray(role.get("xyz", [0, 0, 0]), dtype=float)
        rpy = np.asarray(role.get("rpy", [0, 0, 0]), dtype=float)
        if xyz.any() or rpy.any():
            name = f"wa_{side}_contact"
            if name in used or name + "_fixed" in used:
                raise ValueError(f"Duplicate virtual contact frame {name}")
            joint = ET.SubElement(tree, "joint", name=name + "_fixed", type="fixed")
            ET.SubElement(joint, "parent", link=link)
            ET.SubElement(joint, "child", link=name)
            ET.SubElement(joint, "origin", xyz=_vector(xyz), rpy=_vector(rpy))
            ET.SubElement(tree, "link", name=name)
            i = robot.link_index[link]
            p = positions[:, i] + np.einsum("tij,j->ti", rotations[:, i], xyz)
            r = rotations[:, i] @ Rotation.from_euler("xyz", rpy).as_matrix()
            positions = np.concatenate((positions, p[:, None]), axis=1)
            rotations = np.concatenate((rotations, r[:, None]), axis=1)
            names.append(name)
            link = name
        hands.append(link)
    ET.ElementTree(tree).write(path, encoding="utf-8")
    return locked, hands, names, positions, rotations
