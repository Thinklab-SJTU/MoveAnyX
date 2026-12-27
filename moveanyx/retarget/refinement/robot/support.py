"""Static unloaded support diagnostics. UE cm, no payload, contact forces or inertia.

Use the full URDF mass table. Project each link's inertial-frame origin to
the current UE pose. The support footprint uses the bound foot hull points
no more than 2 cm above the nominal ground plane. A low or buried vertex
contributes to this geometric proxy and is also counted in a separate
floor diagnostic. No reliable footprint means no static-balance verdict.
"""

from functools import lru_cache
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


def vector(row, key):
    return np.fromstring(row.get(key, "0 0 0"), sep=" ") if row is not None else np.zeros(3)


def inertia(rig, names):
    return _inertia(rig.urdf, names)


@lru_cache(maxsize=8)
def _inertia(path, names):
    tree = ElementTree.parse(path)
    joints = {j.find("child").get("link"): j for j in tree.findall("joint")}
    indices = []
    masses = []
    offsets = []
    for link in tree.findall("link"):
        row = link.find("inertial/mass")
        if row is None or float(row.get("value")) == 0:
            continue
        indices.append(names.index(link.get("name")))
        masses.append(float(row.get("value")))
        offsets.append(vector(link.find("inertial/origin"), "xyz") * 100.0)
    assert len(set(indices)) == len(indices) and min(masses) > 0
    return indices, np.asarray(masses), np.array(offsets), joints


def matrices(q):
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def center_of_mass(rig, z, model):
    names = tuple(z["names"])
    ids, mass, local, joints = inertia(rig, names)
    world = z["world"]
    axes = dict(zip(model["frame_keys"], model["frames"], strict=True))
    rot = matrices(world[..., 3:7])
    cache = {}
    # Some links (fingers and fixed attachments) have no skeletal
    # reference basis in the body descriptor. Derive their physical axes
    # from the parent URDF frame and the synchronized driver, once per link.
    errors = []

    def frame(i):
        if i in cache:
            return cache[i]
        name = names[i]
        if name in axes:
            result = rot[:, i] @ axes[name]
        else:
            j = joints[name]
            parent = names.index(j.find("parent").get("link"))
            origin = j.find("origin")
            base = frame(parent)
            translation = base @ (vector(origin, "xyz") * 100)
            errors.append(
                float(
                    np.max(
                        np.linalg.norm(world[:, parent, :3] + translation - world[:, i, :3], axis=1)
                    )
                )
            )
            result = base @ Rotation.from_euler("xyz", vector(origin, "rpy")).as_matrix()
            if j.get("type") != "fixed":
                assert j.get("type") == "revolute"
                col = list(z["finger_joint_names"]).index(j.get("name"))
                delta = z["finger_angles"][:, col, None] * vector(j.find("axis"), "xyz")
                result = result @ Rotation.from_rotvec(delta).as_matrix()
        cache[i] = result
        return result

    weighted = np.zeros((len(world), 3))
    for i, x, w in zip(ids, local, mass, strict=True):
        weighted += w * (world[:, i, :3] + frame(i) @ x)
    return weighted / mass.sum(), float(mass.sum()), max(errors, default=0.0)


def footprint(z, model):
    values = []
    for side in ("left", "right"):
        (key,) = [k for k in model if k.startswith(side + "_foot@")]
        bone = list(z["names"]).index(key.split("@")[1])
        p = z["world"][:, bone]
        values.append(model[key] @ matrices(p[:, 3:7]).transpose(0, 2, 1) + p[:, None, :3])
    return values


def distance(xy, com):
    """Return signed displacement and half-plane lower bound, both in cm."""
    hull = ConvexHull(xy)
    bound = np.max(hull.equations[:, :-1] @ com + hull.equations[:, -1])
    if bound <= 0:
        return bound, bound
    verts = xy[hull.vertices]
    edge = np.roll(verts, -1, axis=0) - verts
    delta = com - verts
    proj = np.clip((delta * edge).sum(1) / (edge * edge).sum(1), 0, 1)
    exact = np.sqrt(np.square(delta - proj[:, None] * edge).sum(1).min())
    assert exact + 1.0e-6 >= bound
    return exact, bound


def measure(rig, z, model, detail=False):
    com, mass, err = center_of_mass(rig, z, model)
    feet = footprint(z, model)
    floor = np.column_stack([c[:, :, 2].min(1) for c in feet])
    low = floor.min(1)
    n = len(com)
    state = (floor <= 2.0).sum(1)
    margins = np.full(n, np.nan)
    lower = margins.copy()
    for f in np.flatnonzero(state):
        p = np.concatenate([c[f, c[f, :, 2] <= 2.0, :2] for c in feet])
        if len(p) < 3:
            continue
        try:
            margins[f], lower[f] = distance(p, com[f, :2])
        except QhullError:
            continue
    valid = np.isfinite(margins)

    def summarize(selection):
        return dict(
            frames=int(selection.sum()),
            valid=int((selection & valid).sum()),
            outside=int((selection & (margins > 0)).sum()),
            outside_gt5cm=int((selection & (margins > 5)).sum()),
            outside_bound_gt5cm=int((selection & (lower > 5)).sum()),
        )

    result = summarize(np.ones(n, dtype=bool))
    result.update(
        mass_kg=mass,
        missing_mass_kg=0.0,
        max_inferred_link_error_cm=err,
        both_above_1cm=int((low > 1.0).sum()),
        both_above_2cm=int((state == 0).sum()),
        both_above_3cm=int((low > 3.0).sum()),
        insufficient_hull=int((~valid & (state > 0)).sum()),
        below_1cm=int((low < -1.0).sum()),
        single=summarize(state == 1),
        double=summarize(state == 2),
        p95_bound_cm=float(np.nanpercentile(lower, 95)) if valid.any() else None,
        peak_bound_cm=float(np.nanmax(lower)) if valid.any() else None,
        p95_distance_cm=float(np.nanpercentile(margins, 95)) if valid.any() else None,
        peak_distance_cm=float(np.nanmax(margins)) if valid.any() else None,
    )
    assert result["valid"] + result["insufficient_hull"] + result["both_above_2cm"] == n
    if detail:
        return result, dict(com_cm=com, floor_cm=floor, distance_cm=margins, bound_cm=lower)
    return result
