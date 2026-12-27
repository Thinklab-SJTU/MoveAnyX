"""Measure UE vault contact surfaces without altering the input animation or solver."""
import numpy as np
from scipy.spatial.transform import Rotation

from assemble_vault_catalog import quaternion, target_action


def support_rig(rig, parents):
    """Bind native arm IK from the torso branch, keeping the gait rig intact.

    A multi-axis shoulder can have long segments between axes. Anchoring
    two-bone IK at its terminal link discards the proximal part of the arm.
    Use the common torso and follow each arm to its first independent link.
    """
    catalog = dict(rig["catalog"])
    for side in ("left", "right"):
        chain = catalog[side]
        branch = []
        cursor = parents[chain["elbow"]]
        while cursor != rig["torso"]:
            if cursor in branch or cursor not in parents:
                raise ValueError("Elbow is not on a valid torso branch")
            branch.append(cursor)
            cursor = parents[cursor]
        if chain["shoulder"] not in branch:
            raise ValueError("Shoulder is not between torso and elbow")
        catalog[side] = dict(chain, shoulder=branch[-1])
    if catalog["left"]["shoulder"] == catalog["right"]["shoulder"]:
        raise ValueError("The torso must be the last shared arm ancestor")
    return dict(rig, catalog=catalog)


def support_action(rig, target, event, clip, source):
    binding = support_rig(rig, target["parents"])
    action = target_action(event, target, clip, binding)
    bind_contact_geometry(action, source)
    fit_clearance_arc(action)
    return binding["catalog"], action


def fit_clearance_arc(action, pad_half_width=6., clearance=2.):
    """Keep the recovering knees above the planted support strip.

    Work in native centimetres. Cover each continuous sweep between sample
    times rather than just frames whose centres lie over the support. The
    strip is the convex hull of the two native palm patches in travel space.
    Change both actor travel and all body samples by exactly the same amount.
    Native checks still validate actual dimensions, reach, entry and landing.
    """
    palms = []
    for hand in action["hands"]:
        q = Rotation.from_quat([hand["rotation"][k] for k in "xyzw"])
        patch = q.apply([hand["palmOffset"][k] for k in "xyz"])
        palms.append(hand["wrist"]["y"] + patch[1])
    poses = action["poses"]
    n = len(poses) - 1
    start = min(h["release"] for h in action["hands"]) * n / action["duration"]
    near, far = min(palms) - pad_half_width, max(palms) + pad_half_width
    apex = max(range(n + 1), key=lambda i: poses[i]["travel"]["z"])
    rise = np.zeros(n + 1)
    times = np.arange(n + 1)

    def smooth(x):
        t = np.clip(x, 0., 1.)
        return t*t*(3. - 2.*t)

    for leg in action["legs"]:
        j = int(leg["chain"]["y"])
        radius = action["bodyRadii"][j]
        floor = action["referenceHeight"] + radius + clearance
        for i in range(int(np.ceil(start)), n - 1):
            a, b = (p["body"][j] for p in poses[i:i+2])
            lo, hi = sorted((a["y"], b["y"]))
            if hi < near-radius or lo > far+radius:
                continue
            dy = b["y"] - a["y"]
            bounds = [0., 1.] if abs(dy) < 1.e-8 else np.clip(
                (np.array([near-radius, far+radius]) - a["y"]) / dy, 0., 1.)
            lowest = min(a["z"] + t * (b["z"]-a["z"]) for t in bounds)
            if lowest >= floor or i <= start:
                continue
            # Rise smoothly after the first release, covering both ends of
            # the segment. Ease back before touchdown, without moving feet
            # at the start or changing where the character lands.
            until = max(apex, i + 1)
            window = smooth((times-start)/(i-start))*smooth((n-times)/(n-until))
            rise = np.maximum(rise, (floor-lowest)*window)
    for pose, dz in zip(poses, rise, strict=True):
        pose["travel"]["z"] += float(dz)
        for point in pose["body"]:
            point["z"] += float(dz)
    return rise


def measure_pad(points, wrist, proxy, normal):
    """Use a palm-link surface on the registered contact side, excluding the wrist and fingers.

    All coordinates are in the model's neutral component space, in metres.
    """
    n = normal / np.linalg.norm(normal)
    tangent = proxy-wrist
    tangent -= n * (n @ tangent)
    if np.linalg.norm(tangent) < 1e-5:
        raise ValueError("Palm proxy needs a distal direction")
    tangent /= np.linalg.norm(tangent)
    v = points-wrist
    along = v @ tangent
    region = v[(along >= .04) & (along <= .125) & (abs(v @ np.cross(n,tangent)) <= .035)]
    if not len(region):
        return proxy
    depths = region @ n
    depth = max((proxy-wrist) @ n, np.percentile(depths, 98))
    patch = region[depths >= depth-.004]
    if not len(patch):
        return proxy
    center = np.median(patch, axis=0)
    return wrist + center + (depth - center @ n) * n


def bind_contact_geometry(action, source):
    """Transfer source hand headings and cover both ends of the native shin sweep."""
    for side, hand in zip(("left", "right"), action["hands"], strict=True):
        source_frame = round(.5 * (hand["plant"]+hand["release"]) / action["duration"]
                             * (len(source["pelvis"])-1))
        wrist, middle = (np.array(source[side+"_"+role][source_frame][:3]) for role in ("wrist","middle1"))
        # The adapted vault and native action both use Y forward. Resolve the
        # remaining twist around the support normal from the source palm ray.
        desired = middle - wrist
        q = Rotation.from_quat([hand["rotation"][k] for k in "xyzw"])
        current = q.apply([hand["palmOffset"][k] for k in "xyz"])
        if min(np.linalg.norm(desired[:2]), np.linalg.norm(current[:2])) < 1.e-5:
            raise ValueError("Cannot resolve palm tangent")
        angle = np.arctan2(desired[1], desired[0]) - np.arctan2(current[1], current[0])
        hand["rotation"] = quaternion(Rotation.from_euler("z",angle)*q)
    for leg in action["legs"]:
        # The knee-to-ankle cast in CheckVaultSegment has radius 4 cm.
        # Add a conservative support sphere so lowering cannot put its end
        # below the floor even if the foot's own contact patch is shallower.
        ankle = int(leg["chain"]["z"])
        sample = len(action["bodyBones"])
        action["bodyBones"].append(action["bodyBones"][ankle])
        action["bodyRadii"].append(4.3)
        action["soleSamples"].append(sample)
        leg["footSamples"].append(sample)
        for key in action["poses"]:
            key["body"].append(dict(key["body"][ankle]))
    return action
