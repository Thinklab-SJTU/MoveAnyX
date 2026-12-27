"""Find a material support on the unscaled source mesh as the object starts moving.

All coordinates are right-handed metres. The functions deliberately return
finite proposals for both hands. A hand with no flags is a geometric proposal
only; callers must still gate every constraint with that hand's flags.
"""

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


def _motion(time, translation, rotation, vertices):
    """RMS speed of the mesh, including rotation about an offset origin."""
    if len(time) == 1:
        return np.zeros(1)
    centre = vertices.mean(0)
    relative = vertices - centre
    covariance = relative.T @ relative / len(relative)
    x = translation + rotation @ centre
    # Smooth the displacement vectors before taking their magnitude. Measuring
    # speed first would turn zero-mean acquisition noise into positive motion.
    dt = np.diff(time)

    def velocity(a):
        v = np.diff(a, axis=0) / dt.reshape((-1,) + (1,) * (a.ndim - 1))
        return gaussian_filter1d(v, 0.045 / np.median(dt), axis=0, mode="nearest")

    v = velocity(x)
    w = velocity(rotation)
    speed = np.sqrt(np.maximum(0, (v * v).sum(1) + ((w @ covariance) * w).sum((1, 2))))
    return np.r_[speed, speed[-1]]


def _initial(time, speed, flags):
    # An isolated sample cannot mark the beginning of a sustained contact.
    dt = np.median(np.diff(time)) if len(time) > 1 else 1.0
    active = (
        gaussian_filter1d(flags.astype(float), 0.055 / dt, mode="nearest")
        if flags.any()
        else np.ones(len(time))
    )
    plausible = active >= 0.4
    if not plausible.any():
        plausible = flags
    level = np.clip(0.18 * np.percentile(speed[plausible], 90), 0.035, 0.105)
    # Admit a short lead-in before a thresholded contact. A shift in the
    # flags then need not change a well-defined object motion onset.
    near = np.interp(time + 0.13, time, active) > 0.4
    moving = np.flatnonzero((speed >= level) & (plausible | near))
    start = moving[0] if len(moving) else np.flatnonzero(plausible)[0]
    return start, active


def _proposals(x, d, t, active, count):
    # Normalise each frame separately. Several phalanges almost equally close
    # to the mesh should share that frame's vote, including at mesh edges.
    gap = d.min(1)
    votes = np.exp(-(d - gap[:, None]) / 0.00035)
    votes /= votes.sum(1, keepdims=True)
    # Let contact settle briefly before measuring the support. A hand can
    # change from the leading fingertip to a neighbouring finger on arrival.
    support = (
        np.exp(-0.5 * ((t - 0.13) / 0.075) ** 2) * (0.5 + 0.5 * active) / (1 + (gap / 0.035) ** 2)
    )
    votes = (votes * support[:, None]).ravel()
    pts = x.reshape(-1, 3)
    # Keep the support on a genuine observed triangle. Averaging points on
    # the two faces of a thin rim can move a grasp inside the object.
    keep = votes > votes.max() * 1e-5
    pts, votes = pts[keep], votes[keep]
    distances = cdist(pts, pts)
    loss = np.minimum(distances, 0.045)
    selected = [int(np.argmin(loss @ votes))]
    # Further choices cover the remaining competing clusters. The first
    # proposal is independent of the requested number of alternatives.
    best = loss[selected[0]]
    while len(selected) < count:
        improvement = np.maximum(0, best - loss) @ votes
        separation = cdist(pts, pts[selected]).min(1)
        eligible = separation >= 0.012
        if eligible.any():
            improvement[~eligible] = -1.0
        else:
            if len(selected) >= len(pts):
                selected.extend([selected[0]] * (count - len(selected)))
                break
            improvement[selected] = -1.0
        nxt = int(np.argmax(improvement))
        selected.append(nxt)
        best = np.minimum(best, loss[nxt])
    return pts[selected]


def infer_multi(source, flags, count=3):
    """Return (left/right, ranked support, xyz), with no physical rescaling."""
    time = np.asarray(source["time_seconds"], dtype=float)
    n = len(time)
    flags = np.asarray(flags, dtype=bool)
    if n == 0 or not np.all(np.diff(time) > 0) or flags.shape != (n, 2) or not 1 <= count <= 15:
        raise ValueError("Expected increasing times, two contact masks and 1–15 supports")
    names = list(source["joint_names"])
    pos = np.asarray(source["positions"], dtype=float)
    o = np.asarray(source["object_pos"], dtype=float)
    r = Rotation.from_quat(source["object_quat_xyzw"]).as_matrix()
    v = np.ascontiguousarray(source["object_vertices"], dtype=float)
    f = np.ascontiguousarray(source["object_faces"], dtype=np.int64).reshape(-1, 3)
    if not len(v) or not len(f) or f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid triangle mesh")
    tree = igl.AABB()
    tree.init(v, f)
    speed = _motion(time, o, r, v)
    out = []
    for j, side in enumerate(("Left", "Right")):
        start, active = _initial(time, speed, flags[:, j])
        t = time - time[start]
        window = (t >= -0.2) & (t <= 0.55)
        indices = [
            names.index(f"{side}Hand{finger}{joint}")
            for finger in ("Index", "Middle", "Pinky", "Ring", "Thumb")
            for joint in (1, 2, 3)
        ]
        local = (pos[window][:, indices] - o[window, None]) @ r[window]
        if not np.isfinite(local).all():
            raise ValueError("Non-finite hand trajectory")
        dd, _, q = tree.squared_distance(v, f, np.ascontiguousarray(local.reshape(-1, 3)))
        d = np.sqrt(np.maximum(dd, 0)).reshape(-1, len(indices))
        # On a moving start, the prop can already travel before the hand has
        # approached it. Ignore the airborne trajectory preceding near contact.
        tau = t[window]
        close = np.flatnonzero((d.min(1) < 0.035) & (tau >= 0))
        arrival = tau[close[0]] if len(close) else 0.0
        out.append(_proposals(q.reshape(local.shape), d, tau - arrival, active[window], count))
    return np.stack(out)


def at_handoff(source, flags):
    """Reconstruct hand support as the prepared action enters its main phase.

    All inputs are observations of the source, before adaptation. A free
    hand never becomes active because of an event boundary. Use the closest
    observed active sample to accommodate anticipatory or delayed grasps.
    Other observations determine secondary, optional support patches.
    """
    points = infer_multi(source, flags, count=3)
    time = source["time_seconds"]
    start = source["phase_boundaries"][1]
    names = list(source["joint_names"])
    mesh = igl.AABB()
    v = np.ascontiguousarray(source["object_vertices"], dtype=float)
    f = np.ascontiguousarray(source["object_faces"], dtype=np.int64).reshape(-1, 3)
    mesh.init(v, f)
    for j, side in enumerate(("Left", "Right")):
        active = np.flatnonzero(flags[:, j])
        if not len(active):
            continue
        i = active[np.argmin(np.abs(time[active] - start))]
        r = Rotation.from_quat(source["object_quat_xyzw"][i]).as_matrix()
        fingers = [
            names.index(f"{side}Hand{finger}{segment}")
            for finger in ("Index", "Middle", "Pinky", "Ring", "Thumb")
            for segment in (1, 2, 3)
        ]
        x = (source["positions"][i, fingers] - source["object_pos"][i]) @ r
        d, _, q = mesh.squared_distance(v, f, np.ascontiguousarray(x, dtype=float))
        # Contact only with a real point on the triangle mesh, including
        # the ends of thin open surfaces and edges of convex shapes.
        p = q[np.argmin(d)]
        points[j, 1:] = points[j, :2].copy()
        points[j, 0] = p
    return points
