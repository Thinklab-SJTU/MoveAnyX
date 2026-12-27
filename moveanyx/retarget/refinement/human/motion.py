"""Body and arm reconstruction. No task identities, cached poses or annotations."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ...support_posture import SIDES, exp, fit_support, log, mat, mv, norm, tr
from .arm_fit import F, Mesh, dot, plan, ramp, skin_cloud, smooth, turn, unit


def blend(a, b, t):
    return a + (b - a) * t[..., None]


def aligned(a, b, t):
    # Unwrap within each fade. Select the branch at the highest interpolation
    # speed, since full weight or zero weight is invariant to a complete turn.
    angle = log(b @ tr(a))
    if np.any(norm(np.diff(angle, axis=0)) > np.pi):
        for lo, hi in np.flatnonzero(np.diff(np.r_[0, (t > 0) & (t < 1), 0])).reshape(
            -1, 2
        ):
            mid = lo + np.argmin(abs(t[lo:hi] - 0.5))
            for direction in (-1, 1):
                for i in range(
                    mid + direction, lo - 1 if direction < 0 else hi, direction
                ):
                    v = angle[i]
                    v += (
                        2
                        * np.pi
                        * unit(v)
                        * np.rint(dot(angle[i - direction] - v, unit(v)) / (2 * np.pi))
                    )
    return exp(angle * t[..., None]) @ a


def lean(data, arms, P, R):
    # Rotate the spine about its anatomical base to share long reaches.
    root = data.names.index("spine1")
    center = data.p[:, root]
    rotation = np.broadcast_to(np.eye(3), (len(center), 3, 3)).copy()
    for _ in range(4):
        dv = np.zeros_like(center)
        for d in arms:
            if not d.holds:
                continue
            A = center + mv(rotation, d.p[:, d.a] - center)
            length = norm(d.p[:, d.b] - d.p[:, d.a]) + norm(d.p[:, d.w] - d.p[:, d.b])
            ray = d.goals - A
            swing = np.cross(A - center, unit(ray))
            delta = np.maximum(0.0, norm(ray) - length + 0.004)
            dv += swing * (delta * d.alpha / (dot(swing, swing) + 0.025))[:, None]
        update = smooth(log(exp(dv * 0.56) @ rotation), 2.4)
        rotation = exp(
            update * np.minimum(1.0, 0.54 / np.maximum(norm(update), 1e-9))[:, None]
        )
    mask = [root]
    for i, j in enumerate(data.parents):
        if j in mask:
            mask.append(i)
    P[:, mask] = center[:, None] + mv(
        rotation[:, None], data.p[:, mask] - center[:, None]
    )
    R[:, mask] = rotation[:, None] @ data.r[:, mask]
    return float(np.rad2deg(norm(log(rotation))).max())


def chain(d, P, R, clearance=None):
    """Solve clavicle, elbow pole and wrist while preserving measured bone lengths."""
    C, A, B, W = [P[:, i].copy() for i in (d.c, d.a, d.b, d.w)]
    rest = R[:, d.w].copy()
    l1, l2 = norm(B - A), norm(W - B)
    a = d.alpha
    target = blend(W, d.goals, a)
    if clearance is not None:
        target += clearance
    ray = target - C
    L = norm(ray)
    length = norm(A - C)
    desired = l1 + l2 - 0.006
    angle = turn(A - C, ray)
    cap = np.arccos(
        np.clip((L * L + length**2 - desired**2) / (2.0 * L * length).clip(1e-9), -1, 1)
    )
    correction = np.maximum(0.0, norm(angle) - cap)
    vector = smooth(unit(angle) * correction[:, None], 1.8)
    rotvec = vector * np.minimum(1.0, 0.68 / np.maximum(norm(vector), 1e-9))[:, None]
    shoulder = C + mv(exp(rotvec), A - C)
    axis = unit(target - shoulder)
    dist = norm(target - shoulder)
    distance = np.maximum(abs(l1 - l2) + 0.002, np.minimum(dist, l1 + l2 - 0.0025 * a))
    wrist = shoulder + distance[:, None] * axis
    along = (distance**2 + l1**2 - l2**2) / (2.0 * distance)
    radius = np.sqrt(np.maximum(0.0, l1 * l1 - along * along))

    def project(v, u):
        return v - u * dot(v, u)[:, None]

    # Keep the same side of the source bend plane. An almost straight elbow
    # contributes little axis information. Stabilize it with lateral anatomy.
    pole = mv(exp(turn(W - A, axis)), project(B - A, unit(W - A)))
    outward = unit(A - C)
    down = mv(tr(d.object_rotation), np.array([0.0, 0.0, -1.0]))
    preference = project(outward + 0.66 * down, axis)
    pole = mv(tr(d.object_rotation), smooth(mv(d.object_rotation, pole), 3.0))
    orient = aligned(rest, d.orient, a)
    heading = unit(mv(orient, np.asarray([d.holds[i].shape.heading for i in d.which])))
    hinge = unit(project(pole + 0.022 * preference, axis))
    # Adjust swivel only where the distal hand direction conflicts with
    # the forearm. Limit this adjustment so the elbow cannot flip.
    align = -project(heading, axis)
    phi = np.arctan2(dot(np.cross(hinge, align), axis), dot(hinge, align))
    limit = (
        l2 * np.cos(np.radians(67.0)) - (distance - along) * dot(axis, heading)
    ) / (radius * norm(align)).clip(1e-8)
    swivel = np.sign(phi) * np.maximum(0.0, abs(phi) - np.arccos(np.clip(limit, -1, 1)))
    hinge = mv(exp(axis * (smooth(swivel.clip(-0.84, 0.84), 3.5) * a)[:, None]), hinge)
    hinge = unit(
        project(
            mv(tr(d.object_rotation), smooth(mv(d.object_rotation, hinge), 1.85)), axis
        )
    )
    old = unit(project(mv(exp(turn(W - A, axis)), B - A), axis))
    bend = unit(blend(old, hinge, a))
    bend = unit(
        project(
            mv(tr(d.object_rotation), smooth(mv(d.object_rotation, bend), 1.8)), axis
        )
    )
    elbow = shoulder + along[:, None] * axis + radius[:, None] * bend
    for j, v, v2 in (
        (d.c, A - C, shoulder - C),
        (d.a, B - A, elbow - shoulder),
        (d.b, W - B, wrist - elbow),
    ):
        R[:, j] = exp(turn(v, v2)) @ R[:, j]
    P[:, d.a], P[:, d.b], P[:, d.w] = shoulder, elbow, wrist
    # Transfer palm roll around the forearm axis while preserving hinge points.
    y = unit(wrist - elbow)
    twist = dot(log(orient @ tr(R[:, d.b])), y)
    R[:, d.b] = exp(y * (smooth(twist.clip(-1.45, 1.45), 3.0) * a)[:, None]) @ R[:, d.b]
    R[:, d.w] = orient
    selected = np.asarray([d.holds[j].shape.frame for j in d.which])
    for i in d.fingers:
        j = d.parents[i]
        local = mv(tr(d.r[:, j]), d.p[:, i] - d.p[:, j])
        relative = tr(d.r[:, j]) @ d.r[:, i]
        P[:, i] = P[:, j] + mv(R[:, j], local)
        R[:, i] = R[:, j] @ aligned(relative, relative[selected], a)
    return dict(
        active=int(d.active.sum()),
        holds=[[e.start, e.stop] for e in d.holds],
        reach_miss_mm=float((norm(wrist - target)[d.active] * 1000).max()),
        bend_peak_deg=float(
            np.degrees(
                np.arccos(dot(unit(elbow - shoulder), unit(wrist - elbow)).clip(-1, 1))
            ).max()
        ),
        wrist_fold_deg=float(
            np.degrees(np.arccos(dot(unit(wrist - elbow), heading).clip(-1, 1)))[
                d.active
            ].max()
        ),
        anchors_m=[(e.q * F).tolist() for e in d.holds],
        anchor_shift_mm=[1000 * float(norm(e.q - e.anchor)) for e in d.holds],
    )


def avoid(d, P, R):
    # Inactive approach and release often cross a resized object. Estimate
    # the moving separating plane between the hand skin and the object.
    idx = np.flatnonzero(~d.active)
    shift = np.zeros_like(d.goals)
    if len(idx) == 0:
        return shift
    h = d.skin
    i, j = np.nonzero(h.weights)
    keys = h.map[h.ids[i, j]]
    local = h.local[i, j] * F * d.world[0, keys, 7:10]
    weights = h.weights[i, j, None]
    # Global support in sampled directions, including principal box axes.
    normals = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    normals = unit(normals[norm(normals) > 0])
    if not d.mesh.box:
        nh = d.mesh.hull.equations[:, :3]
        normals = np.r_[normals, nh[:: max(1, len(nh) // 48)]]
    bound = np.max(d.mesh.v @ normals.T, axis=0)
    for batch in np.array_split(idx, int(np.ceil(len(idx) / 32))):
        dots = (P[batch][:, keys] + mv(R[batch][:, keys], local)) * weights
        x = np.add.reduceat(dots, np.searchsorted(i, np.arange(len(h.ids))), axis=1)
        gap = (x @ normals.T).min(1) - bound
        # Favor the previous surface normal near contact.
        # Coherent separating direction across adjacent frames avoids entering
        # the opposite side of a thin object at a normal switch.
        best = np.argmax(
            smooth(gap, 1.8) + 0.035 * (d.normal[batch] @ normals.T), axis=1
        )
        excess = np.clip(0.009 - gap[np.arange(len(batch)), best], 0, 0.107)
        excess[gap.max(1) > 0.009] = 0.0
        shift[batch] = normals[best] * excess[:, None]
    shift = (
        mv(tr(d.object_rotation), smooth(mv(d.object_rotation, shift), 1.4))
        * ramp(d.age / 4.0)[:, None]
    )
    return shift


def verify(d, w):
    gaps = []
    for e in d.holds:
        ix = slice(e.start, e.stop)
        x = skin_cloud(d.skin, w[ix], np.array([e.index]))[:, 0]
        local = mv(tr(d.object_rotation[ix]), x - d.o[ix])
        dist = d.mesh.closest(local)[0]
        gaps.extend(dist * 1e3)
    return dict(
        witness_gap_mm=np.percentile(gaps, [50, 95, 100]).tolist(),
        witness_near5=int((np.asarray(gaps) <= 5.0).sum()),
    )


def apply(z, s, flags, points, scale, skins, parent, sole):
    """Fit the arms in the prop frame, restore world transforms and fit both legs."""
    w = z["world"]
    obj = z["objects"]
    object_rotation, o = mat(obj[:, 3:7]), obj[:, :3] * 0.01
    p = (w[:, :, :3] * 0.01 - o[:, None]) @ object_rotation
    r = tr(object_rotation[:, None]) @ mat(w[:, :, 3:7])
    mesh = Mesh(s["object_vertices"] * F * scale, s["object_faces"])
    data = SimpleNamespace(
        names=z["names"].tolist(),
        parents=parent,
        p=p,
        r=r,
        object_rotation=object_rotation,
        o=o,
        mesh=mesh,
        world=w,
    )
    arms = [
        plan(data, n, skins[j], flags[:, j], points[:, j] * scale * F)
        for j, n in enumerate(SIDES)
    ]
    P, R = p.copy(), r.copy()
    tilt = lean(data, arms, P, R)
    report = {}
    for d in arms:
        if not d.holds:
            report[d.side] = dict(active=0)
            continue
        rest = [d.c, d.a, d.b, d.w, *d.fingers]
        p0 = P[:, rest].copy()
        r0 = R[:, rest].copy()
        report[d.side] = chain(d, P, R)
        clearance = np.zeros_like(d.goals)
        for _ in range(3):
            update = avoid(d, P, R)
            if norm(update).max() < 0.002:
                break
            clearance += update
            clearance *= np.minimum(1.0, 0.155 / np.maximum(norm(clearance), 1e-9))[
                :, None
            ]
            P[:, rest] = p0
            R[:, rest] = r0
            report[d.side] = chain(d, P, R, clearance)
        report[d.side]["release_adjust_mm"] = float(norm(clearance).max() * 1000.0)
    out = w.copy()
    mask = list(range(data.names.index("spine1"), len(data.names)))
    out[:, mask, :3] = (mv(object_rotation[:, None], P[:, mask]) + o[:, None]) * 100.0
    quat = (
        Rotation.from_matrix((object_rotation[:, None] @ R[:, mask]).reshape(-1, 3, 3))
        .as_quat()
        .reshape(len(w), len(mask), 4)
    )
    quat[1:] *= np.cumprod(
        np.where(dot(quat[1:], quat[:-1]) < 0.0, -1.0, 1.0)[:, :, None], 0
    )
    quat *= np.where(dot(quat[0], w[0, mask, 3:7]) < 0.0, -1.0, 1.0)[:, None]
    out[:, mask, 3:7] = quat
    solved, support = fit_support(dict(z, world=out), s, sole, scale)
    for d in arms:
        if d.holds:
            report[d.side].update(verify(d, solved["world"]))
    return solved, dict(arms=report, spine_change_deg=tilt, support=support)
