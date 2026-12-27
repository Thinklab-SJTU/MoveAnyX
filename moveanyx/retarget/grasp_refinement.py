"""Optional bimanual lift refinement for articulated replay packets.

The caller owns all files. Use a fresh aligned packet, the native rig fitted to
that packet, two HandSkins, and the metric ObjectSurface on the same clock.
No source ID, benchmark label or cached trajectory enters this pass.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter
from scipy.spatial.transform import Rotation

from .hand_fit import from_native_rig
from .hand_fit._chains import dot, mat, mv, specs, unit
from .hand_fit._guard import convex_depth


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _smooth(x, width):
    return gaussian_filter1d(x, width, axis=0)


def _log(r):
    return Rotation.from_matrix(r).as_rotvec()


def _exp(v):
    return Rotation.from_rotvec(v).as_matrix()


def _ramp(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def _sphere(surface):
    """Reject planar fragments and coarse, merely co-spherical boxes."""
    v = surface.vertices
    if surface.planes is None or len(v) < 32:
        return None
    params, _, rank, _ = np.linalg.lstsq(
        np.column_stack([2*v, np.ones(len(v))]), (v*v).sum(1), rcond=None
    )
    center = params[:3]
    radii = _norm(v-center)
    radius = radii.mean()
    if rank != 4 or radius <= 0 or np.max(abs(radii-radius)) > .012*radius:
        return None
    if np.min(_norm(v[surface.faces].mean(1)-center)) < .95*radius:
        return None
    return center*[100., -100., 100.], radius*100.


class _Envelope:
    """Outer visible shell along the approach, without winding assumptions.

    Rasterize the real triangles once per side in object space (cm). Exposed
    holes stay open except for a narrow, tapered safety margin. This is only
    a proposal field. Final acceptance uses the original mesh, not the raster.
    """
    def __init__(self, surface, outward):
        tang = unit(np.cross(outward, np.eye(3)[abs(outward).argmin()]))
        self.frame = np.stack([outward, tang, np.cross(outward, tang)], axis=1)
        vertices = (surface.vertices*[100., -100., 100.]) @ self.frame
        self.step = max(.13, np.ptp(vertices[:, 1:], axis=0).max()/768)
        self.offset = vertices[:, 1:].min(0)-self.step*8
        vertices[:, 1:] = (vertices[:, 1:]-self.offset)/self.step
        size = np.ceil(vertices[:, 1:].max(0)).astype(int)+9
        depth = np.full(size, -np.inf)
        for a, b, c in vertices[surface.faces]:
            # Barycentric interpolation on the projected triangle.
            e, f = b-a, c-a
            det = e[1]*f[2]-e[2]*f[1]
            if abs(det) < 1.e-9:
                continue
            lo = np.ceil(np.minimum(np.minimum(a, b), c)[1:]).astype(int)
            hi = np.floor(np.maximum(np.maximum(a, b), c)[1:]).astype(int)
            if (hi < lo).any():
                continue
            x, y = np.ogrid[lo[0]:hi[0]+1, lo[1]:hi[1]+1]
            u = ((x-a[1])*f[2]-(y-a[2])*f[1])/det
            v = ((y-a[2])*e[1]-(x-a[1])*e[2])/det
            block = depth[lo[0]:hi[0]+1, lo[1]:hi[1]+1]
            valid = (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1.+1e-8)
            np.maximum(block, a[0]+u*e[0]+v*f[0], out=block, where=valid)
        depth = maximum_filter(depth, 3)
        for _ in range(6):
            depth = np.maximum(depth, maximum_filter(depth, 3)-3*self.step)
        self.depth = depth
        self.floor = vertices[:, 0].min()-50.
        depth[~np.isfinite(depth)] = self.floor

    def clearance(self, local):
        p = local @ self.frame
        xy = (p[..., 1:]-self.offset)/self.step
        return p[..., 0]-map_coordinates(
            self.depth, np.moveaxis(xy, -1, 0), order=1, cval=self.floor
        )


def _points(world, skin, spacing=.6):
    """Subsample each rigid link independently for IK. Return UE cm."""
    weights = skin.weights
    major = weights.argmax(1)
    row = np.arange(len(major))
    bones = skin.map[skin.ids[row, major]]
    local = skin.local[row, major]*[100., -100., 100.]*world[0, bones, 7:]
    cell = np.column_stack([bones, np.rint(local/spacing)])
    keep = np.unique(cell, axis=0, return_index=True)[1]
    ids = skin.map[skin.ids[keep]]
    rot = mat(world[..., 3:7])
    points = np.zeros((len(world), len(keep), 3))
    for k in range(ids.shape[1]):
        mask = weights[keep, k] > 0
        if mask.any():
            j = ids[mask, k]
            frame = world[:, j]
            offset = skin.local[keep[mask], k]*[100., -100., 100.]
            pos = frame[..., :3]+mv(rot[:, j], frame[..., 7:]*offset)
            points[:, mask] += pos*weights[keep[mask], k, None]
    return points, bones[keep]


class _Arm:
    """Incremental FK in UE cm, with native hinge axes and qpos ordering."""
    def __init__(self, packet, rig, wrist):
        self.parents = np.asarray(packet['parents'])
        path = []
        while wrist >= 0:
            path.append(wrist)
            if 'shoulder_pitch' in rig.names[wrist].lower():
                break
            wrist = self.parents[wrist]
        self.cols = np.flatnonzero(np.isin(rig.bone_ids[rig.body_ids], path))
        self.cols = self.cols[np.argsort(rig.bone_ids[rig.body_ids[self.cols]])]
        ids = rig.body_ids[self.cols]
        self.joints = rig.bone_ids[ids]
        if len(ids) != 7 or wrist < 0:
            raise ValueError('Expected seven calibrated shoulder-to-wrist hinges')
        self.q = packet['qpos'][:, self.cols+7].astype(float)
        self.lo = np.minimum(rig.lower[ids]-self.q, 0.)
        self.hi = np.maximum(rig.upper[ids]-self.q, 0.)
        self.axes = rig.axes[ids]*[-1., 1., -1.]
        bones = packet['world'][:, self.joints]
        self.world_axes = mv(mat(bones[..., 3:7]), self.axes)
        self.pivots = bones[..., :3]
        self.delta = np.zeros_like(self.q)

    def forward(self):
        rot = np.broadcast_to(np.eye(3), (len(self.q), 3, 3))
        shift = np.zeros((len(self.q), 3))
        self.axis = np.empty_like(self.world_axes)
        self.pos = np.empty_like(self.pivots)
        for j in range(len(self.joints)):
            pivot = self.pivots[:, j]
            self.axis[:, j] = mv(rot, self.world_axes[:, j])
            self.pos[:, j] = mv(rot, pivot)+shift
            rot = rot @ _exp(self.delta[:, j, None]*self.world_axes[:, j])
            shift = self.pos[:, j]-mv(rot, pivot)
        return rot, shift

    def jac(self, point):
        return np.cross(self.axis, point[:, None]-self.pos).swapaxes(1, 2)

    def step(self, jac, error, rate, sigma):
        jac, error = np.concatenate(jac, 1), np.concatenate(error, 1)
        prior = np.array([2., 2., 2., 1.6, 1.5, 1.5, 1.5])**2
        jt = jac.swapaxes(1, 2)
        h = jt @ jac+np.diag(prior)
        g = mv(jt, error)-prior*self.delta
        # Re-solve for free hinges when another hinge reaches its stop.
        for _ in range(5):
            dq = np.linalg.solve(h, g[..., None])[..., 0]
            bound = np.clip(self.delta+dq, self.lo, self.hi)-self.delta
            weight = (abs(bound-dq) > 1e-6)*1.e5
            if not weight.any():
                break
            h[:, np.arange(7), np.arange(7)] += weight
            g += weight*bound
        q = self.q+self.delta+rate*np.clip(dq, -.18, .18)
        self.delta = np.clip(_smooth(q, sigma)-self.q, self.lo, self.hi)

    def write(self, out, weight):
        self.delta *= weight[:, None]
        world = out['world']
        out['qpos'][:, 7+self.cols] += self.delta
        for col, j in enumerate(self.joints):
            ids = [j]
            for parent in ids:
                ids.extend(np.flatnonzero(self.parents == parent))
            pivot = world[:, j, None, :3]
            axis = mv(mat(world[:, j, 3:7]), self.axes[col])
            rot = _exp(axis*self.delta[:, col, None])
            p = world[:, ids, :3]
            world[:, ids, :3] = (p-pivot) @ rot.swapaxes(1, 2)+pivot
            r = rot[:, None] @ mat(world[:, ids, 3:7])
            q = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*p.shape[:2], 4)
            flip = (q*world[:, ids, 3:7]).sum(2) < 0
            q[flip] *= -1
            world[:, ids, 3:7] = q

def _frame(forward, up):
    x = unit(forward)
    z = unit(np.cross(x, up))
    return np.stack([x, np.cross(z, x), z], axis=2)


def _digit_seed(chains, out, weight, round_grip):
    """Seed driver closure only on hands with two serial opposing fingers.

    The direction comes from measured limits. More complex coupled hands
    keep the grasp returned by hand_fit, including all mimic relationships.
    """
    if set(chains) != {'index', 'middle', 'thumb'}:
        return
    for name, chain in chains.items():
        if name == 'thumb':
            if len(chain.idx) == 3 and round_grip:
                # Seed opposition relative to the distal hinge's closing side.
                sign = np.sign(chain.lo[-1]+chain.hi[-1])
                goal = np.clip([-.32, -.28*sign, .24*sign], chain.lo, chain.hi)
                chain.write(out, (goal-chain.q)*weight[:, None])
            continue
        if len(chain.idx) != 2 or not np.all(np.minimum(abs(chain.lo), abs(chain.hi)) < .03):
            continue
        stop = np.where(abs(chain.lo) > abs(chain.hi), chain.lo, chain.hi)
        goal = stop*([.07, .20] if round_grip else [.07, .17])
        chain.write(out, (goal-chain.q)*weight[:, None])


def _span(flags, airborne):
    # Do not merge disjoint carries, or change gestures between lifts.
    active = flags.all(axis=1)
    spans = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    spans = [(a, b) for a, b in spans if airborne[a:b].sum() >= 6]
    if len(spans) != 1:
        return None
    a, b = spans[0]
    t = np.arange(len(active))
    return (t >= a) & (t < b), _ramp((t-a+14)/14)*_ramp((b+13-t)/14)


def _propose(packet, rig, hands, skins, surface, held, fade, sphere, wrap):
    out = {**packet, **{k: packet[k].copy() for k in ('world', 'qpos', 'finger_angles')}}
    w = packet['world']
    t = np.arange(len(w))
    origin = packet['objects'][:, :3]
    obj = mat(packet['objects'][:, 3:7])
    inv = lambda r: r.swapaxes(1, 2)
    lookup = {name.casefold(): i for i, name in enumerate(rig.names)}
    wrists = [lookup[side+'_wrist_yaw_link'] for side, _ in hands]
    arms = [_Arm(packet, rig, j) for j in wrists]
    line = w[:, wrists[0], :3]-w[:, wrists[1], :3]
    # Freeze the direction in material space to avoid switching banks of a rim.
    direction = unit(np.median(mv(inv(obj), line)[held], axis=0))
    if _norm(direction) < .9:
        return None
    if sphere is not None:
        center = origin+mv(obj, sphere[0])
        radius = sphere[1]
        shoulders = w[:, [arm.joints[0] for arm in arms], :3]
        forward = unit(_smooth(center-shoulders.mean(1), 2))
        lateral = _smooth(shoulders[:, 0]-shoulders[:, 1], 2)
        up = unit(np.cross(lateral, forward))
        lateral = np.cross(forward, up)
        if wrap and (_norm(up) < .9).any():
            return None

    for i, ((side, chains), arm, skin) in enumerate(zip(hands, arms, skins)):
        sign = 1-2*i
        if wrap:
            _digit_seed(chains, out, fade, sphere is not None)
        points, bones = _points(out['world'], skin)
        index, middle = (chains[name].ids[0] for name in ('index', 'middle'))
        mcp = w[:, [index, middle], :3].mean(1)
        wrist = w[:, wrists[i], :3]
        goal = mcp
        target = np.tile(np.eye(3), (len(t), 1, 1))
        if sphere is not None:
            if wrap:
                # Orient the palm using real knuckle directions, not link axes.
                current = _frame(mcp-wrist, w[:, index, :3]-w[:, middle, :3])
                target = _exp(_log(_frame(forward, up) @ inv(current))*fade[:, None])
                goal = center+sign*lateral*(radius+2.2)-forward*(.31*radius)
                goal = mcp+fade[:, None]*(goal-mcp)
            segments = [np.isin(bones, chain.ids) for chain in chains.values()]
            regions = [np.flatnonzero(mask) for mask in [~np.any(segments, 0), *segments] if mask.any()]
        else:
            field = _Envelope(surface, direction*sign)
            normal = mv(obj, direction*sign)
            def depth(p):
                return field.clearance((p-origin[:, None]) @ obj)
            initial = depth(points).min(1)
            # Introduce clearance before the first touching frame.
            goal = mcp+normal*_smooth(np.maximum(-initial, 0), 2)[:, None]*fade[:, None]

        for k in range(27):
            rot, shift = arm.forward()
            p = mv(rot, mcp)+shift
            jac = [arm.jac(p), inv(arm.axis)*10]
            error = [goal-p, _log(target @ inv(rot))*10]
            if k >= 9:
                pos = points @ inv(rot)+shift[:, None]
                if sphere is not None:
                    diff = pos-center[:, None]
                    gap = _norm(diff)-radius
                    groups = regions
                else:
                    gap = depth(pos)
                    groups = [np.arange(pos.shape[1])]
                for group in groups:
                    idx = group[np.argmin(gap[:, group], axis=1)]
                    axis = unit(diff[t, idx]) if sphere is not None else normal
                    err = .16-gap[t, idx]
                    pull = (2. if sphere is not None else 4.)*held
                    weight = np.where(err > 0, 8., pull)
                    if sphere is not None and not wrap:
                        weight = np.where(idx == gap.argmin(1), weight, np.where(err>0, 8., 0.))
                    jac.append((axis[:, None] @ arm.jac(pos[t, idx]))*weight[:, None, None])
                    error.append((err*weight)[:, None])
            arm.step(jac, error, .67 if k < 18 else .38, 1.35 if k < 19 else .64)
        # Recheck a finer set after the orientation fit. Project only active
        # inequalities, with saturated hinges removed from each Jacobian.
        fine, _ = _points(out['world'], skin, .32)
        for k in range(10):
            rot, shift = arm.forward()
            pos = fine @ inv(rot)+shift[:, None]
            if sphere is not None:
                diff = pos-center[:, None]
                gap = _norm(diff)-radius
            else:
                gap = depth(pos)
            idx = gap.argmin(1)
            axis = unit(diff[t, idx]) if sphere is not None else normal
            # Close a residual gap only while the source is carrying.
            # Before engagement, leave extra room for triangles straddling
            # the silhouette of a thin scan between the sampled vertices.
            margin = .11 if sphere is not None else .11+.48*(~held)
            residual = margin-gap[t, idx]
            pull = np.minimum(0., residual+.15)*held
            error = np.clip(np.maximum(residual, 0.)+pull, -1., 1.)
            if np.max(abs(error)) < .005:
                break
            m = (axis[:, None] @ arm.jac(pos[t, idx]))[:, 0]
            step_sign = m*error[:, None]
            m[(arm.delta <= arm.lo+1e-6) & (step_sign < 0)] = 0
            m[(arm.delta >= arm.hi-1e-6) & (step_sign > 0)] = 0
            dq = m*(error/((m*m).sum(1)+4))[:, None]
            arm.delta = np.clip(arm.delta+_smooth(dq, .7), arm.lo, arm.hi)
        arm.write(out, _ramp(3*fade))
    for key in ('qpos', 'world', 'finger_angles'):
        out[key][fade == 0] = packet[key][fade == 0]
    return out


def _closure_limit(limit):
    """Greatest per-frame rate-limited minorant, smoothed below that cap."""
    slope = .10
    x = np.arange(len(limit))*slope
    forward = np.minimum.accumulate(limit-x)+x
    reverse = np.minimum.accumulate((limit+x)[::-1])[::-1]-x
    w = np.maximum(0., np.minimum(forward, reverse))
    return np.minimum(w, _smooth(w, 1.3))


def _opposition(z, model, skins, surface, held, fade):
    """Fit opposing digits to an open scan, preserving the arm solution."""
    import igl

    verts = np.ascontiguousarray(surface.vertices * [100., -100., 100.])
    faces = np.ascontiguousarray(surface.faces, dtype=np.int64)
    tree = igl.AABB()
    tree.init(verts, faces)
    out = dict(z, world=z['world'].copy(), finger_angles=z['finger_angles'].copy())
    obj = mat(z['objects'][:, 3:7])
    center = z['objects'][:, :3]
    t = np.arange(len(obj))
    for skin, (_, chains) in zip(skins, specs(z, model)):
        if set(chains) != {'thumb', 'index', 'middle'}:
            return None
        cloud, bones = _points(z['world'], skin, .33)
        for chain in (chains['thumb'], chains['index']):
            if not chain.idx:
                continue
            keep = np.isin(bones, chain.ids)
            if not keep.any():
                continue
            links = np.array([chain.ids.index(j) for j in bones[keep]])
            offsets = cloud[:, keep]-chain.p[:, links]
            delta = np.zeros_like(chain.q)
            for step in range(17):
                pivots, turns = chain.fk(delta)
                pts = pivots[:, links]+mv(turns[:, links], offsets)
                local = (pts-center[:, None]) @ obj
                d2, _, closest = tree.squared_distance(
                    verts, faces, np.ascontiguousarray(local.reshape(-1, 3))
                )
                d2 = d2.reshape(len(t), -1)
                j = d2.argmin(1)
                gap = np.sqrt(np.maximum(0., d2[t, j]))
                axis = mv(obj, unit(local[t, j]-closest.reshape(local.shape)[t, j]))
                vel = np.cross(mv(turns, chain.axes), pts[t, j, None]-pivots)
                vel *= (np.arange(len(chain.ids)) <= links[j, None])[..., None]
                jac = (vel @ axis[..., None])[..., 0] @ chain.velocity
                err = (.29-gap)*held
                sign = jac*err[:, None]
                q = chain.q+delta
                jac[((q <= chain.lo+1e-5) & (sign < 0)) |
                    ((q >= chain.hi-1e-5) & (sign > 0))] = 0
                dq = jac*(err/((jac*jac).sum(1)+1.))[:, None]
                width = 2.2 if step < 12 else 1.1
                delta = _smooth(delta+.68*np.clip(dq, -.085, .085), width)*fade[:, None]
                delta = np.clip(chain.q+delta, chain.lo, chain.hi)-chain.q
            # Bound closure along the path from the cleared pose. An unsigned
            # nearest-point solve alone can jump through a thin surface.
            # A conservative lower envelope anticipates limited frames.
            limit = np.ones(len(t))
            count = max(2, int(np.ceil(abs(delta).sum(1).max()/.025)))
            for n in range(1, count+1):
                live = np.flatnonzero((limit == 1.) & (fade > 0.))
                if not len(live):
                    break
                pivots, turns = chain.fk(delta*(n/count))
                pts = pivots[live][:, links]+mv(turns[live][:, links], offsets[live])
                local = (pts-center[live, None]) @ obj[live]
                d2 = tree.squared_distance(
                    verts, faces, np.ascontiguousarray(local.reshape(-1, 3))
                )[0].reshape(len(live), -1)
                limit[live[d2.min(1) < .17**2]] = (n-1)/count
            chain.write(out, delta*_closure_limit(limit)[:, None])
    return out


def _paired_support(palm, thumb, fingers):
    """Count opposed thumb contacts as well as palm support. One digit alone is not a grasp."""
    return ((palm < 10) & (np.minimum(thumb, fingers) < 7)) | ((thumb < 7) & (fingers < 7))


def _measure(z, skins, hands, surface, held, *, parents=None):
    """Sampled convex depth or full triangle crossings on a scan."""
    gaps, coverage, collisions, peaks, paths = [], [], [], [], []
    pad, other, thumbs = [], [], []
    for skin, (_, chains) in zip(skins, hands):
        # Keep thumb and opposition distinct, even when contacts coincide.
        points, ids = _points(z['world'], skin, .32)
        thumb = np.isin(ids, chains['thumb'].ids)
        fingers = np.isin(ids, [b for k, c in chains.items() if k != 'thumb' for b in c.ids])
        regions = [thumb, fingers, ~(thumb | fingers)]
        last, previous_point = None, None
        for i, frame in enumerate(z['world']):
            pts = surface.world_to_local(points[i]*[.01, -.01, .01], i)
            if surface.planes is not None:
                if len(surface.planes) <= 24:
                    depth = convex_depth(pts, surface.planes).max(initial=0.)
                else:
                    planes = surface.planes
                    # Only points inside the circumscribed ball can penetrate.
                    ctr = surface.vertices.mean(0)
                    radius = _norm(surface.vertices-ctr).max()
                    inside = pts[_norm(pts-ctr) < radius]
                    depth = convex_depth(inside, planes).max(initial=0.) if len(inside) else 0.
                collisions.append(depth > .0015)
                peaks.append(float(depth*1000))
            else:
                full = surface.world_to_local(skin.points(frame), i)
                collisions.append(len(surface.scan_pairs(full, skin.faces)[0]) > 0)
            if held[i]:
                distances = surface.nearest(pts)[1]*1000
                pad.append(distances[regions[2]].min(initial=200.))
                thumbs.append(distances[thumb].min(initial=200.))
                other.append(distances[fingers].min(initial=200.))
                closest = distances.argmin()
                gaps.append(float(distances[closest]))
                coverage.append(sum(float(distances[mask].min(initial=100) <= 5) for mask in regions))
                if last is not None:
                    paths.append(_norm(pts[last] - previous_point)*1000)
                last, previous_point = closest, pts[closest]
    if parents is None:
        q = np.column_stack([z['qpos'][:, 7:], z['finger_angles']])
        velocity = np.diff(q, axis=0)
    else:
        # World tracks have no scalar drivers. Measure local joint rotations.
        j = np.flatnonzero(parents >= 0)
        r = mat(z['world'][..., 3:7])
        local = r[:, parents[j]].swapaxes(-1, -2) @ r[:, j]
        turn = local[:-1].swapaxes(-1, -2) @ local[1:]
        velocity = _log(turn.reshape(-1, 3, 3)).reshape(len(turn), -1)
    wrist_ids = [i for i, name in enumerate(z['names'])
                 if name.lower() in ('left_wrist_yaw_link', 'right_wrist_yaw_link',
                                     'left_wrist', 'right_wrist')]
    wrist = z['world'][:, wrist_ids, :3]
    swing = _norm(np.diff(wrist, n=2, axis=0)).max(initial=0.)
    paired = _paired_support(np.asarray(pad), np.asarray(thumbs), np.asarray(other)).reshape(2, -1)
    return dict(collision_hand_frames=int(sum(collisions)),
                wrist_accel_cm=float(swing),
                thumb_mm=float(np.median(thumbs)),
                thumb_contact=float(np.mean(np.asarray(thumbs) < 7)),
                gap_max_mm=float(max(gaps)),
                support_min=float(np.min(np.mean(paired, axis=1))),
                both=float(np.mean(np.all(paired, axis=0))),
                peak_depth_mm=max(peaks, default=None),
                gap_p95_mm=float(np.percentile(gaps, 95)),
                missed_hand_frames=int(np.sum(np.array(gaps)>10)),
                regions_mean=float(np.mean(coverage)),
                slip_p95_mm=float(np.percentile(paths, 95)),
                palm_mm=float(np.median(pad)), fingers_mm=float(np.median(other)),
                support=float(paired.mean()),
                peak_step_rad=float(np.max(abs(velocity))),
                peak_accel_rad=float(np.max(abs(np.diff(velocity, axis=0)))))


def _accept(base, trial):
    # Contact losses, slip and angular peaks are reported by _measure only.
    # They neither veto candidates nor earn credit toward the gain test.
    checks = {
        'crossing': trial['collision_hand_frames'] <= base['collision_hand_frames'],
        'depth': (trial['peak_depth_mm'] or 0.) <= max(1.5, base['peak_depth_mm'] or 0.),
        'gap': trial['gap_p95_mm'] <= max(5., base['gap_p95_mm']+.5),
        'gain': (trial['collision_hand_frames'] < base['collision_hand_frames']
                 or trial['regions_mean'] > base['regions_mean']+.1),
    }
    return [key for key, passed in checks.items() if not passed]


def _hold_checks(base, trial):
    """Reject a one-sided fingertip solution, even when collision count falls."""
    reject = _accept(base, trial)
    if 'gain' in reject and trial['both'] >= base['both'] + .10:
        reject.remove('gain')
    if trial['support'] < max(.55, base['support']-.02) or trial['support_min'] < .4:
        reject.append('support')
    if trial['both'] < .32:
        reject.append('bilateral')
    if trial['collision_hand_frames']:
        reject.append('crossing')
    if trial.get('arm_collision_frames',0):
        reject.append('self')
    return sorted(set(reject))


def _hold_score(metrics):
    # Penalize a brief release or wrist spike that a percentile can hide.
    # These are soft costs at 30 Hz, never rejection criteria.
    peak_gap = metrics.get('gap_max_mm', 0.)
    swing = metrics.get('wrist_accel_cm', 0.)
    return (.55*metrics['both'] + .3*metrics['support_min'] + .15*metrics['support']
            - .01*metrics['gap_p95_mm']
            - .003*peak_gap - .005*max(0., peak_gap-6.)
            - .014*swing - .021*max(0., swing-3.))


_SUPPORT_SEEDS = (
    (.15,.10,.28,0.,.95),(.60,.10,.82,.20,-.30),(-.16,.17,.65,.05,.42),(.32,.20,.75,0.,.03),
    (.15,.10,.28,0.,.95),(.60,.10,.82,.20,-.30),(.22,.075,.53,.0,.85),(-.35,.21,.5,.55,1.05),
    (.12,.10,.18,0.,1.15),(.51,.11,.86,0.,-.16),(.1,.03,.6,0.,.88),(.70,.03,.0,0.,1.0)
)


def _wrist_angles(packet, hands):
    """Geometric bend between forearm and wrist-to-knuckle line, in degrees."""
    names = [name.lower() for name in packet['names']]
    w = packet['world']
    bends = []
    for side, chains in hands:
        elbow = next(i for i, name in enumerate(names) if name.startswith(side+'_elbow'))
        wrist = names.index(side + ('_wrist_yaw_link' if 'qpos' in packet else '_wrist'))
        index, middle = [w[:, chains[k].ids[0], :3] for k in ('index', 'middle')]
        palm = unit(.5*(index+middle)-w[:, wrist, :3])
        arm = unit(w[:, wrist, :3]-w[:, elbow, :3])
        bends.append(np.rad2deg(np.arccos(np.clip(dot(arm, palm), -1., 1.))))
    return np.maximum.reduce(bends)


def _finish_hold(packet, selected, report, rig, skins, surface, held, fade, hands, check):
    """Retry a folded support fit as one clip. Preserve the first feasible fit."""
    from .support_patches import support_fit, _separate_arms
    from .extra_hand import _check_scope

    _check_scope(packet, selected, rig)
    bend = _wrist_angles(selected, hands)
    report['wrist_peak_deg'] = float(bend.max())
    choice = report['choice']
    if bend.max() < 85. or not choice.startswith('fit'):
        return selected, report
    i = int(choice[3:])
    positions = {}
    candidate = support_fit(packet, rig, skins, surface, held, fade, hands,
                            edge=_SUPPORT_SEEDS[i-1], locations=positions,
                            delayed=5 <= i <= 8, steady=i >= 9, wrist_weight=80.)
    if candidate is None or not all(np.isfinite(candidate[k]).all()
                                    for k in ('world', 'qpos', 'finger_angles') if k in candidate):
        return selected, report
    candidate, mask = _separate_arms(candidate, rig, check)
    parents = None if 'qpos' in packet else np.asarray(rig.parents)
    metrics = _measure(candidate, skins, hands, surface, held, parents=parents)
    metrics['arm_collision_frames'] = int(mask.any(1).sum())
    peak = float(_wrist_angles(candidate, hands).max())
    score = _hold_score(metrics)
    rejected = _hold_checks(report['before'], metrics)
    name = choice + '_aligned'
    report['trials'][name] = dict(metrics=metrics, score=score, rejected=rejected,
                                  positions=positions, wrist_peak_deg=peak)
    # Trade a small amount of contact score for a straighter wrist, while
    # retaining the same hard collision guards and the whole-clip decision.
    previous = report['after']
    gain = min(22., float(bend.max())-peak)
    if (not rejected and gain > 2. and metrics['both'] >= previous['both']-.08
            and score + .006*gain > _hold_score(previous)):
        _check_scope(packet, candidate, rig)
        report.update(choice=name, after=metrics, wrist_peak_deg=peak)
        selected = candidate
    return selected, report


def refine_grasp(packet, flags, *, enabled=False, rig=None, skins=(), surface=None,
                 arm_intersections=None):
    """Opt-in final step for a 30 Hz replay packet, prior to export.

    For world-only poses, supply a rig with names and arm/hand parents, plus
    two calibrated skin bindings. No mechanical drivers are invented.

    Pass a NativeRobotRig, left/right HandSkin and aligned ObjectSurface.
    arm_intersections(world) may return an (N,2) boolean mask of real mesh
    intersections in the supplied frames (left, right). Without that binding,
    the guard uses anatomical proxies and reports that limitation.
    The disabled path is identity. No files or input arrays are modified.
    Unsupported episodes and rejected candidates retain the exact input.
    """
    if not enabled:
        return packet, dict(applied=False, reason='disabled')
    native = 'qpos' in packet and 'finger_angles' in packet
    if not native and rig is None:
        return packet, dict(applied=False, reason='no articulated binding')
    if rig is None or len(skins) != 2 or surface is None:
        raise ValueError('Missing calibrated rig, two skins or surface')
    flags = np.asarray(flags, bool)
    if flags.shape != (len(packet['world']), 2) or not np.array_equal(packet['names'], rig.names):
        raise ValueError('Contact clock or native skeleton mismatch')
    if not np.isclose(float(np.asarray(packet.get('fps', 30.)).item()), 30.):
        raise ValueError('Grasp refinement expects 30 Hz samples')
    f = np.diag([1., -1., 1.])
    poses = packet['objects']
    if (len(poses) != len(flags) or len(surface.position) != len(flags)
            or not np.allclose(poses[:, :3]*[.01, -.01, .01], surface.position)
            or not np.allclose(f @ mat(poses[:, 3:7]) @ f, surface.rotation)):
        raise ValueError('Surface track mismatch')
    if native and not np.array_equal(packet['parents'], rig.parents):
        raise ValueError('Native skeleton hierarchy mismatch')
    if native and not np.array_equal(packet['finger_joint_names'],
                          [rig.joint_names[j] for j in rig.finger_ids]):
        raise ValueError('Native finger driver order mismatch')
    if not native and ('qpos' in packet or 'finger_angles' in packet or len(rig.parents) != len(rig.names)):
        raise ValueError('Incomplete joint descriptor')
    for key in (('world', 'objects', 'qpos', 'finger_angles') if native else ('world', 'objects')):
        if len(packet[key]) != len(flags) or not np.isfinite(packet[key]).all():
            raise ValueError('Invalid frame array: '+key)
    spans = _span(flags, surface.airborne)
    if spans is None:
        return packet, dict(applied=False, reason='requires one sustained bimanual lift')
    held, fade = spans
    from .support_patches import _hand_chains, support_fit, _body_flags, _separate_arms
    prefixes=['pelvis']+[s+'_'+n for s in ('left','right')
                         for n in ('hip','knee','shoulder','elbow','wrist')]
    if not all(any(x.lower().startswith(k) for x in rig.names) for k in prefixes):
        return packet, dict(applied=False,reason='missing landmarks for arm clearance')
    check=arm_intersections if arm_intersections is not None else lambda w:_body_flags(w,rig.names)
    model = from_native_rig(rig, packet, skins) if native else None
    hands = list(specs(packet, model) if native else _hand_chains(rig.names))
    sphere = _sphere(surface)
    parents = None if native else np.asarray(rig.parents)
    base = _measure(packet, skins, hands, surface, held, parents=parents)
    report = dict(applied=False, before=base, after=base, trials={},
                  geometry='round' if sphere is not None else 'outer shell')
    report['body_check']='triangles' if arm_intersections is not None else 'proxy'
    selected = packet

    def consider(name, candidate, positions=None):
        nonlocal selected
        if candidate is None:
            return
        if not all(np.isfinite(candidate[k]).all() for k in ('world', 'qpos', 'finger_angles') if k in candidate):
            report['trials'][name] = dict(rejected=['nonfinite'])
            return
        raw=candidate
        candidate, mask = _separate_arms(raw, rig, check)
        if mask.any() and native:
            # A wrist brushing a bent knee can need both shoulder axes.
            candidate, mask = _separate_arms(candidate, rig, check, True)
            if mask.any():
                candidate, mask = _separate_arms(raw, rig, check, True)
                if mask.any():
                    candidate, mask = _separate_arms(candidate, rig, check)
        metrics = _measure(candidate, skins, hands, surface, held, parents=parents)
        metrics['arm_collision_frames']=int(mask.any(1).sum())
        rejected = _hold_checks(base, metrics)
        score = _hold_score(metrics)
        trial = dict(metrics=metrics, rejected=rejected, score=score)
        if positions:
            trial['positions'] = positions
        report['trials'][name] = trial
        if rejected:
            return
        if not report['applied'] or score > _hold_score(report['after']):
            selected = candidate
            report.update(applied=True, choice=name, after=metrics)

    # Optimize object-frame coordinates before falling back to fixed seeds.
    # Alternate immediate, delayed and temporally regularized clearance fits.
    # Within each group the samples vary pitch, inset, height, hinge start
    # and offset from the body-aware surface bound, in units of hand length.
    for i, seed in enumerate(_SUPPORT_SEEDS, 1):
        name = f'fit{i}'
        positions = {}
        trial = support_fit(packet, rig, skins, surface, held, fade, hands,
                            edge=seed, locations=positions, delayed=5<=i<=8, steady=i>=9)
        if trial is None:
            break
        consider(name, trial, positions)
        if report['applied'] and _hold_score(report['after']) >= (.78 if i <= 2 else .66):
            break

    if not report['applied'] or _hold_score(report['after']) < .6:
        for name, edge in [('support', None), ('edge', (.45, .35, 6.)),
                           ('deep', (.1, .5, 9.)), ('high', (.25, .55, 8.))]:
            trial = support_fit(packet, rig, skins, surface, held, fade, hands, edge=edge)
            if trial is None:
                break
            consider(name, trial)
            if report['applied'] and _hold_score(report['after']) >= .6:
                break

    # Search complete trajectories with a common hand/arm objective. Do not
    # mix per-frame winners. Preserve solid fits and the default disabled path.
    if not report['applied'] or _hold_score(report['after']) < .65:
        from .coupled_grip import SEEDS, coupled_fit
        for i, seed in enumerate(SEEDS, 1):
            candidate = coupled_fit(packet, rig, skins, surface, held, fade, hands, seed)
            if candidate is not None:
                consider(f'cup{i}', candidate)

    if native and not report['applied']:
        for name in ('clearance', 'wrap', 'opposition'):
            if name == 'opposition':
                if surface.planes is not None:
                    continue
                candidate = _opposition(selected, model, skins, surface, held, fade)
            else:
                candidate = _propose(packet, rig, hands, skins, surface, held,
                                     fade, sphere, name == 'wrap')
            consider(name, candidate)
    if not report['applied']:
        report['reason'] = 'no_qualified_hold'
        return selected, report
    return _finish_hold(packet, selected, report, rig, skins, surface, held, fade, hands, check)
