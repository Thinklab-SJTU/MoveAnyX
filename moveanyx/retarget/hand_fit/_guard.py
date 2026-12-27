"""Independent whole-hand check on weighted metric skin vertices."""
import numpy as np
from scipy.ndimage import distance_transform_edt

from ._chains import blend


def convex_depth(points, planes):
    # Same plane order and arithmetic as the scalar reference depth test.
    signed = np.full(len(points), -np.inf)
    for nx, ny, nz, offset in planes:
        np.maximum(signed, offset + points[:, 0] * nx + points[:, 1] * ny + points[:, 2] * nz, out=signed)
    return np.maximum(-signed, 0.)


def check(z, candidate, flags, model, hands, surf, *, validation_mask=None, proposal=None):
    """Compare the original and proposed hand at each affected frame.

    Use all weighted vertices. For an open scan only count transverse
    crossings, never treat an unsigned distance as penetration depth.
    Return smoothly to the original driver values near each failed test.
    """
    world = z['world']
    lo, hi = surf.bounds
    changed = (world != candidate['world']).any(axis=(0, 2))
    portions = []
    for skin in hands:
        indexes = skin.map[skin.ids]
        driven = (changed[indexes] & (skin.weights != 0)).any(1)
        affected = skin.faces[driven[skin.faces].any(1)]
        samples = np.linspace(0, len(driven) - 1, min(2048, len(driven)), dtype=int)
        portions.append((driven, affected, np.unique(indexes[(skin.weights != 0) & changed[indexes]]), samples))
    def guard(side, f, proposal):
        skin = hands[side]
        driven, affected, _, samples = portions[side]
        p = surf.world_to_local(skin.points(world[f]), f)
        q = surf.world_to_local(skin.points(proposal[f]), f)
        # Reject a deeper finger intrusion or additional crossing irrespective
        # of whether a different, fixed finger was already inside the object.
        if surf.planes is not None:
            a, b = (convex_depth(x, surf.planes)[driven].max(initial=0.) for x in (p, q))
            if b > a + 1e-10:
                return 'depth'
        elif len(affected):
            after = len(surf.scan_pairs(q, affected)[0])
            if after > 0 and after > len(surf.scan_pairs(p, affected)[0]):
                return 'crossing'
        # A contact in the original motion should remain near. An approaching
        # free hand must not make an unintended new contact far from the old one.
        def nearest(v):
            near = v[((v >= lo - .022) & (v <= hi + .022)).all(1)]
            return surf.nearest(near)[1].min(initial=.022) if len(near) else .022
        # Only this proximity test uses a uniform surface sample. Collision
        # checks above still cover the full skin and every moving triangle.
        if flags[f, side]:
            d = nearest(p[samples])
            if d < .018 and nearest(q[samples]) > d + .0001:
                return 'released'
        else:
            d = nearest(q[samples])
            if d < .018 and nearest(p[samples]) > d + .0001:
                return 'approached'
        return None
    if validation_mask is not None:
        # Use the same set of potentially driven triangles throughout all
        # retries, including when a finger has already returned to rest.
        unsafe = np.zeros_like(flags, dtype=bool)
        for f, side in zip(*np.nonzero(validation_mask), strict=True):
            unsafe[f, side] = guard(side, f, proposal['world']) is not None
        return unsafe
    result = candidate
    alpha = np.ones_like(flags, dtype=float)
    blocked = np.zeros_like(flags, dtype=bool)
    untested = np.ones_like(flags, dtype=bool)
    diagnostics = dict(shape='closed' if surf.planes is not None else 'scan', passes=[])
    for iteration in range(5):
        bad = np.zeros_like(blocked)
        reasons = {}
        for side, (_, _, indices, _) in enumerate(portions):
            delta = (world[:, indices] != result['world'][:, indices]).any(axis=(1, 2))
            for f in np.flatnonzero(delta & untested[:, side]):
                reason = guard(side, f, result['world'])
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
                    bad[f, side] = True
        diagnostics['passes'].append(reasons)
        if not bad.any():
            break
        prior = alpha.copy()
        blocked |= bad
        for side in range(2):
            if not bad[:, side].any():
                continue
            x = np.clip((distance_transform_edt(~blocked[:, side]) - 1) / 7., 0, 1)
            alpha[:, side] = x**3 * (10 + x * (-15 + 6 * x))
            if iteration == 4:
                alpha[:, side] = 0.
        result = blend(z, candidate, alpha, model)
        untested = alpha != prior
        for side, (_, _, indices, _) in enumerate(portions):
            original = alpha[:, side] == 0
            np.testing.assert_array_equal(world[original][:, indices], result['world'][original][:, indices])
        if iteration == 4:
            for side, (_, _, indices, _) in enumerate(portions):
                if not bad[:, side].any():
                    np.testing.assert_array_equal(prior[:, side], alpha[:, side])
            break
    diagnostics['reverted_frames'] = (alpha == 0).sum(0).tolist()
    diagnostics['blended_frames'] = ((alpha > 0) & (alpha < 1)).sum(0).tolist()
    diagnostics['mean_alpha'] = alpha.mean(0).tolist()
    return result, diagnostics
