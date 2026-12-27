"""Convert original-human geometric elbow budgets into G1 hinge bounds.

Uses the shared URDF-derived proximal long-bone proxy, matching reference
preparation and independent actual-readback audit. Hinge zero is not straight.
"""
import numpy as np
from moveanyx.robots.g1 import G1_JOINT_NAMES_29
from moveanyx.robots.g1.arm_profile import G1ArmProfile


class G1SourceElbowBounds:
    def __init__(self, fk):
        self.profiles = {}
        self.arm_profile = G1ArmProfile(fk)
        for side in ('left', 'right'):
            joint = G1_JOINT_NAMES_29.index(side + '_elbow_joint')
            nodes = self.arm_profile.nodes[side]
            neutral = np.zeros(36)
            neutral[3] = 1.

            def cosine(value):
                neutral[7 + joint] = value
                p, _, _, _ = fk.forward(neutral)
                u, v = np.diff(p[nodes], axis=0)
                return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

            c0, c90, c180 = [cosine(q) for q in (0., np.pi / 2, np.pi)]
            constant = (c0 + c180) / 2
            a, b = (c0 - c180) / 2, c90 - constant
            for q in np.linspace(*fk.limits[joint], 7):
                if abs(cosine(q) - (a * np.cos(q) + b * np.sin(q) + constant)) > 1e-10:
                    raise ValueError('G1 elbow pivot geometry is not a single hinge: ' + side)
            if np.hypot(a, b) < 1e-10:
                raise ValueError('Degenerate physical G1 elbow: ' + side)
            self.profiles[side] = (joint, a, b, constant)

    def intervals(self, side, human_degrees, lower, upper, *, budget_degrees=8.):
        """All feasible branches within existing URDF/local bounds, in radians."""
        values = np.asarray([human_degrees, lower, upper, budget_degrees], float)
        if not np.isfinite(values).all() or not 0 <= human_degrees <= 180 or budget_degrees < 0 or lower >= upper:
            raise ValueError('Invalid original-human elbow budget')
        _, a, b, constant = self.profiles[side]
        amplitude, phase = np.hypot(a, b), np.arctan2(b, a)
        bend_lo, bend_hi = np.radians([max(0., human_degrees - budget_degrees),
                                      min(180., human_degrees + budget_degrees)])
        cosine_lo, cosine_hi = np.cos(bend_hi), np.cos(bend_lo)
        cuts = [float(lower), float(upper)]
        for cosine in (cosine_lo, cosine_hi):
            level = (cosine - constant) / amplitude
            if not -1 <= level <= 1:
                continue
            angle = np.arccos(level)
            for base in (phase - angle, phase + angle):
                first = int(np.ceil((lower - base) / (2 * np.pi)))
                last = int(np.floor((upper - base) / (2 * np.pi)))
                cuts.extend(base + 2 * np.pi * k for k in range(first, last + 1))
        cuts = sorted(set(cuts))
        result = []
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            if hi - lo < 1e-10:
                continue
            middle = (lo + hi) / 2
            dot = a * np.cos(middle) + b * np.sin(middle) + constant
            if cosine_lo - 1e-12 <= dot <= cosine_hi + 1e-12:
                if result and abs(result[-1][1] - lo) < 1e-10:
                    result[-1] = (result[-1][0], hi)
                else:
                    result.append((lo, hi))
        return result

    def nearest(self, side, human_degrees, reference, lower, upper, *, budget_degrees=8.):
        """Preserve the nearest feasible branch without adding a second budget."""
        if not np.isfinite(reference):
            raise ValueError('Nonfinite elbow reference')
        intervals = self.intervals(side, human_degrees, lower, upper,
                                   budget_degrees=budget_degrees)
        if not intervals:
            raise ValueError('Original-human elbow budget has no feasible G1 branch: ' + side)
        return min(intervals, key=lambda item: (abs(reference - np.clip(reference, *item)),
                                               abs(reference - sum(item) / 2)))
