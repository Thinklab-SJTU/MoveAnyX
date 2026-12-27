"""Source-clock transport. Keep entry and exit, repeat only a measured stride."""
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np


def prepare_rest_intervals(conversion, task, manifest):
    """Remove acquisition noise on an unloaded prop, preserving both boundary poses."""
    from scipy.spatial.transform import Rotation, Slerp
    from moveanyx.replay.tracks import PairedSkeletalTracks, replay_object_indices

    n = int(manifest['frames'])
    with np.load(Path(conversion) / 'contact_candidates.npz', allow_pickle=False) as samples:
        contact = samples['inference_flags'].astype(bool)
    if contact.shape != (n, 2):
        raise ValueError('Task prop and hands must share one motion clock')
    active = np.flatnonzero(contact.any(axis=1))
    if not len(active) or (active[0] == 0 and active[-1] == n-1):
        return
    packed = PairedSkeletalTracks.from_manifest(manifest).object_transforms_file
    poses = np.fromfile(task / packed, '<f4').reshape(n, len(manifest['target_meshes']), 7)
    parts = [i for i in replay_object_indices(manifest)
             if manifest['target_meshes'][i]['role'] in ('source_object', 'target_object')]
    intervals = []
    for start, end in ((0, int(active[0])), (int(active[-1]), n-1)):
        if end - start < 2:
            continue
        segment = poses[start:end+1, parts]
        rest = segment[0 if start == 0 else -1]
        distance = np.linalg.norm(segment[..., :3] - rest[:, :3], axis=-1).max()
        angles = [np.degrees((Rotation.from_quat(p[3:]).inv() *
                              Rotation.from_quat(track[:, 3:])).magnitude()).max()
                  for p, track in zip(rest, segment.transpose(1, 0, 2))]
        # Use the replay's strong-motion limits on the *entire* interval.
        # A slow but real displacement must not be mistaken for capture noise.
        if distance > .5 or max(angles) > 1. or (distance == 0 and max(angles) == 0):
            continue
        t = np.linspace(0., 1., end-start+1)[1:-1]
        for part in parts:
            track = poses[start:end+1, part]
            track[1:-1, :3] = track[0, :3] + t[:, None] * (track[-1, :3] - track[0, :3])
            rotation = Rotation.from_quat(track[[0, -1], 3:])
            track[1:-1, 3:] = Slerp([0., 1.], rotation)(t).as_quat()
        intervals.append(dict(start=start, end=end, drift_cm=float(distance),
                              drift_deg=float(max(angles))))
    if intervals:
        output = task / 'hoi_nav_rest.bin'
        with output.open('xb') as stream:
            poses.tofile(stream)
        manifest['object_transforms_file'] = output.name
        manifest['hoi_nav_rest_intervals'] = intervals


@dataclass(frozen=True)
class Walk:
    start: int
    stop: int
    cycle: tuple[int, int] | None
    span_cm: float
    stride_cm: float
    seam_rms_cm: float | None
    support_shift_xy_cm: tuple[float, float] = (0., 0.)

    @classmethod
    def from_source(cls, conversion, manifest):
        """Read this conversion's synchronized motion and measured hand contacts."""
        folder = Path(conversion)
        with np.load(folder / 'source_sampled.npz', allow_pickle=False) as src:
            names = src['joint_names'].tolist()
            positions = src['positions'].astype(float) * 100.
            prop = src['object_pos'].astype(float) * 100.
            time = src['time_seconds']
        with np.load(folder / 'contact_candidates.npz', allow_pickle=False) as contacts:
            flags = contacts['inference_flags'].astype(bool)
            if not np.allclose(contacts['time_seconds'], time, rtol=0., atol=2.e-5):
                raise ValueError('Contact samples do not belong to this motion clock')
        n, fps = int(manifest['frames']), float(manifest['fps'])
        a, b = map(int, manifest['hoi_nav_phases']['carry'])
        if (len(positions) != n or flags.shape != (n, 2) or prop.shape != (n, 3)
                or len(time) != n or not np.allclose(np.diff(time), 1./fps, atol=2.e-5)
                or not 0 < a < b < n or not np.isfinite(positions).all() or not np.isfinite(prop).all()):
            raise ValueError('The source gait, object, contacts and replay must share one clock')
        advance = prop[b, :2] - prop[a, :2]
        travel = float(np.linalg.norm(advance))
        if travel <= 1.e-6:
            raise ValueError('Missing forward travel')
        # Requested routes run from rest to rest. Pickup and release already
        # cover part of this distance and must not buy additional strides.
        span = float(np.linalg.norm(prop[-1, :2] - prop[0, :2]))
        # The same shoe must land twice, with a weight transfer to the other
        # shoe in between. Estimate the floor separately for each landmark.
        feet = positions[:, [names.index(s + j) for s in ('Left', 'Right')
                             for j in ('Foot', 'ToeBase')]].reshape(n, 2, 2, 3)
        length = np.median(np.linalg.norm(feet[:, :, 1] - feet[:, :, 0], axis=-1))
        height = feet[..., 2] - np.percentile(feet[a:b+1, ..., 2], 5, axis=0)
        velocity = np.gradient(feet, axis=0) * fps
        moving = np.linalg.norm(velocity, axis=-1)
        planted = ((height <= .18 * length) & (moving <= length)).all(axis=-1)
        planted[:a] = planted[b+1:] = False
        joints = np.concatenate((positions, prop[:, None]), axis=1)
        velocity = np.gradient(joints, axis=0)
        best = None
        for side, mask in enumerate(planted.T):
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
            for (lo, hi), (next_lo, next_hi) in pairwise(edges):
                if not planted[hi:next_lo, 1-side].any():
                    continue
                # Leave at least one moving sample on each side of the cut.
                for i in range(max(lo, a+1), hi):
                    for j in range(next_lo, min(next_hi, b)):
                        if not flags[i].any() or not (flags[i:j+1] == flags[i]).all():
                            continue
                        shift = (feet[j, side] - feet[i, side]).mean(axis=0)
                        stride = float(shift[:2] @ advance / travel)
                        if stride <= length:
                            continue
                        shift[2] = 0.
                        # Align to the planted foot before comparing the body
                        # and load. Penalise discontinuities in pose and speed.
                        delta = joints[j] - joints[i] - shift
                        rms = np.sqrt(np.mean(np.sum(delta**2, axis=1)))
                        dv = np.linalg.norm(velocity[j] - velocity[i], axis=1)
                        shoe = np.linalg.norm(feet[j] - feet[i] - shift, axis=-1)
                        score = rms + shoe.max() + dv.max()
                        if best is None or score < best[0]:
                            # Source positions are right handed. The UE replay
                            # reflects Y, including the planted foot's offset.
                            step = (float(shift[0]), -float(shift[1]))
                            best = score, cls(a, b, (i, j), span, stride, float(rms), step)
        return best[1] if best else cls(a, b, None, span, 0., None)

    def compose(self, frames, distance_cm, fps, duration=None):
        """Return the two sample clocks, their weights and a shared XY offset."""
        a, b = self.start, self.stop
        suffix = frames-1-b
        extra = 0
        if self.cycle:
            extra = max(-1, round((distance_cm - self.span_cm) / self.stride_cm))
        elif distance_cm > 1.5 * self.span_cm:
            raise ValueError('No alternating, loaded stride to extend this motion')
        intervals = b-a
        if extra:
            i, j = self.cycle
            period = j-i
            intervals += extra * period
        if intervals < 1:
            raise ValueError('Cannot remove the entire transport phase')
        seconds = intervals/fps if duration is None else duration
        clock = np.linspace(0., intervals, max(1, round(seconds*fps))+1)
        source = a+clock
        alpha = np.zeros_like(clock)
        blend = source.copy()
        turns = np.zeros_like(clock)
        if extra:
            # Crossfade two moving samples around each matched support.
            # Never extend a blend into the pickup or release.
            width = min(i-a, b-j, period/4, .1*fps)
            sign = int(np.sign(extra))
            for repeat in range(abs(extra)):
                cut = (j if extra > 0 else i) - a + repeat*period
                tail = clock >= cut+width
                source[tail] -= sign*period
                blend[tail] = source[tail]
                turns[tail] += sign
                window = np.abs(clock-cut) < width
                source[window] = (j if extra > 0 else i) + clock[window]-cut
                blend[window] = source[window] - sign*period
                u = .5 + (clock[window]-cut)/(2*width)
                alpha[window] = u*u*(3.-2.*u)
                # The second pose is one planted-foot displacement away.
                turns[window] += sign*alpha[window]

        shift_xy = np.pad(turns, (a, suffix), mode='edge')[:, None] * self.support_shift_xy_cm

        def whole(middle):
            return np.r_[0:a, middle, b+1:frames]
        return (whole(source), whole(blend), np.pad(alpha, (a, suffix)),
                shift_xy, seconds, intervals, extra)
