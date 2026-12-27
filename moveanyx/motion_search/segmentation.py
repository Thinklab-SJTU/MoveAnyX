"""Signal-based phase segmentation for HiPHI object interactions."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bvh import BVHMotion, load_bvh, world_positions


@dataclass(frozen=True)
class InteractionSequence:
    motion_id: str
    directory: Path
    motion: BVHMotion
    joint_names: tuple[str, ...]
    positions_cm: np.ndarray
    object_positions_cm: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class InteractionSegment:
    motion_id: str
    phase: str
    start: int
    end: int
    confidence: float
    cycle: int
    metrics: dict[str, float]

    @property
    def frame_count(self) -> int:
        return self.end - self.start


def load_interaction_sequence(
    directory: str | Path, *, fps: float = 15.0, preserve_bone_lengths: bool = False,
) -> InteractionSequence:
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    motion = load_bvh(directory / "motion_actor.bvh", target_fps=fps)
    names = tuple(joint.name for joint in motion.joints)
    position_map = world_positions(
        motion, names, position_channels_replace_offset=True,
        preserve_bone_lengths=preserve_bone_lengths,
    )
    positions = np.stack([position_map[name] for name in names], axis=1)
    selected = set(int(value) for value in motion.frame_indices)
    rows: list[tuple[float, float, float]] = []
    track = directory / metadata["objects"][0]["trajectory_path"]
    with track.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["frame"]) in selected:
                rows.append((float(row["px"]), float(row["py"]), float(row["pz"])))
    objects = np.asarray(rows, dtype=np.float64) * 100.0
    if len(objects) != len(positions):
        raise ValueError(f"BVH/object-track mismatch: {directory}")
    return InteractionSequence(
        motion_id=str(metadata["motion_id"]), directory=directory, motion=motion,
        joint_names=names, positions_cm=positions, object_positions_cm=objects,
        metadata=metadata,
    )


def _smooth(values: np.ndarray, radius: int = 5) -> np.ndarray:
    if radius <= 0:
        return values.copy()
    kernel = np.ones(radius * 2 + 1, dtype=np.float64) / (radius * 2 + 1)
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _runs(mask: np.ndarray, minimum: int) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= minimum]


def segment_pick_carry_place(sequence: InteractionSequence, *, fps: float = 15.0) -> list[InteractionSegment]:
    """Split repeated ground-pick/carry/place recordings using physical signals.

    Boundaries use object support height, vertical motion, shared actor/object
    translation, and stable hand/object relations.  Each returned cycle has
    lift, carry and lower segments when those phases are observable.
    """
    p = sequence.positions_cm
    o = sequence.object_positions_cm
    idx = {name: sequence.joint_names.index(name) for name in
           ("Hips", "LeftHand", "RightHand")}
    root = p[:, idx["Hips"]]
    left = p[:, idx["LeftHand"]]
    right = p[:, idx["RightHand"]]
    height = _smooth(o[:, 1], radius=max(2, int(fps * 0.2)))
    support = float(np.percentile(height, 5.0))
    upper = float(np.percentile(height, 90.0))
    amplitude = max(upper - support, 1.0)
    normalized = (height - support) / amplitude
    object_speed = np.r_[0.0, np.linalg.norm(np.diff(o[:, (0, 2)], axis=0), axis=1) * fps]
    root_speed = np.r_[0.0, np.linalg.norm(np.diff(root[:, (0, 2)], axis=0), axis=1) * fps]
    shared = (object_speed > 10.0) & (root_speed > 10.0)
    hand_distance = 0.5 * (
        np.linalg.norm(left - o, axis=1) + np.linalg.norm(right - o, axis=1))
    high_runs = _runs(normalized >= 0.68, minimum=max(8, int(fps * 0.6)))
    segments: list[InteractionSegment] = []
    previous_end = 0
    cycle = 0
    for high_start, high_end in high_runs:
        # Use a near-support sample, not the last broad "low" threshold
        # crossing; the latter is already part-way through the lift.
        low_before = np.flatnonzero(normalized[previous_end:high_start] <= 0.08)
        if not len(low_before):
            previous_end = high_end
            continue
        lift_start = max(previous_end, previous_end + int(low_before[-1]) - int(fps * 0.3))
        # Expand to the beginning of the sustained upward motion.
        while lift_start > previous_end + 1 and height[lift_start] - height[lift_start - 1] > 0.15:
            lift_start -= 1
        lift_end = high_start
        after = np.flatnonzero(normalized[high_end:] <= 0.22)
        lower_end = high_end + int(after[0]) if len(after) else high_end
        lower_end = min(lower_end + 1, len(o))
        moving_runs = _runs(shared[high_start:high_end], minimum=max(5, int(fps * 0.4)))
        if moving_runs:
            carry_local = max(moving_runs, key=lambda run: run[1] - run[0])
            carry_start, carry_end = high_start + carry_local[0], high_start + carry_local[1]
        else:
            carry_start, carry_end = high_start, high_end
        stable = float(np.std(hand_distance[carry_start:carry_end]))
        moving_ratio = float(np.mean(shared[carry_start:carry_end]))
        lift_gain = float(height[lift_end] - height[lift_start])
        lower_loss = float(height[high_end - 1] - height[lower_end - 1]) if lower_end > high_end else 0.0
        lift_conf = float(np.clip(0.5 * lift_gain / amplitude + 0.5 * (1.0 - np.std(hand_distance[lift_start:lift_end]) / 80.0), 0.0, 1.0))
        carry_conf = float(np.clip(0.65 * moving_ratio + 0.35 * (1.0 - stable / 50.0), 0.0, 1.0))
        lower_conf = float(np.clip(0.6 * lower_loss / amplitude + 0.4 * (1.0 - np.std(hand_distance[high_end - 1:lower_end]) / 80.0), 0.0, 1.0))
        common = {"support_height_cm": support, "upper_height_cm": upper}
        segments.extend([
            InteractionSegment(sequence.motion_id, "lift", lift_start, lift_end,
                               lift_conf, cycle, {**common, "height_gain_cm": lift_gain}),
            InteractionSegment(sequence.motion_id, "carry", carry_start, carry_end,
                               carry_conf, cycle, {**common, "moving_ratio": moving_ratio,
                                                    "hand_distance_std_cm": stable}),
            InteractionSegment(sequence.motion_id, "lower", high_end - 1, lower_end,
                               lower_conf, cycle, {**common, "height_loss_cm": lower_loss}),
        ])
        cycle += 1
        previous_end = max(previous_end, lower_end)
    return [segment for segment in segments if segment.frame_count >= 3]
