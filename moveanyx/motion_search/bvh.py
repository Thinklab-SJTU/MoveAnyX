"""Small BVH reader used by the HiPHI motion-search indexer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BVHJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: tuple[str, ...]
    channel_start: int


@dataclass(frozen=True)
class BVHMotion:
    joints: tuple[BVHJoint, ...]
    frame_indices: np.ndarray
    frame_time: float
    channels: np.ndarray

    def joint_index(self, name: str) -> int:
        for index, joint in enumerate(self.joints):
            if joint.name == name:
                return index
        raise KeyError(f"BVH joint not found: {name}")


def load_bvh(path: str | Path, *, target_fps: float = 15.0) -> BVHMotion:
    """Read a BVH and retain frames near ``target_fps`` for feature indexing."""
    path = Path(path)
    joints: list[dict] = []
    block_stack: list[int | None] = []
    pending_joint: int | None = None
    pending_end_site = False
    channel_count = 0
    frame_count = 0
    frame_time = 0.0
    motion_lines: list[np.ndarray] = []

    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(("ROOT ", "JOINT ")):
                parent = next((value for value in reversed(block_stack) if value is not None), -1)
                pending_joint = len(joints)
                joints.append({
                    "name": line.split(maxsplit=1)[1],
                    "parent": parent,
                    "offset": np.zeros(3, dtype=np.float64),
                    "channels": (),
                    "channel_start": channel_count,
                })
                pending_end_site = False
                continue
            if line == "End Site":
                pending_end_site = True
                pending_joint = None
                continue
            if line == "{":
                block_stack.append(None if pending_end_site else pending_joint)
                pending_joint = None
                pending_end_site = False
                continue
            if line == "}":
                if block_stack:
                    block_stack.pop()
                continue
            if line.startswith("OFFSET ") and block_stack and block_stack[-1] is not None:
                joints[block_stack[-1]]["offset"] = np.asarray(
                    [float(value) for value in line.split()[1:4]], dtype=np.float64
                )
                continue
            if line.startswith("CHANNELS ") and block_stack and block_stack[-1] is not None:
                fields = line.split()
                count = int(fields[1])
                channels = tuple(fields[2:2 + count])
                index = block_stack[-1]
                joints[index]["channels"] = channels
                joints[index]["channel_start"] = channel_count
                channel_count += count
                continue
            if line == "MOTION":
                break

        frames_line = next(handle).strip()
        time_line = next(handle).strip()
        if not frames_line.startswith("Frames:") or not time_line.startswith("Frame Time:"):
            raise ValueError(f"invalid BVH motion header: {path}")
        frame_count = int(frames_line.split(":", 1)[1])
        frame_time = float(time_line.split(":", 1)[1])
        source_fps = 1.0 / frame_time
        stride = max(1, int(round(source_fps / target_fps)))
        retained_indices: list[int] = []
        for frame_index, raw in enumerate(handle):
            if frame_index % stride != 0 and frame_index != frame_count - 1:
                continue
            values = np.fromstring(raw, sep=" ", dtype=np.float64)
            if values.size != channel_count:
                raise ValueError(
                    f"BVH frame {frame_index} has {values.size} values; expected {channel_count}"
                )
            retained_indices.append(frame_index)
            motion_lines.append(values)

    if not motion_lines:
        raise ValueError(f"BVH has no motion frames: {path}")
    immutable_joints = tuple(
        BVHJoint(
            name=item["name"],
            parent=item["parent"],
            offset=item["offset"],
            channels=item["channels"],
            channel_start=item["channel_start"],
        )
        for item in joints
    )
    return BVHMotion(
        joints=immutable_joints,
        frame_indices=np.asarray(retained_indices, dtype=np.int64),
        frame_time=frame_time,
        channels=np.stack(motion_lines),
    )


def _axis_rotation(axis: str, degrees: np.ndarray) -> np.ndarray:
    radians = np.deg2rad(degrees)
    cosine = np.cos(radians)
    sine = np.sin(radians)
    result = np.zeros((degrees.size, 3, 3), dtype=np.float64)
    if axis == "X":
        result[:, 0, 0] = 1.0
        result[:, 1, 1] = cosine
        result[:, 1, 2] = -sine
        result[:, 2, 1] = sine
        result[:, 2, 2] = cosine
    elif axis == "Y":
        result[:, 1, 1] = 1.0
        result[:, 0, 0] = cosine
        result[:, 0, 2] = sine
        result[:, 2, 0] = -sine
        result[:, 2, 2] = cosine
    elif axis == "Z":
        result[:, 2, 2] = 1.0
        result[:, 0, 0] = cosine
        result[:, 0, 1] = -sine
        result[:, 1, 0] = sine
        result[:, 1, 1] = cosine
    else:
        raise ValueError(f"unknown rotation axis: {axis}")
    return result


def world_positions(
    motion: BVHMotion,
    joint_names: tuple[str, ...],
    *,
    position_channels_replace_offset: bool = False,
    preserve_bone_lengths: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate BVH world positions in centimetres.

    HiPHI stores complete local translations in every joint's XYZ position
    channels. For that source, adding OFFSET again doubles bone lengths.
    Generic BVH keeps the default additive interpretation.  ``preserve_bone_lengths``
    keeps root translation but ignores non-root XYZ position channels, rebuilding
    every child from its static BVH OFFSET and rotations.  It is useful when a
    source stores noisy per-joint translations but the result must be a rigid
    skeleton visualization.
    """
    frame_count = motion.channels.shape[0]
    joint_count = len(motion.joints)
    positions = np.zeros((frame_count, joint_count, 3), dtype=np.float64)
    rotations = np.broadcast_to(np.eye(3), (frame_count, joint_count, 3, 3)).copy()
    for joint_index, joint in enumerate(motion.joints):
        translation = np.broadcast_to(joint.offset, (frame_count, 3)).copy()
        if position_channels_replace_offset and all(
            f"{axis}position" in joint.channels for axis in "XYZ"
        ):
            translation[:] = 0.0
        local_rotation = np.broadcast_to(np.eye(3), (frame_count, 3, 3)).copy()
        for channel_offset, channel in enumerate(joint.channels):
            values = motion.channels[:, joint.channel_start + channel_offset]
            if channel.endswith("position"):
                if not (preserve_bone_lengths and joint.parent >= 0):
                    translation[:, "XYZ".index(channel[0])] += values
            elif channel.endswith("rotation"):
                local_rotation = local_rotation @ _axis_rotation(channel[0], values)
        if joint.parent < 0:
            positions[:, joint_index] = translation
            rotations[:, joint_index] = local_rotation
        else:
            parent_rotation = rotations[:, joint.parent]
            positions[:, joint_index] = (
                positions[:, joint.parent]
                + np.einsum("nij,nj->ni", parent_rotation, translation)
            )
            rotations[:, joint_index] = parent_rotation @ local_rotation
    return {name: positions[:, motion.joint_index(name)] for name in joint_names}
