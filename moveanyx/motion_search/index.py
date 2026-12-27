"""Near-neighbour motion index for HiPHI carry interactions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .bvh import load_bvh, world_positions
from .model import CarryMotionQuery, MotionMatch, MotionRecord


FEATURE_NAMES = (
    "object_speed_mean_cm_s",
    "root_speed_mean_cm_s",
    "carry_height_cm",
    "side_ratio",
    "hand_object_distance_cm",
    "hand_separation_cm",
    "root_object_distance_cm",
    "object_vertical_range_cm",
    "object_net_path_ratio",
)


def _hold_style(text: str) -> str:
    value = text.lower()
    if "shoulder" in value:
        return "shoulder"
    if "side" in value or "side-step" in value:
        return "side"
    if "chest" in value or "torso" in value:
        return "chest"
    if "low" in value or "ground" in value or "floor" in value:
        return "low"
    if "front" in value:
        return "front"
    return "front"


def _travel_style(text: str) -> str:
    value = text.lower()
    if "side-step" in value or "sideways" in value:
        return "sideways"
    if "loop" in value:
        return "loop"
    if "back and forth" in value or "back-and-forth" in value:
        return "back_forth"
    if "backward" in value:
        return "backward"
    return "forward"


def _load_object_track(path: Path, frame_indices: np.ndarray) -> np.ndarray:
    rows: list[tuple[float, float, float]] = []
    selected = set(int(value) for value in frame_indices)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["frame"]) in selected:
                rows.append((float(row["px"]), float(row["py"]), float(row["pz"])))
    if len(rows) != len(frame_indices):
        raise ValueError(f"object track and BVH sample mismatch: {path}")
    return np.asarray(rows, dtype=np.float64)


def _horizontal_speed(points: np.ndarray, dt: np.ndarray) -> np.ndarray:
    horizontal = points[:, (0, 2)]
    return np.linalg.norm(np.diff(horizontal, axis=0), axis=1) / np.maximum(dt, 1e-6)


def _extract_features(directory: Path, metadata: dict) -> dict[str, float]:
    motion = load_bvh(directory / "motion_actor.bvh", target_fps=15.0)
    joint_names = ("Hips", "LeftHand", "RightHand", "LeftShoulder", "RightShoulder")
    joints = world_positions(motion, joint_names, position_channels_replace_offset=True)
    object_info = metadata["objects"][0]
    object_positions = _load_object_track(directory / object_info["trajectory_path"], motion.frame_indices)
    # HiPHI BVH uses centimetres while object trajectories use metres.
    root = joints["Hips"] / 100.0
    left_hand = joints["LeftHand"] / 100.0
    right_hand = joints["RightHand"] / 100.0
    left_shoulder = joints["LeftShoulder"] / 100.0
    right_shoulder = joints["RightShoulder"] / 100.0
    times = motion.frame_indices.astype(np.float64) * motion.frame_time
    dt = np.diff(times)
    left_distance = np.linalg.norm(left_hand - object_positions, axis=1)
    right_distance = np.linalg.norm(right_hand - object_positions, axis=1)
    combined = left_distance + right_distance
    sample_count = max(10, int(round(combined.size * 0.35)))
    contact_indices = np.argpartition(combined, min(sample_count, combined.size) - 1)[:sample_count]
    contact_indices.sort()

    shoulder_right = right_shoulder - left_shoulder
    shoulder_right[:, 1] = 0.0
    shoulder_right /= np.maximum(np.linalg.norm(shoulder_right, axis=1, keepdims=True), 1e-8)
    world_up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), shoulder_right.shape)
    forward = np.cross(shoulder_right, world_up)
    object_relative = object_positions - root
    lateral = np.abs(np.sum(object_relative * shoulder_right, axis=1))
    frontal = np.abs(np.sum(object_relative * forward, axis=1))
    side_ratio = lateral / np.maximum(lateral + frontal, 1e-6)

    object_speed = _horizontal_speed(object_positions, dt) * 100.0
    root_speed = _horizontal_speed(root, dt) * 100.0
    # Long HiPHI recordings include approach, pickup, set-down, and pauses.
    # Estimate carry speed from frames where both actor and object translate.
    active_speed = (object_speed >= 10.0) & (root_speed >= 10.0)
    if int(np.count_nonzero(active_speed)) < 5:
        active_speed = object_speed >= np.percentile(object_speed, 65.0)
    object_steps = np.linalg.norm(np.diff(object_positions[:, (0, 2)], axis=0), axis=1)
    path_length = float(object_steps.sum())
    net_distance = float(np.linalg.norm(object_positions[-1, (0, 2)] - object_positions[0, (0, 2)]))
    return {
        "object_speed_mean_cm_s": float(np.median(object_speed[active_speed])),
        "root_speed_mean_cm_s": float(np.median(root_speed[active_speed])),
        "carry_height_cm": float(np.median((object_positions[:, 1] - root[:, 1])[contact_indices]) * 100.0),
        "side_ratio": float(np.median(side_ratio[contact_indices])),
        "hand_object_distance_cm": float(np.median((left_distance + right_distance)[contact_indices]) * 50.0),
        "hand_separation_cm": float(np.median(np.linalg.norm(left_hand - right_hand, axis=1)[contact_indices]) * 100.0),
        "root_object_distance_cm": float(np.median(np.linalg.norm(object_relative[:, (0, 2)], axis=1)[contact_indices]) * 100.0),
        "object_vertical_range_cm": float(np.ptp(object_positions[:, 1]) * 100.0),
        "object_net_path_ratio": net_distance / max(path_length, 1e-6),
    }


class HiPHICarryMotionIndex:
    """A standardized cKDTree plus semantic penalties for carry retrieval."""

    def __init__(self, records: list[MotionRecord]):
        if not records:
            raise ValueError("motion index needs at least one record")
        self.records = records
        self.matrix = np.asarray(
            [[record.features[name] for name in FEATURE_NAMES] for record in records],
            dtype=np.float64,
        )
        self.mean = self.matrix.mean(axis=0)
        self.scale = self.matrix.std(axis=0)
        self.scale[self.scale < 1e-6] = 1.0
        self.normalized = (self.matrix - self.mean) / self.scale
        self.tree = cKDTree(self.normalized)

    @classmethod
    def build(cls, hiphi_root: str | Path, *, frame_lu: str = "Bringing-carry") -> "HiPHICarryMotionIndex":
        root = Path(hiphi_root)
        records: list[MotionRecord] = []
        for directory in sorted((root / "motions").iterdir()):
            metadata_path = directory / "metadata.json"
            if not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("frame_lu") != frame_lu or metadata.get("mirrored"):
                continue
            objects = metadata.get("objects") or []
            if not objects:
                continue
            text = str(metadata.get("text_annotation", ""))
            records.append(MotionRecord(
                motion_id=str(metadata["motion_id"]),
                directory=directory,
                object_category=str(objects[0].get("object_category", "unknown")),
                text_annotation=text,
                hold_style=_hold_style(text),
                travel_style=_travel_style(text),
                duration_seconds=float(metadata.get("duration_sec", 0.0)),
                actor_height_cm=float((metadata.get("actor_metadata") or {}).get("height_cm", 0.0)),
                features=_extract_features(directory, metadata),
            ))
        return cls(records)

    def search(self, query: CarryMotionQuery) -> list[MotionMatch]:
        query.validate()
        candidates = [
            index for index, record in enumerate(self.records)
            if record.object_category == query.object_category
            and (query.hold_style == "any" or record.hold_style == query.hold_style)
            and (query.travel_style == "any" or record.travel_style == query.travel_style)
        ]
        if not candidates:
            return []
        query_values = self.mean.copy()
        query_values[FEATURE_NAMES.index("object_speed_mean_cm_s")] = query.speed_cm_per_second
        query_values[FEATURE_NAMES.index("root_speed_mean_cm_s")] = query.speed_cm_per_second
        query_values[FEATURE_NAMES.index("carry_height_cm")] = query.carry_height_cm
        if query.hold_style != "any":
            query_values[FEATURE_NAMES.index("side_ratio")] = 0.85 if query.hold_style == "side" else 0.15
        normalized_query = (query_values - self.mean) / self.scale
        # cKDTree provides the global near-neighbour order. Semantic and object
        # constraints are hard filters; they cannot be traded away by a small
        # pose/trajectory distance.
        tree_distances, tree_indices = self.tree.query(
            normalized_query, k=len(self.records)
        )
        tree_distances = np.atleast_1d(tree_distances)
        tree_indices = np.atleast_1d(tree_indices)
        candidate_set = set(candidates)
        matches: list[MotionMatch] = []
        for tree_distance, record_index in zip(tree_distances, tree_indices):
            record_index = int(record_index)
            if record_index not in candidate_set:
                continue
            record = self.records[record_index]
            feature_distance = float(tree_distance)
            matches.append(MotionMatch(
                record=record,
                feature_distance=feature_distance,
                semantic_penalty=0.0,
                distance=feature_distance,
            ))
            if len(matches) >= query.top_k:
                break
        return matches[:query.top_k]

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": FEATURE_NAMES,
            "records": [
                {
                    "motion_id": record.motion_id,
                    "directory": str(record.directory),
                    "object_category": record.object_category,
                    "text_annotation": record.text_annotation,
                    "hold_style": record.hold_style,
                    "travel_style": record.travel_style,
                    "duration_seconds": record.duration_seconds,
                    "actor_height_cm": record.actor_height_cm,
                    "features": record.features,
                }
                for record in self.records
            ],
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
