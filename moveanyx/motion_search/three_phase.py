"""Search contact-delimited lift, carry, and placement clips in HiPHI.

Task heights are object-centre heights above the task ground plane. Source
heights are measured from the actor's toe-floor estimate, so a support surface
is never compared with an object centre.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .segmentation import _runs, _smooth, load_interaction_sequence


INDEX_VERSION = "contact_three_phase_v8_lateral_speed"
CARRY_SOURCE_CATEGORIES = (
    "Bringing-carry", "Bringing-lug", "Bringing-hump", "Taking-grab",
    "Cause_motion-lift",
)


def carry_source_categories(values=()):
    """Normalize an explicit carry-family filter; empty means all five families."""
    if isinstance(values, str):
        raise ValueError("source_categories must be a sequence of category names")
    result = tuple(sorted(set(values or CARRY_SOURCE_CATEGORIES)))
    unknown = set(result) - set(CARRY_SOURCE_CATEGORIES)
    if unknown:
        raise ValueError(f"unsupported carry source_categories: {sorted(unknown)}")
    return result


def _source_directories(root, source_categories):
    return sorted(path for category in source_categories
                  for path in root.glob(category + "_*") if path.is_dir())
POSE_NAMES = ("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg",
              "RightLeg", "LeftFoot", "RightFoot", "Neck", "Head",
              "LeftShoulder", "RightShoulder", "LeftArm", "RightArm",
              "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")


def _source_inventory(root: Path, source_categories=("Bringing-carry",)) -> str:
    """Fingerprint available source payloads so a growing library invalidates cache."""
    digest = hashlib.sha256(repr(tuple(sorted(source_categories))).encode("utf-8"))
    for directory in _source_directories(root, source_categories):
        files = [directory / "metadata.json", directory / "motion_actor.bvh"]
        files.extend(sorted((directory / "object_tracks").glob("*.csv")))
        if not all(path.is_file() for path in files[:2]) or len(files) < 3:
            continue
        digest.update(directory.name.encode("utf-8"))
        for path in files:
            stat = path.stat()
            digest.update(path.name.encode("utf-8"))
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True)
class PhaseClip:
    motion_id: str
    directory: str
    cycle: int
    phase: str
    start: int
    end: int
    fps: float
    start_height_cm: float
    carry_height_cm: float
    end_height_cm: float
    horizontal_speed_cm_s: float
    signed_forward_speed_cm_s: float
    path_efficiency: float
    heading_change_degrees: float
    object_forward_start_cm: float
    object_lateral_start_cm: float
    object_forward_end_cm: float
    object_lateral_end_cm: float
    hand_center_distance_cm: float
    start_pose: tuple[float, ...]
    end_pose: tuple[float, ...]
    hand_lateral_separation_cm: float = 0.0
    mirrored: bool = False
    root_displacement_cm: float = 0.0
    root_path_length_cm: float = 0.0
    heading_path_degrees: float = 0.0
    max_heading_step_degrees: float = 0.0
    signed_lateral_speed_cm_s: float = 0.0

    @property
    def duration_seconds(self) -> float:
        return (self.end - self.start) / self.fps

    @property
    def root_net_speed_cm_s(self) -> float:
        return self.root_displacement_cm / max(self.duration_seconds, 1e-9)


@dataclass(frozen=True)
class ThreePhaseCarryQuery:
    start_position_cm: tuple[float, float, float]
    carry_height_cm: float
    end_position_cm: tuple[float, float, float]
    speed_cm_s: float = 80.0
    ground_height_cm: float = 0.0
    object_category: str = "box"
    require_two_hands: bool = True
    allow_virtual_mirror: bool = True
    max_height_adaptation_cm: float = 45.0
    travel_direction: str = "forward"
    object_forward_offset_cm: float = 35.0
    object_lateral_offset_cm: float = 0.0
    hold_direction: str = "bottom"
    object_width_cm: float = 46.0

    def validate(self) -> None:
        if len(self.start_position_cm) != 3 or len(self.end_position_cm) != 3:
            raise ValueError("start and end positions must be XYZ triples")
        values = (*self.start_position_cm, self.carry_height_cm,
                  *self.end_position_cm, self.speed_cm_s,
                  self.ground_height_cm, self.max_height_adaptation_cm,
                  self.object_forward_offset_cm, self.object_lateral_offset_cm,
                  self.object_width_cm)
        if not np.isfinite(values).all():
            raise ValueError("three-phase carry query contains a non-finite value")
        if self.speed_cm_s <= 0 or self.max_height_adaptation_cm < 0:
            raise ValueError("speed must be positive and adaptation non-negative")
        if not self.object_category:
            raise ValueError("object category cannot be empty")
        if self.travel_direction not in {"forward", "backward", "any"}:
            raise ValueError("travel_direction must be forward, backward, or any")
        if self.hold_direction not in {"bottom", "side"}:
            raise ValueError("hold_direction must be bottom or side")
        if self.object_width_cm <= 0:
            raise ValueError("object width must be positive")

    @property
    def heights_cm(self) -> tuple[float, float, float]:
        return (self.start_position_cm[2] - self.ground_height_cm,
                self.carry_height_cm - self.ground_height_cm,
                self.end_position_cm[2] - self.ground_height_cm)


@dataclass(frozen=True)
class ThreePhaseCarryPlan:
    query: ThreePhaseCarryQuery
    lift: PhaseClip
    carry: PhaseClip
    place: PhaseClip
    score: float
    stage_scores: tuple[float, float, float]
    transition_scores: tuple[float, float]


def _canonical_pose(sequence, frame: int) -> tuple[float, ...]:
    names = sequence.joint_names
    joints = sequence.positions_cm[frame, [names.index(n) for n in POSE_NAMES]].copy()
    joints -= joints[0]
    shoulder = joints[11] - joints[10]
    yaw = np.arctan2(shoulder[2], shoulder[0])
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return tuple(float(x) for x in (joints @ rotation.T).ravel())


def segment_three_phases(sequence, fps: float = 15.0) -> list[PhaseClip]:
    names = sequence.joint_names
    poses, obj = sequence.positions_cm, sequence.object_positions_cm
    if len(obj) < 3 * fps:
        return []
    left, right = (poses[:, names.index(name)] for name in ("LeftHand", "RightHand"))
    root = poses[:, names.index("Hips")]
    shoulder_right = (poses[:, names.index("RightShoulder")]
                      - poses[:, names.index("LeftShoulder")]).copy()
    shoulder_right[:, 1] = 0.0
    shoulder_right /= np.maximum(
        np.linalg.norm(shoulder_right, axis=1, keepdims=True), 1e-6)
    # HiPHI BVH uses Y-up. With its left/right shoulder convention, the
    # anatomical forward vector is up cross right. The opposite sign would
    # classify annotated backward walks (e.g. carry_0130) as forward.
    anatomical_forward = np.cross(np.array([0.0, 1.0, 0.0]), shoulder_right)
    object_from_root = obj - root
    object_forward = np.sum(object_from_root * anatomical_forward, axis=1)
    object_lateral = np.sum(object_from_root * shoulder_right, axis=1)
    root_velocity = np.vstack((np.zeros(3), np.diff(root, axis=0) * fps))
    signed_forward_speed = np.sum(root_velocity * anatomical_forward, axis=1)
    signed_lateral_speed = np.sum(root_velocity * shoulder_right, axis=1)
    heading = np.unwrap(np.arctan2(anatomical_forward[:, 2],
                                   anatomical_forward[:, 0]))
    foot = np.minimum(poses[:, names.index("LeftToeBase"), 1],
                      poses[:, names.index("RightToeBase"), 1])
    ground = float(np.percentile(foot, 10))
    hand_distance = _smooth(np.maximum(np.linalg.norm(left-obj, axis=1),
                                       np.linalg.norm(right-obj, axis=1)), radius=3)
    threshold = min(float(np.percentile(hand_distance, 5)) + 15, 55)
    contacts = _runs(hand_distance <= threshold, minimum=int(fps))
    height = _smooth(obj[:, 1], radius=4)
    root_speed = np.r_[0, np.linalg.norm(np.diff(root[:, (0, 2)], axis=0), axis=1)*fps]
    object_speed = np.r_[0, np.linalg.norm(np.diff(obj[:, (0, 2)], axis=0), axis=1)*fps]
    clips: list[PhaseClip] = []
    previous_end = 0
    for cycle, (a, b) in enumerate(contacts):
        if b-a < int(2.5*fps):
            continue
        start_y = float(np.median(height[max(0, a-int(fps/2)):a+1]))
        end_y = float(np.median(height[max(a,b-3):min(len(height),b+int(fps/2))]))
        interior = height[a+int(fps):min(b-int(fps),a+int((b-a)*.8))]
        if len(interior) < 5:
            continue
        carry_y = float(np.median(interior))
        search_end = min(b, a+int(3*fps))
        coupled = (root_speed > 12) & (object_speed > 12)
        near_carry = np.abs(height-carry_y) <= max(4, abs(carry_y-start_y)*.15)
        runs = _runs((coupled & near_carry)[a:search_end],
                     minimum=max(3,int(fps*.3)))
        carry_start = a+runs[0][0] if runs else min(a+int(fps), b-int(fps))
        delta = end_y-carry_y
        place_start = max(carry_start+3,b-int(fps))
        if abs(delta) >= 8:
            toward_end = (height-carry_y)*np.sign(delta)
            begin = carry_start+int(fps/2)
            departures = _runs((toward_end > max(4,abs(delta)*.15))[begin:b],
                               minimum=max(4,int(fps*.4)))
            late = [(begin+u,begin+v) for u,v in departures if begin+v >= b-int(fps)]
            if late:
                place_start = late[0][0]
        place_start = min(max(place_start,carry_start+3),b-3)
        lift_start = max(previous_end,a-int(.9*fps))
        lift_end = max(lift_start+3,carry_start)
        if place_start <= lift_end:
            continue
        for phase,start,end in (("lift",lift_start,lift_end),
                                ("carry",lift_end,place_start),
                                ("place",place_start,b)):
            root_steps = np.diff(root[start:end, (0, 2)], axis=0)
            path_length = float(np.linalg.norm(root_steps, axis=1).sum())
            displacement = float(np.linalg.norm(
                root[end-1, (0, 2)] - root[start, (0, 2)]))
            efficiency = displacement / path_length if path_length > 1 else 0.0
            heading_change = float(np.degrees(heading[end-1] - heading[start]))
            heading_steps = np.abs(np.degrees(np.diff(heading[start:end])))
            # Compare the authored wrist span with the two side faces of the
            # target box. This is invariant under on-demand mirroring and
            # selects a source grip that needs less lateral IK correction.
            hand_span = np.sum((right[start:end] - left[start:end])
                               * shoulder_right[start:end], axis=1)
            clips.append(PhaseClip(
                sequence.motion_id,str(sequence.directory),cycle,phase,start,end,fps,
                start_y-ground,carry_y-ground,end_y-ground,
                float(np.median(object_speed[start:end])),
                float(np.median(signed_forward_speed[start:end])),
                efficiency, heading_change,
                float(object_forward[start]), float(object_lateral[start]),
                float(object_forward[end-1]), float(object_lateral[end-1]),
                float(np.median(hand_distance[a:b])),
                _canonical_pose(sequence,start),_canonical_pose(sequence,end-1),
                float(np.median(np.abs(hand_span))),False,
                displacement,path_length,float(heading_steps.sum()),
                float(heading_steps.max(initial=0.0)),
                signed_lateral_speed_cm_s=float(np.median(signed_lateral_speed[start:end]))))
        previous_end = b
    return clips


def _transition_cost(first: PhaseClip, second: PhaseClip) -> float:
    if (first.motion_id == second.motion_id and first.cycle == second.cycle
            and first.mirrored == second.mirrored and first.end == second.start):
        return 0.0
    a = np.asarray(first.end_pose).reshape(-1,3).copy()
    b = np.asarray(second.start_pose).reshape(-1,3).copy()
    if first.mirrored:
        a = _mirrored_pose(a)
    if second.mirrored:
        b = _mirrored_pose(b)
    return (float(np.median(np.linalg.norm(a-b,axis=1)))/30
            + (0.15 if first.motion_id != second.motion_id else 0.0))


def _mirrored_pose(pose: np.ndarray) -> np.ndarray:
    """Reflect and relabel anatomical sides for a virtual mirrored clip."""
    result = pose.copy()
    result[:, 0] *= -1
    for index, name in enumerate(POSE_NAMES):
        if name.startswith("Left"):
            partner = POSE_NAMES.index("Right" + name[4:])
            result[[index, partner]] = result[[partner, index]]
    return result


class HiPHIThreePhaseSearch:
    """Compact phase index; source BVHs need loading again only on conversion."""

    def __init__(self, clips: list[PhaseClip], category: str = "box"):
        self.clips = clips
        self.category = category

    @classmethod
    def build(cls, hiphi_root: str | Path, *, fps: float = 15,
              category: str = "box", cache_path: str | Path | None = None,
              source_categories=("Bringing-carry",)):
        source_categories = carry_source_categories(source_categories)
        root = Path(hiphi_root) / "motions"
        source_inventory = _source_inventory(root, source_categories)
        if cache_path is not None and Path(cache_path).is_file():
            data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            if (data.get("version") == INDEX_VERSION and data.get("root") == str(root.resolve())
                    and data.get("fps") == fps and data.get("category") == category
                    and data.get("source_inventory") == source_inventory
                    and data.get("source_categories") == list(source_categories)):
                return cls([PhaseClip(**item) for item in data["clips"]],category)
        clips = []
        for directory in _source_directories(root, source_categories):
            metadata = json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
            if (metadata.get("mirrored") or len(metadata.get("objects", [])) != 1
                    or (metadata.get("objects") or [{}])[0]
                    .get("object_category") != category):
                continue
            clips.extend(segment_three_phases(load_interaction_sequence(directory,fps=fps),fps))
        if not clips:
            raise ValueError("no contact-delimited HiPHI carry clips found")
        if cache_path is not None:
            path = Path(cache_path)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps({"version":INDEX_VERSION,"root":str(root.resolve()),
                                        "fps":fps,"category":category,
                                        "source_inventory":source_inventory,
                                        "source_categories":list(source_categories),
                                        "clips":[asdict(item) for item in clips]}),encoding="utf-8")
        return cls(clips,category)

    def search(self, query: ThreePhaseCarryQuery, *, top_k: int = 35) -> ThreePhaseCarryPlan:
        query.validate()
        if query.object_category != self.category:
            raise ValueError(f"index contains {self.category}, not {query.object_category}")
        start,carry,end = query.heights_cm
        travel_seconds = (float(np.linalg.norm(
            np.asarray(query.end_position_cm[:2])
            - np.asarray(query.start_position_cm[:2]))) / query.speed_cm_s)
        ranked: dict[str,list[tuple[float,PhaseClip]]] = {key:[] for key in ("lift","carry","place")}
        for original in self.clips:
            if query.require_two_hands and original.hand_center_distance_cm > 45:
                continue
            for mirrored in ((False,True) if query.allow_virtual_mirror else (False,)):
                clip = replace(original,mirrored=mirrored)
                mirror_cost = 1e-5 if mirrored else 0.0
                lateral_sign = -1.0 if mirrored else 1.0
                side_grip_cost = (abs(clip.hand_lateral_separation_cm
                                      - query.object_width_cm) / 15.0
                                  if query.hold_direction == "side" else 0.0)
                # A straight task route should not inherit a source clip's
                # large torso turn. This matters especially for side grips:
                # rotating shoulders while both palms are fixed to opposite
                # faces destabilizes the elbow plane after retargeting.
                side_heading_cost = (abs(clip.heading_change_degrees) / 45.0
                                     if query.hold_direction == "side" else 0.0)
                side_speed_cost = (abs(clip.horizontal_speed_cm_s-query.speed_cm_s)
                                   / max(query.speed_cm_s, 25.0)
                                   if query.hold_direction == "side" else 0.0)
                if clip.phase == "lift":
                    diffs = (abs(clip.start_height_cm-start),abs(clip.carry_height_cm-carry))
                    score = (diffs[0]/20+diffs[1]/30
                             + abs(lateral_sign*clip.object_lateral_start_cm
                                   - query.object_lateral_offset_cm)/25
                             + abs(clip.object_forward_start_cm
                                   - query.object_forward_offset_cm)/50
                             + side_grip_cost + side_heading_cost + mirror_cost)
                elif clip.phase == "carry":
                    if (query.hold_direction == "side"
                            and clip.duration_seconds < travel_seconds):
                        continue
                    if (query.hold_direction == "side"
                            and abs(clip.horizontal_speed_cm_s-query.speed_cm_s)
                                / query.speed_cm_s > 0.25):
                        continue
                    if (query.travel_direction == "forward"
                            and clip.signed_forward_speed_cm_s < 12):
                        continue
                    if (query.travel_direction == "backward"
                            and clip.signed_forward_speed_cm_s > -12):
                        continue
                    diffs = (abs(clip.carry_height_cm-carry),)
                    score = (diffs[0]/30 + abs(clip.horizontal_speed_cm_s-query.speed_cm_s)
                             /max(query.speed_cm_s,25) + max(1.5-clip.duration_seconds,0)
                             + side_speed_cost
                             + 2.0*(1.0-clip.path_efficiency)
                             + abs(clip.heading_change_degrees)/120.0
                             + (3.0 * max(travel_seconds - clip.duration_seconds, 0.0)
                                if query.hold_direction == "side" else 0.0)
                             + abs(lateral_sign*(clip.object_lateral_start_cm
                                                 + clip.object_lateral_end_cm)/2
                                   - query.object_lateral_offset_cm)/25
                             + abs((clip.object_forward_start_cm
                                    + clip.object_forward_end_cm)/2
                                   - query.object_forward_offset_cm)/50
                             + side_grip_cost + side_heading_cost + mirror_cost)
                else:
                    diffs = (abs(clip.carry_height_cm-carry),abs(clip.end_height_cm-end))
                    score = (diffs[0]/30+diffs[1]/20
                             + abs(lateral_sign*clip.object_lateral_end_cm
                                   - query.object_lateral_offset_cm)/25
                             + abs(clip.object_forward_end_cm
                                   - query.object_forward_offset_cm)/50
                             + side_grip_cost + side_heading_cost + mirror_cost)
                if max(diffs) <= query.max_height_adaptation_cm:
                    ranked[clip.phase].append((score,clip))
        for phase,items in ranked.items():
            items.sort(key=lambda item:item[0])
            ranked[phase] = items[:top_k]
            if not ranked[phase]:
                if query.hold_direction == "side" and phase == "carry":
                    raise ValueError(
                        "no side-carry clip covers the requested travel time "
                        "at a compatible speed and height; split the route or "
                        "add a suitable source motion"
                    )
                raise ValueError(f"no {phase} candidate within height adaptation limit")
        best = None
        for lscore,lift in ranked["lift"]:
            for cscore,walking in ranked["carry"]:
                first = _transition_cost(lift,walking)
                for pscore,place in ranked["place"]:
                    second = _transition_cost(walking,place)
                    total = lscore+cscore+pscore+first+second
                    if best is None or total < best.score:
                        best = ThreePhaseCarryPlan(query,lift,walking,place,total,
                                                   (lscore,cscore,pscore),(first,second))
        assert best is not None
        return best
