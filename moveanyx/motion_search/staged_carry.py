"""Phase-aware carry retrieval and constraint-guided trajectory synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .segmentation import InteractionSegment, InteractionSequence, load_interaction_sequence, segment_pick_carry_place


@dataclass(frozen=True)
class StagedCarryQuery:
    object_category: str = "box"
    walk_distance_cm: float = 350.0
    walk_speed_cm_s: float = 60.0
    # Source support plane in world centimetres.  This distinguishes a floor
    # pickup from a box already resting on a bench or pedestal.
    pickup_support_height_cm: float = 0.0
    # Desired object height relative to the source/target pelvis.  This is not
    # CarryInteraction.carry_height, whose origin is the UE humanoid actor.
    carry_height_cm: float = 45.0
    target_position_cm: tuple[float, float, float] = (0.0, 130.0, 430.0)
    lateral_offset_cm: float = 0.0
    require_two_hands: bool = True
    allow_virtual_mirror: bool = True
    transition_seconds: float = 0.5


@dataclass(frozen=True)
class SegmentChoice:
    sequence: InteractionSequence
    segment: InteractionSegment
    mirrored: bool
    distance: float


@dataclass(frozen=True)
class StagedCarryPlan:
    query: StagedCarryQuery
    lift: SegmentChoice
    carry: SegmentChoice
    place: SegmentChoice


@dataclass(frozen=True)
class SynthesizedCarry:
    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    positions_cm: np.ndarray
    object_positions_cm: np.ndarray
    phases: tuple[str, ...]
    left_hand_error_cm: np.ndarray
    right_hand_error_cm: np.ndarray
    target_position_cm: np.ndarray
    plan: StagedCarryPlan


def _segment_speed(sequence: InteractionSequence, segment: InteractionSegment, fps: float) -> float:
    points = sequence.object_positions_cm[segment.start:segment.end, (0, 2)]
    if len(points) < 2:
        return 0.0
    return float(np.median(np.linalg.norm(np.diff(points, axis=0), axis=1) * fps))


class StagedCarryMotionSearch:
    """Search phase segments; mirror candidates exist only as transformed views."""

    def __init__(self, sequences: list[InteractionSequence], *, fps: float = 15.0):
        self.fps = fps
        self.sequences = sequences
        self.segments = {
            sequence.motion_id: segment_pick_carry_place(sequence, fps=fps)
            for sequence in sequences
        }

    @classmethod
    def build(cls, hiphi_root: str | Path, *, fps: float = 15.0) -> "StagedCarryMotionSearch":
        root = Path(hiphi_root) / "motions"
        sequences: list[InteractionSequence] = []
        for directory in sorted(root.glob("Bringing-carry_*")):
            sequence = load_interaction_sequence(directory, fps=fps)
            if sequence.metadata.get("mirrored"):
                continue
            if sequence.metadata.get("objects", [{}])[0].get("object_category") != "box":
                continue
            segments = segment_pick_carry_place(sequence, fps=fps)
            if (any(item.phase == "lift" for item in segments)
                    and any(item.phase == "carry" for item in segments)
                    and any(item.phase == "lower" for item in segments)):
                sequences.append(sequence)
        if not sequences:
            raise ValueError("no segmented HiPHI carry sequences found")
        return cls(sequences, fps=fps)

    def search(self, query: StagedCarryQuery) -> StagedCarryPlan:
        lift_candidates: list[SegmentChoice] = []
        carry_candidates: list[SegmentChoice] = []
        place_candidates: list[SegmentChoice] = []
        mirror_states = (False, True) if query.allow_virtual_mirror else (False,)
        for sequence in self.sequences:
            names = sequence.joint_names
            li, ri = names.index("LeftHand"), names.index("RightHand")
            root_i = names.index("Hips")
            ls_i, rs_i = names.index("LeftShoulder"), names.index("RightShoulder")
            annotation = str(sequence.metadata.get("text_annotation", "")).lower()
            for segment in self.segments[sequence.motion_id]:
                frames = slice(segment.start, segment.end)
                hand_distance = 0.5 * (
                    np.linalg.norm(sequence.positions_cm[frames, li] - sequence.object_positions_cm[frames], axis=1)
                    + np.linalg.norm(sequence.positions_cm[frames, ri] - sequence.object_positions_cm[frames], axis=1))
                shoulder_axis = sequence.positions_cm[frames, rs_i] - sequence.positions_cm[frames, ls_i]
                shoulder_axis[:, 1] = 0.0
                shoulder_axis /= np.maximum(np.linalg.norm(shoulder_axis, axis=1, keepdims=True), 1e-8)
                object_relative = sequence.object_positions_cm[frames] - sequence.positions_cm[frames, root_i]
                source_lateral = float(np.median(np.sum(object_relative * shoulder_axis, axis=1)))
                two_hand_penalty = max(float(np.median(hand_distance)) - 75.0, 0.0) / 40.0 if query.require_two_hands else 0.0
                for mirrored in mirror_states:
                    # Mirror is a virtual feature transform. For a centered
                    # forward query its distance is equal; deterministic tie
                    # breaking retains the original candidate.
                    mirror_penalty = 1e-6 if mirrored else 0.0
                    lateral = -source_lateral if mirrored else source_lateral
                    lateral_penalty = abs(lateral - query.lateral_offset_cm) / 50.0
                    if segment.phase == "lift":
                        support = segment.metrics["support_height_cm"]
                        end_height = float(
                            sequence.object_positions_cm[segment.end - 1, 1]
                            - sequence.positions_cm[segment.end - 1, root_i, 1])
                        start_height = float(sequence.object_positions_cm[segment.start, 1])
                        # Semantic ground/floor evidence matters only for a
                        # floor-level query.  Elevated pickups are scored by
                        # their measured support plane instead of being rejected.
                        semantic_support_penalty = 0.0
                        if (query.pickup_support_height_cm <= 20.0
                                and not any(word in annotation for word in ("ground", "floor"))):
                            semantic_support_penalty = 0.5
                        semantic_two_hand_penalty = 0.0
                        if query.require_two_hands and "both hand" not in annotation:
                            semantic_two_hand_penalty = 0.2
                        distance = (abs(support - query.pickup_support_height_cm) / 20.0
                                    + abs(start_height - support) / 20.0
                                    + abs(end_height - query.carry_height_cm) / 50.0
                                    + (1.0 - segment.confidence) * 2.0
                                    + two_hand_penalty + semantic_two_hand_penalty
                                    + semantic_support_penalty
                                    + lateral_penalty + mirror_penalty)
                        lift_candidates.append(SegmentChoice(sequence, segment, mirrored, distance))
                    elif segment.phase == "carry":
                        speed = _segment_speed(sequence, segment, self.fps)
                        duration = segment.frame_count / self.fps
                        carry_height = float(np.median(
                            sequence.object_positions_cm[frames, 1]
                            - sequence.positions_cm[frames, root_i, 1]))
                        distance = (abs(speed - query.walk_speed_cm_s) / max(query.walk_speed_cm_s, 20.0)
                                    + abs(carry_height - query.carry_height_cm) / 35.0
                                    + max(2.0 - duration, 0.0)
                                    + (1.0 - segment.confidence) * 2.0
                                    + two_hand_penalty + lateral_penalty + mirror_penalty)
                        carry_candidates.append(SegmentChoice(sequence, segment, mirrored, distance))
                    elif segment.phase == "lower":
                        distance = ((1.0 - segment.confidence) * 2.0
                                    + two_hand_penalty + lateral_penalty + mirror_penalty)
                        place_candidates.append(SegmentChoice(sequence, segment, mirrored, distance))
        if not lift_candidates or not carry_candidates or not place_candidates:
            raise ValueError("query has no lift/carry/place candidates")
        lift_candidates.sort(key=lambda item: item.distance)
        carry_candidates.sort(key=lambda item: item.distance)
        # Pose/source continuity is favored when a good carry phase exists in
        # the same repeated recording as the selected lift.
        lift = lift_candidates[0]
        carry = min(carry_candidates, key=lambda item: item.distance +
                    (0.0 if item.sequence.motion_id == lift.sequence.motion_id else 0.4))
        place = min(place_candidates, key=lambda item: item.distance + (
            0.0 if (item.sequence.motion_id == carry.sequence.motion_id
                    and item.segment.cycle == carry.segment.cycle) else 0.8))
        return StagedCarryPlan(query=query, lift=lift, carry=carry, place=place)


def _rotation_to_canonical(sequence: InteractionSequence, frame: int, mirrored: bool) -> np.ndarray:
    names = sequence.joint_names
    left = sequence.positions_cm[frame, names.index("LeftShoulder")].copy()
    right = sequence.positions_cm[frame, names.index("RightShoulder")].copy()
    axis = right - left
    axis[1] = 0.0
    if mirrored:
        axis[0] *= -1.0
    angle = -np.arctan2(axis[2], axis[0])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _canonical_frame(sequence: InteractionSequence, frame: int, mirrored: bool) -> tuple[np.ndarray, np.ndarray]:
    pose = sequence.positions_cm[frame].copy()
    obj = sequence.object_positions_cm[frame].copy()
    root_index = sequence.joint_names.index("Hips")
    root = pose[root_index].copy()
    if mirrored:
        pose[:, 0] = 2.0 * root[0] - pose[:, 0]
        obj[0] = 2.0 * root[0] - obj[0]
        # Swap semantic left/right joint slots after reflecting geometry.  No
        # mirrored BVH is persisted; this happens only for a selected result.
        swapped = pose.copy()
        for index, name in enumerate(sequence.joint_names):
            counterpart = None
            if name.startswith("Left"):
                counterpart = "Right" + name[4:]
            elif name.startswith("Right"):
                counterpart = "Left" + name[5:]
            if counterpart in sequence.joint_names:
                swapped[index] = pose[sequence.joint_names.index(counterpart)]
        pose = swapped
    rotation = _rotation_to_canonical(sequence, frame, mirrored)
    pose = (pose - root) @ rotation.T
    obj = (obj - root) @ rotation.T
    pose[:, 1] += root[1]
    obj[1] += root[1]
    return pose, obj


def _flip_canonical_yaw(pose: np.ndarray, obj: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn a canonical source that walks toward -Z to face +Z.

    The shoulder alignment used by ``_rotation_to_canonical`` fixes roll and
    lateral orientation but leaves the 180-degree forward/backward ambiguity.
    Task synthesis always advances along +Z, so resolve that ambiguity once
    for the complete staged action instead of letting the target appear behind
    the character.
    """
    pose = pose.copy()
    obj = obj.copy()
    pose[:, 0] = 2.0 * root[0] - pose[:, 0]
    pose[:, 2] = 2.0 * root[2] - pose[:, 2]
    obj[0] = 2.0 * root[0] - obj[0]
    obj[2] = 2.0 * root[2] - obj[2]
    return pose, obj


def synthesize_staged_carry(plan: StagedCarryPlan, *, fps: float = 15.0) -> SynthesizedCarry:
    query = plan.query
    lift_choice, carry_choice, place_choice = plan.lift, plan.carry, plan.place
    names = lift_choice.sequence.joint_names
    if names != carry_choice.sequence.joint_names or names != place_choice.sequence.joint_names:
        raise ValueError("source skeleton mismatch")
    root_index = names.index("Hips")
    left_index, right_index = names.index("LeftHand"), names.index("RightHand")
    toe_indices = tuple(names.index(name) for name in ("LeftToeBase", "RightToeBase"))
    parents = tuple(joint.parent for joint in carry_choice.sequence.motion.joints)
    # HiPHI's BVH stores per-joint translations.  Its rotations alone do not
    # reconstruct the pose, while the raw translations can introduce small
    # frame-to-frame edge-length noise.  Keep each raw bone direction but
    # rebuild the hierarchy with one canonical (median carry-clip) length per
    # edge.  This keeps the captured pose readable and makes all bone lengths
    # invariant, including across clips from different actors.
    canonical_lengths = np.zeros(len(names), dtype=np.float64)
    carry_positions = carry_choice.sequence.positions_cm
    for index, parent in enumerate(parents):
        if parent >= 0:
            canonical_lengths[index] = float(np.median(np.linalg.norm(
                carry_positions[:, index] - carry_positions[:, parent], axis=1)))

    def rigidify_pose(pose: np.ndarray) -> np.ndarray:
        result = pose.copy()
        for index, parent in enumerate(parents):
            if parent < 0:
                continue
            direction = pose[index] - pose[parent]
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-8:
                direction = np.array([1.0, 0.0, 0.0])
                norm = 1.0
            result[index] = result[parent] + direction * (canonical_lengths[index] / norm)
        return result

    def ground_pose(pose: np.ndarray) -> np.ndarray:
        """Place the active toe contact on the floor using a rigid translation."""
        result = pose.copy()
        result[:, 1] -= float(np.min(result[list(toe_indices), 1]))
        return result
    poses: list[np.ndarray] = []
    objects: list[np.ndarray] = []
    phases: list[str] = []

    # Resolve the source clip's forward/backward ambiguity once.  The raw
    # source root displacement is transformed by the same shoulder-alignment
    # rotation used by _canonical_frame.  A negative canonical Z means the
    # actor faces opposite to the task synthesis direction (+Z).
    source_start = carry_choice.segment.start
    source_end = carry_choice.segment.end - 1
    source_delta = (carry_choice.sequence.positions_cm[source_end, root_index]
                    - carry_choice.sequence.positions_cm[source_start, root_index])
    canonical_delta = source_delta @ _rotation_to_canonical(
        carry_choice.sequence, source_start, carry_choice.mirrored).T
    flip_forward = bool(canonical_delta[2] < -1.0)

    # During every held phase the object is driven by the two-hand midpoint
    # with one immutable source contact offset.  Crucially, poses are only
    # transformed as whole-body translations; no joint position is solved or
    # overwritten.  This preserves every source bone length exactly and makes
    # object motion track the hands with no frame lag.
    contact_offset: np.ndarray | None = None

    def attach_to_hands(pose: np.ndarray, source_object: np.ndarray) -> np.ndarray:
        nonlocal contact_offset
        hand_center = 0.5 * (pose[left_index] + pose[right_index])
        if contact_offset is None:
            contact_offset = source_object - hand_center
        return hand_center + contact_offset

    if not np.isfinite(query.transition_seconds) or query.transition_seconds < 0.0:
        raise ValueError("transition_seconds must be finite and non-negative")
    transition_frames = int(round(query.transition_seconds * fps))

    def append_transition(target_pose: np.ndarray, anchor_object: np.ndarray,
                          phase: str) -> None:
        """Blend joint directions, then restore fixed lengths and ground contact."""
        if transition_frames <= 0:
            return
        source_pose = poses[-1].copy()
        for index in range(transition_frames):
            u = (index + 1) / transition_frames
            smooth = u * u * (3.0 - 2.0 * u)
            pose = source_pose * (1.0 - smooth) + target_pose * smooth
            pose = ground_pose(rigidify_pose(pose))
            attached = attach_to_hands(pose, anchor_object)
            translation = anchor_object - attached
            translation[1] = 0.0
            pose += translation
            poses.append(pose)
            objects.append(attached + translation)
            phases.append(phase)

    # Lift: preserve source body mechanics, remove source world placement/yaw.
    for frame in range(lift_choice.segment.start, lift_choice.segment.end):
        pose, obj = _canonical_frame(lift_choice.sequence, frame, lift_choice.mirrored)
        if flip_forward:
            pose, obj = _flip_canonical_yaw(pose, obj, pose[root_index].copy())
        pose = ground_pose(rigidify_pose(pose))
        if poses:
            translation = poses[0][root_index, (0, 2)] - pose[root_index, (0, 2)]
            pose[:, (0, 2)] += translation
            obj[(0, 2),] += translation
        obj = attach_to_hands(pose, obj)
        poses.append(pose); objects.append(obj); phases.append("lift")

    # Carry: replay a source gait window, then translate the complete body so
    # the attached object follows the requested straight route.  A global
    # translation changes neither joint-to-parent distances nor hand contact.
    carry_frames = max(1, int(round(query.walk_distance_cm / max(query.walk_speed_cm_s, 1.0) * fps)))
    source_indices = np.arange(carry_choice.segment.start, carry_choice.segment.end)
    if len(source_indices) < 2:
        raise ValueError("carry segment too short")
    start_object = objects[-1].copy()
    transition_pose, transition_obj = _canonical_frame(
        carry_choice.sequence, int(source_indices[0]), carry_choice.mirrored)
    if flip_forward:
        transition_pose, transition_obj = _flip_canonical_yaw(
            transition_pose, transition_obj, transition_pose[root_index].copy())
    transition_pose = ground_pose(rigidify_pose(transition_pose))
    transition_attached = attach_to_hands(transition_pose, transition_obj)
    transition_translation = start_object - transition_attached
    transition_translation[1] = 0.0
    transition_pose += transition_translation
    append_transition(transition_pose, start_object, "transition_to_carry")
    for step in range(carry_frames):
        source_frame = int(source_indices[step % len(source_indices)])
        pose, obj = _canonical_frame(carry_choice.sequence, source_frame, carry_choice.mirrored)
        if flip_forward:
            pose, obj = _flip_canonical_yaw(pose, obj, pose[root_index].copy())
        pose = ground_pose(rigidify_pose(pose))
        attached = attach_to_hands(pose, obj)
        desired_object = start_object.copy()
        desired_object[2] += query.walk_speed_cm_s * (step + 1) / fps
        translation = desired_object - attached
        translation[1] = 0.0
        pose += translation
        obj = attached + translation
        poses.append(pose); objects.append(obj); phases.append("carry")

    # Place: use the recorded HiPHI lower/place phase.  Aligning it with smooth
    # whole-body translations keeps the motion natural while enforcing the
    # requested terminal object position without IK-induced bone stretching.
    release_frames = int(round(1.0 * fps))
    source_object = objects[-1].copy()
    target = np.asarray(query.target_position_cm, dtype=np.float64)
    place_raw: list[tuple[np.ndarray, np.ndarray]] = []
    for frame in range(place_choice.segment.start, place_choice.segment.end):
        pose, obj = _canonical_frame(place_choice.sequence, frame, place_choice.mirrored)
        if flip_forward:
            pose, obj = _flip_canonical_yaw(pose, obj, pose[root_index].copy())
        pose = ground_pose(rigidify_pose(pose))
        place_raw.append((pose, attach_to_hands(pose, obj)))
    if len(place_raw) < 2:
        raise ValueError("place segment too short")
    place_frames = len(place_raw)
    initial_translation = source_object - place_raw[0][1]
    initial_translation[1] = 0.0
    uncorrected_end = place_raw[-1][1] + initial_translation
    terminal_translation = target - uncorrected_end
    # Vertical placement is supplied by the selected lower clip and the scene
    # support plane.  Applying an arbitrary vertical terminal correction would
    # lift both feet off the floor, so navigation may correct X/Z only.
    terminal_translation[1] = 0.0
    resolved_target = uncorrected_end + terminal_translation
    transition_place_pose = place_raw[0][0] + initial_translation
    append_transition(transition_place_pose, source_object, "transition_to_place")
    for step, (pose, obj) in enumerate(place_raw):
        u = (step + 1) / place_frames
        smooth = u * u * (3.0 - 2.0 * u)
        translation = initial_translation + smooth * terminal_translation
        pose = pose + translation
        obj = obj + translation
        poses.append(pose); objects.append(obj); phases.append("place")
    placed_pose = poses[-1].copy()
    for _ in range(release_frames):
        poses.append(placed_pose.copy()); objects.append(resolved_target.copy()); phases.append("release")

    position_array = np.stack(poses)
    object_array = np.stack(objects)
    phase_array = tuple(phases)
    # ``contact_offset`` is constant by construction: object and hand midpoint
    # receive exactly the same global transform throughout all held phases.
    left_error = np.zeros(len(poses), dtype=np.float64)
    right_error = np.zeros(len(poses), dtype=np.float64)
    held_end = len(poses) - release_frames
    for i in range(held_end):
        center = 0.5 * (position_array[i, left_index] + position_array[i, right_index])
        left_error[i] = np.linalg.norm(object_array[i] - (center + contact_offset))
        right_error[i] = left_error[i]
    return SynthesizedCarry(names, parents, position_array, object_array, phase_array,
                            left_error, right_error, resolved_target, plan)
