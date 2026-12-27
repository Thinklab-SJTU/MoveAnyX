"""Retrieve complete HiPHI interactions for HOI Nav from original recordings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from itertools import islice

import json
import math
from pathlib import Path
from typing import Callable, Iterator, Sequence

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from moveanyx.contact.object_surface import TriangleSurface
from moveanyx.interactions.constraints import HoiContactStrategy
from moveanyx.hoi.model import HoiNavMotionPlan, split_hoi_nav_motion
from moveanyx.hoi.planning.stance import authored_object_motion_window
from moveanyx.hoi.pipeline import (
    HiphiAction,
    HiphiHoiNavRequest,
    HiphiHoiNavResult,
    HoiNavCameraMount,
    HoiNavEmbodiment,
    run_hiphi_hoi_nav,
)
from moveanyx.humanoid import HumanoidConfig
from moveanyx.motion_search.three_phase import HiPHIThreePhaseSearch, PhaseClip, carry_source_categories
from moveanyx.motion_search.segmentation import load_interaction_sequence
from moveanyx.motion_search.source_travel import matches_travel_direction
from moveanyx.retarget.hiphi.hiphi_pipeline import HiphiRetargetExecutor
from moveanyx.retarget.hiphi.hiphi_source import (
    Y_TO_Z,
    motion_contact_mask,
    read_object_mesh,
    read_object_track,
    read_package,
    resample_poses,
    sample_times,
    world_motion,
)


SEARCH_VERSION = "searched_hoi_nav_ranked_source_v11"
SUPPORTED_INTERACTIONS = {"carry": "Bringing-carry", "push": "Cause_motion-push", "pull": "Cause_motion-pull", "take": "Bringing-take", "drag": "Cause_motion-drag", "shove": "Cause_motion-shove"}


@dataclass(frozen=True)
class SearchedHoiNavQuery:
    """Physical task description used to retrieve a complete HiPHI cycle.

    Positions and dimensions use UE centimetres. ``start_position_cm`` and
    ``end_position_cm`` describe the object centre rather than the pelvis.
    The selected source object is not silently rescaled: candidates outside
    ``max_object_scale_ratio`` are rejected and the remaining size mismatch is
    reported in the selection record.
    """

    object_size_cm: tuple[float, float, float]
    start_position_cm: tuple[float, float, float]
    end_position_cm: tuple[float, float, float]
    interaction_type: str = "carry"
    object_category: str = "box"
    speed_cm_s: float | None = None
    ground_height_cm: float = 0.0
    carry_height_cm: float | None = None
    travel_direction: str = "any"
    require_two_hands: bool = True
    max_object_scale_ratio: float = 1.35
    max_object_size_difference_cm: float | None = None
    max_interaction_standoff_cm: float | None = None
    max_height_adaptation_cm: float = 12.0
    max_speed_scale_ratio: float = 2.5
    max_carry_heading_change_degrees: float = 120.0
    max_carry_heading_path_degrees: float = 120.0
    min_carry_path_efficiency: float = 0.5
    min_carry_root_displacement_cm: float = 20.0
    min_carry_duration_seconds: float = 1.0
    excluded_motion_cycles: tuple[tuple[str, int], ...] = ()
    source_categories: tuple[str, ...] = ()
    stationary_pickup: bool = False

    def validate(self) -> None:
        triples = {
            "object_size_cm": self.object_size_cm,
            "start_position_cm": self.start_position_cm,
            "end_position_cm": self.end_position_cm,
        }
        for name, value in triples.items():
            array = np.asarray(value, dtype=float)
            if array.shape != (3,) or not np.isfinite(array).all():
                raise ValueError(f"{name} must contain three finite values")
        if np.any(np.asarray(self.object_size_cm) <= 0.0):
            raise ValueError("object_size_cm must be positive")
        if not self.object_category:
            raise ValueError("object_category cannot be empty")
        if self.interaction_type not in SUPPORTED_INTERACTIONS:
            raise ValueError(
                f"unsupported interaction_type {self.interaction_type!r}; "
                f"supported: {sorted(SUPPORTED_INTERACTIONS)}"
            )
        if self.interaction_type=='take' and self.travel_direction!='any':
            raise ValueError('Take preserves recorded facing and travel; use travel_direction=any')
        if self.source_categories:
            if self.interaction_type != "carry":
                raise ValueError("source_categories applies only to carry search")
            carry_source_categories(self.source_categories)
        if self.interaction_type in {"push", "pull", "drag", "shove"}:
            if abs(self.start_position_cm[2]-self.end_position_cm[2]) > .1:
                raise ValueError("Ground interactions require the same support height at both endpoints")
            expected = self.ground_height_cm + self.object_size_cm[2]*.5
            if abs(self.start_position_cm[2]-expected) > 1.0:
                raise ValueError("The object centre must place its bottom on ground_height_cm")
            if self.carry_height_cm is not None:
                raise ValueError("Ground interactions have no airborne carry_height_cm")
        if (self.speed_cm_s is not None
                and (not math.isfinite(self.speed_cm_s) or self.speed_cm_s <= 0.0)):
            raise ValueError("speed_cm_s must be finite and positive when supplied")
        if self.travel_direction not in {"forward", "backward", "any"}:
            raise ValueError("travel_direction must be forward, backward, or any")
        if self.stationary_pickup and self.interaction_type != "carry":
            raise ValueError("stationary_pickup is supported for carry")
        if (not math.isfinite(self.max_object_scale_ratio)
                or self.max_object_scale_ratio < 1.0):
            raise ValueError("max_object_scale_ratio must be finite and at least one")
        if (self.max_object_size_difference_cm is not None
                and (not math.isfinite(self.max_object_size_difference_cm)
                     or self.max_object_size_difference_cm < 0.0)):
            raise ValueError(
                "max_object_size_difference_cm must be finite and non-negative"
            )
        if (self.max_interaction_standoff_cm is not None
                and (not math.isfinite(self.max_interaction_standoff_cm)
                     or self.max_interaction_standoff_cm <= 0.0)):
            raise ValueError(
                "max_interaction_standoff_cm must be finite and positive"
            )
        if (not math.isfinite(self.max_height_adaptation_cm)
                or self.max_height_adaptation_cm < 0.0):
            raise ValueError("max_height_adaptation_cm must be finite and non-negative")
        if (not math.isfinite(self.max_speed_scale_ratio)
                or self.max_speed_scale_ratio < 1.0):
            raise ValueError("max_speed_scale_ratio must be finite and at least one")
        if (not math.isfinite(self.max_carry_heading_change_degrees)
                or self.max_carry_heading_change_degrees < 0.0):
            raise ValueError(
                "max_carry_heading_change_degrees must be finite and non-negative"
            )
        if (not math.isfinite(self.max_carry_heading_path_degrees)
                or self.max_carry_heading_path_degrees < 0.0):
            raise ValueError(
                "max_carry_heading_path_degrees must be finite and non-negative"
            )
        if (not math.isfinite(self.min_carry_path_efficiency)
                or not 0.0 <= self.min_carry_path_efficiency <= 1.0):
            raise ValueError("min_carry_path_efficiency must be in [0, 1]")
        if (not math.isfinite(self.min_carry_root_displacement_cm)
                or self.min_carry_root_displacement_cm < 1.0):
            raise ValueError("min_carry_root_displacement_cm must be finite and at least 1 cm")
        if (not math.isfinite(self.min_carry_duration_seconds)
                or self.min_carry_duration_seconds < 0.3):
            raise ValueError(
                "min_carry_duration_seconds must be finite and at least 0.3"
            )
        if self.carry_height_cm is not None and not math.isfinite(self.carry_height_cm):
            raise ValueError("carry_height_cm must be finite when supplied")
        if np.linalg.norm(
            np.asarray(self.end_position_cm[:2])
            - np.asarray(self.start_position_cm[:2])
        ) < 1e-6:
            raise ValueError("object start and end positions must differ in XY")

    @property
    def relative_heights_cm(self) -> tuple[float, float]:
        return (
            float(self.start_position_cm[2] - self.ground_height_cm),
            float(self.end_position_cm[2] - self.ground_height_cm),
        )


@dataclass(frozen=True)
class SearchedHoiNavSelection:
    query: SearchedHoiNavQuery
    motion_id: str
    motion_path: str
    cycle: int
    object_id: str
    object_mesh: str
    source_object_size_cm: tuple[float, float, float]
    matched_source_size_cm: tuple[float, float, float]
    query_axis_for_source_axis: tuple[int, int, int]
    maximum_size_ratio: float
    score: float
    score_terms: dict[str, float]
    lift: PhaseClip
    carry: PhaseClip
    place: PhaseClip
    maximum_size_difference_cm: float = 0.0
    pickup_stance_cm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    place_stance_cm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    carry_object_from_root_local_cm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    source_metrics: dict[str, float] = field(default_factory=dict)

    def source_plan(self) -> HoiNavMotionPlan:
        return HoiNavMotionPlan(
            self.motion_path, self.cycle, self.lift, self.carry, self.place,
            self.carry.root_net_speed_cm_s, self.carry.root_displacement_cm,
        )

    def to_dict(self) -> dict:
        payload = asdict(self)
        if self.query.interaction_type in {"push", "pull", "drag", "shove"}:
            # Preserve legacy field access internally; publish the actual semantics.
            for old,new in (("lift","engage"),("carry","move"),("place","settle")):
                payload[new] = payload.pop(old)
        payload["version"] = SEARCH_VERSION
        return payload


def _resolve_object_mesh(directory: Path, metadata: dict) -> Path:
    objects = metadata.get("objects", ())
    if len(objects) != 1:
        raise ValueError(f"{directory.name} does not contain exactly one object")
    relative = Path(objects[0]["mesh_path"])
    for parent in (directory, *directory.parents):
        candidate = (parent / relative).resolve()
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(relative)


def _best_size_assignment(
    source_size_cm: np.ndarray, query_size_cm: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int], float, float, float]:
    """Match box axes without assuming the dataset's authored yaw."""
    best = None
    # Source and query meshes are already Z-up. Only horizontal yaw axes may
    # be exchanged; permuting Z can stand a long carried object on end.
    for assignment in ((0, 1, 2), (1, 0, 2)):
        matched = query_size_cm[list(assignment)]
        ratios = np.maximum(source_size_cm / matched, matched / source_size_cm)
        log_error = float(np.sqrt(np.mean(np.log(source_size_cm / matched) ** 2)))
        max_difference = float(np.max(np.abs(source_size_cm - matched)))
        item = (log_error, float(np.max(ratios)), max_difference, assignment, matched)
        if best is None or item[:3] < best[:3]:
            best = item
    assert best is not None
    return best[4], tuple(best[3]), best[1], best[0], best[2]


class HiPHISearchedHoiNavIndex:
    """Retrieve a cycle from the index matching the task's contact mode."""

    def __init__(self, clips: Sequence[PhaseClip], *, category: str = "box",
                 interaction_type: str = "carry", ground_cycles=()):
        self.clips = tuple(clips)
        self.category = category
        self.interaction_type = interaction_type
        self.ground_cycles = tuple(ground_cycles)
        self._object_cache: dict[str, tuple[str, str, tuple[float, float, float]]] = {}

    @classmethod
    def build(
        cls, hiphi_root: str | Path, *, fps: float = 15.0,
        category: str = "box", cache_path: str | Path | None = None,
        interaction_type: str = "carry", source_categories=(), require_two_hands=True,
    ) -> "HiPHISearchedHoiNavIndex":
        if source_categories and interaction_type != "carry":
            raise ValueError("source_categories applies only to carry search")
        from moveanyx.motion_search.ground_move import GROUND_MOVE_LABELS, HiPHIGroundMoveIndex
        if interaction_type in GROUND_MOVE_LABELS:
            source = HiPHIGroundMoveIndex.build(hiphi_root, fps=fps, category=category,
                cache_path=cache_path, interaction_type=interaction_type,
                require_two_hands=require_two_hands)
            return cls(source.clips, category=category, interaction_type=interaction_type,
                       ground_cycles=source.cycles)
        if interaction_type == 'take':
            from moveanyx.motion_search.take_index import HiPHITakeIndex
            source = HiPHITakeIndex.build(hiphi_root, fps=fps, category=category, cache_path=cache_path)
            return cls(source.clips, category=category, interaction_type='take')
        source = HiPHIThreePhaseSearch.build(
            hiphi_root, fps=fps, category=category, cache_path=cache_path,
            source_categories=carry_source_categories(source_categories),
        )
        return cls(source.clips, category=category)

    def _object(self, directory: str) -> tuple[str, str, tuple[float, float, float]]:
        if directory in self._object_cache:
            return self._object_cache[directory]
        root = Path(directory)
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        mesh = _resolve_object_mesh(root, metadata)
        vertices_m, _ = read_object_mesh(mesh)
        size = tuple(float(value) for value in np.ptp(vertices_m, axis=0) * 100.0)
        result = (str(metadata["objects"][0]["object_id"]), str(mesh), size)
        self._object_cache[directory] = result
        return result

    def search(self, query: SearchedHoiNavQuery) -> SearchedHoiNavSelection:
        return next(self.iter_candidates(query))

    def iter_candidates(self, query: SearchedHoiNavQuery) -> Iterator[SearchedHoiNavSelection]:
        """Yield validated original intervals in task-fit order.

        Consumers may stop after the first match or try the next candidate when
        the target body's retargeted motion supplies no usable stride.
        """
        query.validate()
        if query.interaction_type != self.interaction_type:
            raise ValueError("query interaction_type does not match the source index")
        if query.object_category != self.category:
            raise ValueError(
                f"search index contains {self.category}, not {query.object_category}"
            )
        grounded = query.interaction_type in {"push", "pull", "drag", "shove"}
        ranked = self._rank_grounded(query) if grounded else self._rank_airborne(query)
        validated = self._validate_candidates(ranked, grounded)
        if query.stationary_pickup:
            # Score a bounded shortlist in the original skeleton before fitting
            # or importing any candidate. Keep the rest available to callers.
            shortlist = list(islice(validated, 12))
            yield from sorted(shortlist, key=lambda clip: (
                clip.source_metrics["estimated_height_reach_excess_cm"], clip.score,
            ))
        yield from validated

    @staticmethod
    def _validate_candidates(ranked, grounded):
        rejected = []
        for selected in ranked:
            try:
                if not grounded:
                    split_hoi_nav_motion(
                        selected.motion_path, fps=selected.carry.fps, cycle=selected.cycle,
                    )
                candidate = _task_geometry(selected)
            except (FileNotFoundError, ValueError) as error:
                rejected.append(f"{selected.motion_id} cycle {selected.cycle}: {error}")
                continue
            yield candidate
        if len(rejected) == len(ranked):
            raise ValueError("all ranked HiPHI candidates failed source motion validation: "
                             + "; ".join(rejected[:5]))

    def _rank_airborne(self, query: SearchedHoiNavQuery) -> list[SearchedHoiNavSelection]:
        grouped: dict[tuple[str, int], dict[str, PhaseClip]] = {}
        allowed_categories = ({'Bringing-take'} if query.interaction_type == 'take'
                              else set(carry_source_categories(query.source_categories)))
        for clip in self.clips:
            if clip.motion_id.rsplit("_", 1)[0] not in allowed_categories:
                continue
            grouped.setdefault((clip.directory, clip.cycle), {})[clip.phase] = clip
        start_height, end_height = query.relative_heights_cm
        requested_size = np.asarray(query.object_size_cm, dtype=float)
        ranked: list[SearchedHoiNavSelection] = []
        rejected = {"incomplete": 0, "hoinav": 0, "motion_quality": 0,
                    "speed_scale": 0,
                    "size": 0, "height": 0, "hands": 0, "direction": 0,
                    "stance": 0, "excluded": 0}
        excluded = set(query.excluded_motion_cycles)
        for (directory, cycle), phases in grouped.items():
            if set(phases) != {"lift", "carry", "place"}:
                rejected["incomplete"] += 1
                continue
            lift, carry, place = (phases[name] for name in ("lift", "carry", "place"))
            if query.interaction_type=='take':
                # A rigid grasp cannot be manufactured from a source regrasp.
                # Both observed hands must support the fixed-contact contract.
                if (getattr(carry,'source_bilateral_contact_ratio',0.)<.9
                        or max(carry.source_left_grasp_translation_cm,carry.source_right_grasp_translation_cm)>5.
                        or max(carry.source_left_grasp_rotation_degrees,carry.source_right_grasp_rotation_degrees)>35.):
                    rejected['hands']+=1;continue
            if (lift.motion_id, cycle) in excluded:
                rejected["excluded"] += 1
                continue
            if not (lift.end == carry.start and carry.end == place.start):
                rejected["incomplete"] += 1
                continue
            lift_drift = abs(
                lift.object_forward_end_cm - lift.object_forward_start_cm
            )
            # Bringing the object toward the torso and turning to face it
            # are valid pickup semantics.  They affect approach/stance planning and
            # ranking, but must not reject an otherwise correct endpoint-height
            # match.  Only reject a carry phase that contains no usable locomotion.
            if (carry.duration_seconds < 0.3
                    or max(abs(carry.signed_forward_speed_cm_s),
                           carry.horizontal_speed_cm_s) < 1.0):
                rejected["hoinav"] += 1
                continue
            # Height compatibility alone is insufficient for route replay.
            # A carry clip that walks in circles may have high framewise speed
            # but almost no net displacement. Repeating that clip along a
            # requested route preserves its authored root yaw and makes the
            # humanoid spin many times. Reject such clips before ranking so an
            # exact endpoint-height match cannot override locomotion sanity.
            if (carry.root_displacement_cm < query.min_carry_root_displacement_cm
                    or abs(carry.heading_change_degrees)
                    > query.max_carry_heading_change_degrees
                    or carry.heading_path_degrees
                    > query.max_carry_heading_path_degrees
                    or carry.path_efficiency < query.min_carry_path_efficiency
                    or carry.duration_seconds < query.min_carry_duration_seconds):
                rejected["motion_quality"] += 1
                continue
            if query.speed_cm_s is not None:
                root_speed = carry.root_net_speed_cm_s
                speed_scale = (
                    max(root_speed / query.speed_cm_s,
                        query.speed_cm_s / root_speed)
                    if root_speed > 1e-6 else math.inf
                )
                if speed_scale > query.max_speed_scale_ratio:
                    rejected["speed_scale"] += 1
                    continue
            if query.require_two_hands and max(
                lift.hand_center_distance_cm,
                carry.hand_center_distance_cm,
                place.hand_center_distance_cm,
            ) > 45.0:
                rejected["hands"] += 1
                continue
            if (query.travel_direction != "any"
                    and (not matches_travel_direction(carry, query.travel_direction)
                         or abs(carry.signed_forward_speed_cm_s)
                         <= abs(carry.signed_lateral_speed_cm_s))):
                rejected["direction"] += 1
                continue
            if query.max_interaction_standoff_cm is not None:
                pickup_standoff = math.hypot(
                    lift.object_forward_start_cm,
                    lift.object_lateral_start_cm,
                )
                place_standoff = math.hypot(
                    place.object_forward_end_cm,
                    place.object_lateral_end_cm,
                )
                if max(pickup_standoff, place_standoff) > (
                        query.max_interaction_standoff_cm):
                    rejected["stance"] += 1
                    continue
            object_id, mesh, source_size = self._object(directory)
            source_size_array = np.asarray(source_size)
            (matched, assignment, maximum_ratio, size_error,
             maximum_size_difference_cm) = _best_size_assignment(
                source_size_array, requested_size,
            )
            if (maximum_ratio > query.max_object_scale_ratio
                    or (query.max_object_size_difference_cm is not None
                        and maximum_size_difference_cm
                        > query.max_object_size_difference_cm)):
                rejected["size"] += 1
                continue
            height_errors = np.asarray((
                abs(lift.start_height_cm - start_height),
                abs(place.end_height_cm - end_height),
            ))
            if float(np.max(height_errors)) > query.max_height_adaptation_cm:
                rejected["height"] += 1
                continue
            carry_height_error = (
                abs(carry.carry_height_cm - query.carry_height_cm)
                if query.carry_height_cm is not None else 0.0
            )
            if carry_height_error > query.max_height_adaptation_cm:
                rejected["height"] += 1
                continue
            terms = {
                "object_size": 4.0 * size_error,
                "endpoint_height": float(np.sum(height_errors)) / 30.0,
                "carry_height": carry_height_error / 30.0,
                "speed": (
                    abs(carry.root_net_speed_cm_s - query.speed_cm_s)
                    / max(query.speed_cm_s, 25.0)
                    if query.speed_cm_s is not None else 0.0
                ),
                "path": 2.0 * (1.0 - carry.path_efficiency),
                "heading": (
                    carry.heading_path_degrees
                    / max(query.max_carry_heading_path_degrees, 1.0)
                ),
                "contact": max(lift.hand_center_distance_cm,
                               carry.hand_center_distance_cm,
                               place.hand_center_distance_cm) / 45.0,
                "short_loop": max(1.0 - carry.duration_seconds, 0.0),
                "lift_drift": lift_drift / 30.0,
            }
            ranked.append(SearchedHoiNavSelection(
                query=query, motion_id=lift.motion_id, motion_path=directory,
                cycle=cycle, object_id=object_id, object_mesh=mesh,
                source_object_size_cm=source_size,
                matched_source_size_cm=tuple(float(value) for value in matched),
                query_axis_for_source_axis=assignment,
                maximum_size_ratio=maximum_ratio,
                maximum_size_difference_cm=maximum_size_difference_cm,
                score=float(sum(terms.values())), score_terms=terms,
                lift=lift, carry=carry, place=place,
                source_metrics=({k:float(v) for k,v in asdict(carry).items() if k.startswith('source_')}
                                if query.interaction_type=='take' else {}),
            ))
        if not ranked:
            raise ValueError(
                "no complete HiPHI HoiNav cycle satisfies the object, height, "
                f"contact, and travel constraints; rejected={rejected}"
            )
        # Endpoint semantics remain a hard constraint above. Within that
        # tolerance, quantize endpoint errors before using motion quality so
        # sub-millimetre height differences cannot select an almost stationary
        # or oscillating carry over a stable walking cycle.
        def endpoint_rank(item: SearchedHoiNavSelection) -> tuple:
            source_errors = (
                abs(item.lift.start_height_cm - start_height),
                abs(item.place.end_height_cm - end_height),
            )
            carry_error = (
                abs(item.carry.carry_height_cm - query.carry_height_cm)
                if query.carry_height_cm is not None else 0.0
            )
            return (
                math.ceil(max(source_errors) / 2.5),
                math.ceil(sum(source_errors) / 5.0),
                math.ceil(carry_error / 2.5),
                item.score, item.maximum_size_ratio,
                item.motion_id, item.cycle,
            )

        return sorted(ranked, key=endpoint_rank)

    def _rank_grounded(self, query: SearchedHoiNavQuery) -> list[SearchedHoiNavSelection]:
        requested_size = np.asarray(query.object_size_cm)
        excluded = set(query.excluded_motion_cycles)
        rejected = dict(excluded=0, motion_quality=0, hands=0, direction=0,
                        speed=0, size=0, height=0, stance=0, source=0)
        ranked = []
        for cycle in self.ground_cycles:
            start, move, end = cycle.engage, cycle.move, cycle.settle
            if (move.motion_id, move.cycle) in excluded:
                rejected['excluded'] += 1
                continue
            if (move.duration_seconds < query.min_carry_duration_seconds
                    or move.root_displacement_cm < query.min_carry_root_displacement_cm
                    or move.path_efficiency < query.min_carry_path_efficiency
                    or abs(move.heading_change_degrees) > query.max_carry_heading_change_degrees
                    or move.heading_path_degrees > query.max_carry_heading_path_degrees):
                rejected['motion_quality'] += 1
                continue
            if query.require_two_hands and cycle.bilateral_surface_contact_ratio < .9:
                rejected['hands'] += 1
                continue
            if not matches_travel_direction(move, query.travel_direction):
                rejected['direction'] += 1
                continue
            speed = move.root_net_speed_cm_s
            if query.speed_cm_s is not None:
                ratio = max(speed / query.speed_cm_s, query.speed_cm_s / speed)
                if ratio > query.max_speed_scale_ratio:
                    rejected['speed'] += 1
                    continue
            try:
                object_id, mesh, size = self._object(move.directory)
            except (FileNotFoundError, ValueError):
                rejected['source'] += 1
                continue
            matched, assignment, maximum_ratio, size_error, difference = _best_size_assignment(
                np.asarray(size), requested_size,
            )
            if maximum_ratio > query.max_object_scale_ratio or (
                    query.max_object_size_difference_cm is not None
                    and difference > query.max_object_size_difference_cm):
                rejected['size'] += 1
                continue
            errors = np.abs(np.array([start.start_height_cm, end.end_height_cm]) - query.relative_heights_cm)
            if errors.max() > query.max_height_adaptation_cm:
                rejected['height'] += 1
                continue
            standoff = max(np.hypot(start.object_forward_start_cm, start.object_lateral_start_cm),
                           np.hypot(end.object_forward_end_cm, end.object_lateral_end_cm))
            if query.max_interaction_standoff_cm is not None and standoff > query.max_interaction_standoff_cm:
                rejected['stance'] += 1
                continue
            terms = {
                'endpoint_height': float(errors.sum() / 30), 'object_size': 4 * size_error,
                'speed': abs(speed - (query.speed_cm_s or speed)) / max(query.speed_cm_s or speed, 1),
                'path': 2 * (1 - cycle.object_path_efficiency),
                'short_loop': max(0., 2.5 - move.duration_seconds),
                'support': cycle.maximum_support_change_cm / 5, 'contact': 1 - cycle.surface_contact_ratio,
            }
            ranked.append(SearchedHoiNavSelection(
                query=query, motion_id=move.motion_id, motion_path=move.directory, cycle=move.cycle,
                object_id=object_id, object_mesh=mesh, source_object_size_cm=size,
                matched_source_size_cm=tuple(matched), query_axis_for_source_axis=assignment,
                maximum_size_ratio=maximum_ratio, maximum_size_difference_cm=difference,
                score=sum(terms.values()), score_terms=terms, lift=start, carry=move, place=end,
                source_metrics={key: value for key, value in vars(cycle).items()
                                if key not in ('engage', 'move', 'settle')},
            ))
        if not ranked:
            raise ValueError(f"no grounded {query.interaction_type} cycle satisfies the task; rejected={rejected}")
        return sorted(ranked, key=lambda item: (item.score, item.motion_id, item.cycle))


def _rotate_2d(value: np.ndarray, radians: float) -> np.ndarray:
    c, s = math.cos(radians), math.sin(radians)
    return np.asarray((c * value[0] - s * value[1],
                       s * value[0] + c * value[1]), dtype=float)


def _source_contact_metrics(motion, origins, rotations, vertices, faces, start, end,
                            *, stationary_pickup=False, require_two_hands=True,
                            height_delta_cm=None):
    """Validate contact and the pickup ordering on the retarget source clock."""
    dt = motion["frame_time"]
    times = sample_times(motion["frames"], dt, start.start / start.fps,
                         (end.end - start.start) / start.fps)
    lo, hi = int(times[0] / dt), min(motion["frames"], math.ceil(times[-1] / dt) + 1)
    portion = slice(lo, hi)
    source_times = np.arange(lo, hi) * dt
    positions, _ = world_motion(motion, portion)
    names = {joint["name"]: i for i, joint in enumerate(motion["joints"])}
    origins, rotations = resample_poses(origins[portion], rotations[portion], source_times, times)
    palms, fingers = [], []
    for side in ("Left", "Right"):
        wrist, middle = (names[side + suffix] for suffix in ("Hand", "HandMiddle3"))
        palm = (positions[:, wrist] + positions[:, middle]) * .5
        ids = [names[f"{side}Hand{digit}{index}"]
               for digit in ("Index", "Middle", "Ring", "Pinky", "Thumb") for index in (1, 2, 3)]
        palms.append(interp1d(source_times, palm, axis=0)(times))
        fingers.append(interp1d(source_times, positions[:, ids], axis=0)(times))
    palms = np.stack(palms, axis=1)
    points = np.concatenate([palms, *fingers], axis=1)
    inverse = Rotation.from_quat(rotations).inv().as_matrix()
    local = np.einsum("tij,tkj->tki", inverse, points - origins[:, None])
    distances = TriangleSurface(vertices, faces).nearest(local.reshape(-1, 3))["distance"]
    distances = distances.reshape(points.shape[:2])
    fingers = distances[:, 2:].reshape(len(times), 2, -1).min(axis=2)
    contact = motion_contact_mask(distances[:, :2], fingers, palms, origins, rotations)
    if not contact.any():
        return None
    metrics = {}
    if stationary_pickup:
        grip = contact.all(axis=1) if require_two_hands else contact.any(axis=1)
        acquisition = np.flatnonzero(grip)
        if not len(acquisition):
            raise ValueError("No sustained pickup contact on the retarget source clock")
        onset, _ = authored_object_motion_window(np.column_stack((origins * 100, rotations)))
        if onset < acquisition[0]:
            raise ValueError(f"Source prop starts moving at sample {onset} before pickup contact "
                             f"at sample {acquisition[0]}")
        metrics.update(pickup_contact_source_sample=int(acquisition[0]), prop_motion_source_sample=onset)
    if height_delta_cm is not None:
        # Measure wrist reach under the requested vertical change on the
        # recorded body. Shape fitting and true contact are checked in replay.
        vertical_m = np.interp(times, (start.end / start.fps, end.start / end.fps),
                               np.asarray(height_delta_cm) / 100)
        excess = []
        for column, side in enumerate(("Left", "Right")):
            active = contact[:, column]
            if not active.any():
                continue
            joints = [names[side + bone] for bone in ("Arm", "ForeArm", "Hand")]
            shoulder, elbow, wrist = interp1d(source_times, positions[:, joints], axis=0)(times[active]).transpose(1, 0, 2)
            reach = np.linalg.norm(elbow - shoulder, axis=1) + np.linalg.norm(wrist - elbow, axis=1)
            aim = wrist - shoulder
            aim[:, 2] += vertical_m[active]
            excess.extend(np.linalg.norm(aim, axis=1) - reach)
        metrics["estimated_height_reach_excess_cm"] = max(0., float(np.quantile(excess, .95)) * 100)
    return metrics


def _task_geometry(selection: SearchedHoiNavSelection) -> SearchedHoiNavSelection:
    """Derive task-space start/finish stances from recorded locomotion."""
    sequence = load_interaction_sequence(
        selection.motion_path, fps=selection.carry.fps,
    )
    root_index = sequence.joint_names.index("Hips")
    root = sequence.positions_cm[:, root_index]
    start, move, end = selection.lift, selection.carry, selection.place
    if (not 0 <= start.start < start.end == move.start < move.end == end.start < end.end <= len(root)
            or start.fps != move.fps or end.fps != move.fps):
        raise ValueError("Selected source phases are outside the common motion timeline")
    _, source_motion, trajectory = read_package(selection.motion_path)
    object_origins_zup, object_quaternions_zup = read_object_track(
        trajectory, source_motion["frames"], source_motion["frame_time"],
    )
    vertices_zup, faces = read_object_mesh(selection.object_mesh)
    height_delta = (np.asarray(selection.query.relative_heights_cm)
                    - [start.start_height_cm, end.end_height_cm]
                    if selection.query.stationary_pickup else None)
    source_contact = _source_contact_metrics(
        source_motion, object_origins_zup, object_quaternions_zup, vertices_zup, faces,
        start, end, stationary_pickup=selection.query.stationary_pickup,
        require_two_hands=selection.query.require_two_hands, height_delta_cm=height_delta,
    )
    if source_contact is None:
        raise ValueError("No hand/object contact on the retarget source clock")
    frame_indices = np.asarray(sequence.motion.frame_indices, dtype=int)
    object_origins_zup = object_origins_zup[frame_indices]
    object_quaternions_zup = object_quaternions_zup[frame_indices]
    local_centre_zup = 0.5 * (
        vertices_zup.min(axis=0) + vertices_zup.max(axis=0)
    )
    object_centres_zup = object_origins_zup + Rotation.from_quat(
        object_quaternions_zup
    ).apply(np.broadcast_to(local_centre_zup, object_origins_zup.shape).copy())
    # The phase-search representation is HiPHI's Y-up centimetre frame.
    # Convert the geometry centre back into that frame for root/object offsets.
    obj = object_centres_zup @ Y_TO_Z * 100.0
    origins_yup = object_origins_zup @ Y_TO_Z * 100.0
    if not np.allclose(origins_yup, sequence.object_positions_cm, atol=1e-3):
        raise ValueError("HiPHI object track disagrees with the search timeline")
    source_delta = (
        root[selection.carry.end - 1, (0, 2)]
        - root[selection.carry.start, (0, 2)]
    )
    task_delta = (
        np.asarray(selection.query.end_position_cm[:2], dtype=float)
        - np.asarray(selection.query.start_position_cm[:2], dtype=float)
    )
    source_heading = math.atan2(source_delta[1], source_delta[0])
    task_heading = math.atan2(task_delta[1], task_delta[0])
    yaw = task_heading - source_heading

    pickup_frame = selection.lift.start
    place_frame = selection.place.end - 1
    pickup_offset = _rotate_2d(
        (root[pickup_frame] - obj[pickup_frame])[[0, 2]], yaw,
    )
    place_offset = _rotate_2d(
        (root[place_frame] - obj[place_frame])[[0, 2]], yaw,
    )
    start = np.asarray(selection.query.start_position_cm, dtype=float)
    end = np.asarray(selection.query.end_position_cm, dtype=float)
    pickup = (start[0] + pickup_offset[0], start[1] + pickup_offset[1],
              selection.query.ground_height_cm)
    place = (end[0] + place_offset[0], end[1] + place_offset[1],
             selection.query.ground_height_cm)

    carry_slice = slice(selection.carry.start, selection.carry.end)
    object_from_root = np.median(
        obj[carry_slice] - root[carry_slice], axis=0,
    )
    local_horizontal = _rotate_2d(
        object_from_root[[0, 2]], -source_heading,
    )
    return replace(
        selection,
        source_metrics={**selection.source_metrics, **source_contact},
        pickup_stance_cm=tuple(float(value) for value in pickup),
        place_stance_cm=tuple(float(value) for value in place),
        carry_object_from_root_local_cm=(
            float(local_horizontal[0]), float(local_horizontal[1]),
            float(object_from_root[1]),
        ),
    )


ActionFactory = Callable[[SearchedHoiNavSelection], HiphiAction]


@dataclass(frozen=True)
class SearchedHiphiHoiNavRequest:
    """Search HiPHI and execute a task-defined carry or grounded push/pull.

    ``object_start_cm`` and ``object_end_cm`` are object-centre positions.
    ``path_waypoints_cm`` describes the humanoid's ground route. Its interaction
    start/finish stances are computed from the retrieved action; callers
    normally provide only optional interior waypoints.
    """

    hiphi_root: str | Path
    object_mesh: str | Path
    object_start_cm: tuple[float, float, float]
    object_end_cm: tuple[float, float, float]
    embodiment: HoiNavEmbodiment | str
    output_dir: str | Path
    interaction_type: str = "carry"
    path_waypoints_cm: Sequence[Sequence[float]] = ()
    camera_mounts: Sequence[HoiNavCameraMount] = ()
    walking_speed_cm_s: float | None = None
    walking_time_seconds: float | None = None
    lower_body_locomotion_animation_asset: str = ""
    lower_body_locomotion_target_animation_asset: str = ""
    lower_body_locomotion_play_rate: float | None = None
    lower_body_locomotion_blend_seconds: float = 0.2
    lower_body_locomotion_blend_weight: float = 1.0
    task_hand_pose_policy: str | None = None
    foot_grounding_enabled: bool = True
    foot_lock_enabled: bool = True
    carry_height_cm: float | None = None
    ground_height_cm: float = 0.0
    object_category: str = "box"
    require_two_hands: bool = True
    travel_direction: str = "any"
    max_object_scale_ratio: float = 1.35
    max_object_size_difference_cm: float | None = None
    max_interaction_standoff_cm: float | None = None
    max_height_adaptation_cm: float = 12.0
    max_speed_scale_ratio: float = 2.5
    max_carry_heading_change_degrees: float = 120.0
    max_carry_heading_path_degrees: float = 120.0
    min_carry_path_efficiency: float = 0.5
    min_carry_root_displacement_cm: float = 20.0
    min_carry_duration_seconds: float = 1.0
    excluded_motion_cycles: tuple[tuple[str, int], ...] = ()
    source_categories: tuple[str, ...] = ()
    index_cache: str | Path | None = None
    fit_iterations: int = 60
    executor: HiphiRetargetExecutor | None = field(default=None, repr=False, compare=False)
    action_factory: ActionFactory | None = field(default=None, repr=False, compare=False)
    action_preparer: Callable[[SearchedHoiNavSelection, HiphiHoiNavRequest], HiphiAction] | None = field(default=None, repr=False, compare=False)
    contact_strategy: HoiContactStrategy | None = field(default=None, repr=False, compare=False)
    humanoid_config: HumanoidConfig = HumanoidConfig()
    use_native_interaction_stances: bool = False
    extra_hand: bool = False
    stationary_pickup: bool = False

    @property
    def object_size_cm(self) -> tuple[float, float, float]:
        vertices_m, _ = read_object_mesh(Path(self.object_mesh).expanduser().resolve())
        return tuple(float(value) for value in np.ptp(vertices_m, axis=0) * 100.0)

    @property
    def search_speed_cm_s(self) -> float | None:
        if self.walking_speed_cm_s is not None:
            return float(self.walking_speed_cm_s)
        if self.walking_time_seconds is None:
            return None
        points = [np.asarray(self.object_start_cm, dtype=float)]
        points.extend(np.asarray(point, dtype=float) for point in self.path_waypoints_cm)
        points.append(np.asarray(self.object_end_cm, dtype=float))
        distance = float(sum(
            np.linalg.norm(b[:2] - a[:2]) for a, b in zip(points, points[1:])
        ))
        return distance / float(self.walking_time_seconds)

    @property
    def query(self) -> SearchedHoiNavQuery:
        return SearchedHoiNavQuery(
            object_size_cm=self.object_size_cm,
            start_position_cm=self.object_start_cm,
            end_position_cm=self.object_end_cm,
            interaction_type=self.interaction_type,
            object_category=self.object_category,
            require_two_hands=self.require_two_hands,
            speed_cm_s=self.search_speed_cm_s,
            ground_height_cm=self.ground_height_cm,
            carry_height_cm=self.carry_height_cm,
            travel_direction=self.travel_direction,
            stationary_pickup=self.stationary_pickup,
            max_object_scale_ratio=self.max_object_scale_ratio,
            max_object_size_difference_cm=(
                self.max_object_size_difference_cm
            ),
            max_interaction_standoff_cm=(
                self.max_interaction_standoff_cm
            ),
            max_height_adaptation_cm=self.max_height_adaptation_cm,
            max_speed_scale_ratio=self.max_speed_scale_ratio,
            max_carry_heading_change_degrees=(
                self.max_carry_heading_change_degrees
            ),
            max_carry_heading_path_degrees=(
                self.max_carry_heading_path_degrees
            ),
            min_carry_path_efficiency=self.min_carry_path_efficiency,
            min_carry_duration_seconds=self.min_carry_duration_seconds,
            min_carry_root_displacement_cm=self.min_carry_root_displacement_cm,
            excluded_motion_cycles=self.excluded_motion_cycles,
            source_categories=self.source_categories,
        )

    def validate(self) -> None:
        self.query.validate()
        if self.interaction_type == 'take' and self.task_hand_pose_policy != 'object_relative_pose_v2':
            raise ValueError('Searched take requires explicit object_relative_pose_v2; no legacy fallback')
        mesh = Path(self.object_mesh).expanduser().resolve()
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        root = Path(self.hiphi_root).expanduser().resolve()
        if not (root / "motions").is_dir():
            raise FileNotFoundError(root / "motions")
        if self.walking_speed_cm_s is not None and self.walking_time_seconds is not None:
            raise ValueError("specify walking_speed_cm_s or walking_time_seconds, not both")
        for label, value in (
            ("walking_speed_cm_s", self.walking_speed_cm_s),
            ("walking_time_seconds", self.walking_time_seconds),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{label} must be finite and positive")
        waypoints = self.path_waypoints_cm
        if len(waypoints):
            array = np.asarray(waypoints, dtype=float)
            if (array.ndim != 2 or array.shape[1] != 3
                    or not np.isfinite(array).all()):
                raise ValueError("path_waypoints_cm must contain finite XYZ points")
        if not isinstance(self.extra_hand, bool):
            raise TypeError("extra_hand must be a boolean")
        if self.fit_iterations < 1:
            raise ValueError("fit_iterations must be positive")
        for mount in self.camera_mounts:
            mount.validate()

    def search(
        self, index: HiPHISearchedHoiNavIndex | None = None,
    ) -> SearchedHoiNavSelection:
        return next(self.iter_candidates(index))

    def iter_candidates(
        self, index: HiPHISearchedHoiNavIndex | None = None,
    ) -> Iterator[SearchedHoiNavSelection]:
        self.validate()
        resolved = index or HiPHISearchedHoiNavIndex.build(
            self.hiphi_root, category=self.object_category,
            cache_path=self.index_cache,
            interaction_type=self.interaction_type,
            source_categories=self.source_categories,
            require_two_hands=self.require_two_hands,
        )
        return resolved.iter_candidates(self.query)

    def _source_action(self, selection: SearchedHoiNavSelection) -> HiphiAction:
        action = (self.action_factory(selection) if self.action_factory is not None else
                  HiphiAction(sample=selection.motion_path, cycle=selection.cycle,
                              fit_iterations=self.fit_iterations, executor=self.executor))
        return replace(action, source_plan=selection.source_plan()) if action.sample is not None else action

    def plan_final_route(self, retarget, *, support_model, object_route=(), index=None,
                         route_report=None):
        """Try ranked motions on a fixed object route using final retarget poses.

        ``retarget(selection, action)`` runs the configured source pipeline and
        returns its verified RetargetNavigationInput. With ``route_report``, a
        complete aligned route with support issues remains available for review.
        """
        if (len(self.path_waypoints_cm) or self.walking_speed_cm_s is not None
                or self.walking_time_seconds is not None):
            raise ValueError("Final retarget planning uses an object route at the source pace")
        task_mesh = Path(self.object_mesh).expanduser().resolve()
        task_vertices, task_faces = read_object_mesh(task_mesh)
        matching_meshes = {task_mesh: True}
        failures = []
        attempts = []
        preview = None
        for selection in self.iter_candidates(index):
            source_mesh = Path(selection.object_mesh).resolve()
            if source_mesh not in matching_meshes:
                vertices, faces = read_object_mesh(source_mesh)
                matching_meshes[source_mesh] = (np.array_equal(vertices, task_vertices)
                                                and np.array_equal(faces, task_faces))
            if not matching_meshes[source_mesh]:
                continue
            action = self._source_action(selection)
            if action.sample is None:
                raise ValueError("Search with final retarget requires a fresh source conversion")
            request = HiphiHoiNavRequest(
                action=action, embodiment=self.embodiment, start_cm=self.object_start_cm,
                goal_cm=self.object_end_cm, output_dir=self.output_dir, route_anchor="object",
                route_waypoints_cm=object_route, interaction_type=self.interaction_type,
                native_authored_motion=True, ground_height_cm=self.ground_height_cm,
                humanoid_config=self.humanoid_config,
            )
            request.validate()
            track = retarget(selection, action)
            report = {}
            attempt = dict(motion_id=selection.motion_id, cycle=selection.cycle)
            attempts.append(attempt)
            try:
                plan, stride = track.plan_route(request, support_model=support_model,
                    route_report=report, keep_aligned_preview=route_report is not None)
            except ValueError as error:
                attempt.update(status="unplanned", reason=str(error))
                failures.append(f"{selection.motion_id} cycle {selection.cycle}: {error}")
                continue
            unsupported = report.get("unsupported_intervals", 0)
            if unsupported:
                attempt.update(status="aligned_diagnostic", unsupported_intervals=unsupported)
                if preview is None or report["unsupported_intervals"] < preview[3]["unsupported_intervals"]:
                    preview = selection, plan, stride, report
                continue
            attempt["status"] = "planned"
            if route_report is not None:
                route_report.update(report, candidate_attempts=attempts)
            return selection, plan, stride
        if preview is not None and route_report is not None:
            selection, plan, stride, report = preview
            route_report.update(report, candidate_attempts=attempts)
            return selection, plan, stride
        if route_report is not None:
            route_report["candidate_attempts"] = attempts
        if failures:
            raise ValueError("No retrieved motion could be composed for this route: " + "; ".join(failures))
        raise ValueError("No retrieved motion uses the task's original object mesh")

    def prepare(
        self, index: HiPHISearchedHoiNavIndex | None = None,
        *, sample_source_track: bool = False,
    ) -> "PreparedSearchedHiphiHoiNav":
        """Search once and prepare the selected replay before simulator startup.

        An action factory may include backend asset import. Resolving it here
        keeps import/conversion failures outside the running simulator and
        freezes the exact selection consumed during execution.
        """
        selection, playback = self.resolve(index)
        if sample_source_track:
            playback = playback.for_source_track()
        if self.action_preparer is not None:
            playback = replace(playback, action=self.action_preparer(selection, playback))
            if sample_source_track:
                playback = playback.for_source_track()
        replay = playback.action.resolve_replay()
        if (self.action_preparer is None and self.task_hand_pose_policy == 'object_relative_pose_v2'
                and self.interaction_type in {'push', 'pull', 'take', 'drag', 'shove'}):
            from moveanyx.replay.tracks import paired_contact_model, paired_replay_track
            reference = json.loads((replay/'g1_replay.json').read_text(encoding='utf-8'))
            role = paired_replay_track(reference, playback.embodiment)
            if (paired_contact_model(reference, role) == "g1_29dof"
                    and reference.get('g1_original_human_reference') != 'semantic_arm_v1'):
                raise ValueError('This contact model requires an explicitly prepared original-human reference')
        return PreparedSearchedHiphiHoiNav(
            self, selection, replace(playback, action=replace(
                playback.action, replay=replay, sample=None, cache_dir=None)),
        )

    def resolve(
        self, index: HiPHISearchedHoiNavIndex | None = None,
    ) -> tuple[SearchedHoiNavSelection, HiphiHoiNavRequest]:
        selection = self.search(index)
        human_route, object_route = _task_routes(selection, self.path_waypoints_cm)
        action = self._source_action(selection)
        request = HiphiHoiNavRequest(
            action=action, embodiment=self.embodiment,
            start_cm=self.object_start_cm, goal_cm=self.object_end_cm,
            route_waypoints_cm=object_route,
            humanoid_route_waypoints_cm=human_route,
            task_hand_pose_policy=self.task_hand_pose_policy,
            contact_strategy=self.contact_strategy,
            extra_hand=self.extra_hand,
            use_authored_straight_steps=True,
            continuous_search_carry=self.interaction_type == "carry",
            use_native_interaction_stances=self.use_native_interaction_stances,
            camera_mounts=self.camera_mounts,
            walking_speed_cm_s=self.walking_speed_cm_s,
            walking_time_seconds=self.walking_time_seconds,
            lower_body_locomotion_animation_asset=(
                self.lower_body_locomotion_animation_asset
            ),
            lower_body_locomotion_target_animation_asset=(
                self.lower_body_locomotion_target_animation_asset
            ),
            lower_body_locomotion_play_rate=(
                self.lower_body_locomotion_play_rate
            ),
            lower_body_locomotion_blend_seconds=(
                self.lower_body_locomotion_blend_seconds
            ),
            lower_body_locomotion_blend_weight=(
                self.lower_body_locomotion_blend_weight
            ),
            foot_grounding_enabled=self.foot_grounding_enabled,
            foot_lock_enabled=self.foot_lock_enabled,
            output_dir=self.output_dir, route_anchor="object",
            task_object_mesh=self.object_mesh,
            source_object_mesh=selection.object_mesh,
            query_axis_for_source_axis=selection.query_axis_for_source_axis,
            humanoid_config=self.humanoid_config,
            interaction_type=self.interaction_type,
            ground_height_cm=self.ground_height_cm,
        )
        request.validate()
        selection = replace(
            selection,
            pickup_stance_cm=tuple(map(float, human_route[0])),
            place_stance_cm=tuple(map(float, human_route[-1])),
        )
        return selection, request


def _task_routes(
    selection: SearchedHoiNavSelection,
    supplied_waypoints_cm: Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the human ground route and its exact-endpoint object route."""
    pickup = np.asarray(selection.pickup_stance_cm, dtype=float)
    place = np.asarray(selection.place_stance_cm, dtype=float)
    start = np.asarray(selection.query.start_position_cm, dtype=float)
    end = np.asarray(selection.query.end_position_cm, dtype=float)
    supplied = np.asarray(supplied_waypoints_cm, dtype=float)
    explicit_route = (len(supplied) >= 2 and np.allclose(supplied[0], pickup, atol=1e-4)
          and np.allclose(supplied[-1], place, atol=1e-4))
    if explicit_route:
        human = supplied.copy()
    else:
        # Search encodes the stance in the task-chord frame. Playback uses the
        # actual first/last route tangent. Solve both endpoint positions AND
        # their headings together, instead of keeping a chord-facing stance
        # while turning the animation underneath it.
        chord = end[:2] - start[:2]
        heading = math.atan2(chord[1], chord[0])
        pickup_local = _rotate_2d(pickup[:2] - start[:2], -heading)
        place_local = _rotate_2d(place[:2] - end[:2], -heading)

        def tangent(delta, lateral):
            distance = float(np.linalg.norm(delta))
            if distance <= abs(lateral) + 1e-6:
                raise ValueError("interaction waypoint is too close for the searched stance")
            return (math.atan2(delta[1], delta[0])
                    + math.asin(float(lateral) / distance))

        if supplied.size:
            interior = supplied.reshape(-1, 3)
            pickup_heading = tangent(interior[0, :2] - start[:2], -pickup_local[1])
            place_heading = tangent(end[:2] - interior[-1, :2], place_local[1])
        else:
            interior = np.empty((0, 3))
            pickup_heading = place_heading = tangent(
                chord, (place_local - pickup_local)[1])
        pickup = pickup.copy(); place = place.copy()
        pickup[:2] = start[:2] + _rotate_2d(pickup_local, pickup_heading)
        place[:2] = end[:2] + _rotate_2d(place_local, place_heading)
        human = np.vstack((pickup, interior, place))
        if (np.dot(human[1, :2] - human[0, :2],
                   (math.cos(pickup_heading), math.sin(pickup_heading))) <= 0
                or np.dot(human[-1, :2] - human[-2, :2],
                          (math.cos(place_heading), math.sin(place_heading))) <= 0):
            raise ValueError("interaction waypoint lies behind the searched stance")
    lengths = np.linalg.norm(np.diff(human[:, :2], axis=0), axis=1)
    if np.any(lengths <= 1e-6):
        raise ValueError("consecutive humanoid path points must differ in XY")

    tangents = np.empty((len(human), 2), dtype=float)
    tangents[0] = human[1, :2] - human[0, :2]
    tangents[-1] = human[-1, :2] - human[-2, :2]
    if len(human) > 2:
        tangents[1:-1] = human[2:, :2] - human[:-2, :2]
    headings = np.arctan2(tangents[:, 1], tangents[:, 0])
    local = np.asarray(selection.carry_object_from_root_local_cm[:2], dtype=float)
    object_route = human.copy()
    for index, heading in enumerate(headings):
        object_route[index, :2] += _rotate_2d(local, float(heading))
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    start = np.asarray(selection.query.start_position_cm, dtype=float)
    end = np.asarray(selection.query.end_position_cm, dtype=float)
    object_route[:, 2] = start[2] + (end[2] - start[2]) * cumulative / cumulative[-1]
    object_route[0] = start
    object_route[-1] = end
    return human, object_route


@dataclass(frozen=True)
class PreparedSearchedHiphiHoiNav:
    """A fixed search result and playable action, ready for a world to execute."""

    task: SearchedHiphiHoiNavRequest
    selection: SearchedHoiNavSelection
    playback: HiphiHoiNavRequest

    def with_camera_mounts(
        self, mounts: Sequence[HoiNavCameraMount],
    ) -> "PreparedSearchedHiphiHoiNav":
        """Bind world-owned sensors without repeating search or conversion."""
        return replace(self, playback=replace(self.playback, camera_mounts=tuple(mounts)))


@dataclass(frozen=True)
class SearchedHiphiHoiNavResult:
    selection: SearchedHoiNavSelection
    playback: HiphiHoiNavResult

    @property
    def report(self) -> Path:
        return self.playback.report


def run_searched_hiphi_hoi_nav(
    world, request: SearchedHiphiHoiNavRequest | PreparedSearchedHiphiHoiNav, *, render_step=True,
) -> SearchedHiphiHoiNavResult:
    """Run a task or an explicitly prepared selection via canonical HoiNav."""
    if isinstance(request, PreparedSearchedHiphiHoiNav):
        selection, playback_request = request.selection, request.playback
        request = request.task
    else:
        if (getattr(world, 'running', False)
                and getattr(request.action_preparer, 'native_action_preparer', None) is not None):
            raise RuntimeError('Prepare native task assets with request.prepare() before world.start()')
        prepared = request.prepare()
        selection, playback_request = prepared.selection, prepared.playback
    human_route = np.asarray(playback_request.humanoid_route_waypoints_cm)
    object_route = np.asarray(playback_request.route_waypoints_cm)
    context = {
        "pipeline": "walkanywhere-searched-hiphi-hoi-nav-v2",
        "search": selection.to_dict(),
        "interaction_type": request.interaction_type,
        "requested_object_mesh": str(Path(request.object_mesh).expanduser().resolve()),
        "requested_object_size_cm": list(map(float, request.object_size_cm)),
        "requested_object_start_cm": list(map(float, request.object_start_cm)),
        "requested_object_end_cm": list(map(float, request.object_end_cm)),
        "humanoid_path_waypoints_cm": human_route.tolist(),
        "object_route_waypoints_cm": object_route.tolist(),
        "requested_walking_speed_cm_s": request.walking_speed_cm_s,
        "requested_walking_time_seconds": request.walking_time_seconds,
    }
    failure_report = Path(playback_request.output_dir).expanduser().resolve()/"result.json"
    previous_report = ((failure_report.stat().st_mtime_ns, failure_report.stat().st_size)
                       if failure_report.is_file() else None)
    try:
        result = run_hiphi_hoi_nav(world, playback_request, render_step=render_step)
    except Exception:
        # The base runner writes its factual report before raising a failed
        # verdict. Keep that verdict and the original exception. Never relabel
        # a pre-existing report when execution failed before a fresh write.
        try:
            fresh = ((failure_report.stat().st_mtime_ns, failure_report.stat().st_size)
                     if failure_report.is_file() else None)
            if fresh is not None and fresh != previous_report:
                report = json.loads(failure_report.read_text(encoding="utf-8"))
                report.update(context)
                report["search_execution_failed"] = True
                temporary = failure_report.with_name("result.search-context.tmp")
                temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
                temporary.replace(failure_report)
        except (OSError, ValueError, TypeError):
            pass  # Preserve the original engine/quality error if annotation fails.
        raise
    report = json.loads(result.report.read_text(encoding="utf-8"))
    report.update(context)
    result.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return SearchedHiphiHoiNavResult(selection, result)


