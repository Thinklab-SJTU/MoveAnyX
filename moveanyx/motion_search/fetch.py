"""Single-hand Fetch source retrieval from HiPHI recorded object interactions.

The runtime domain API consumes the serialized plan and converted assets;
there is no hard-coded Mixamo fallback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from .segmentation import load_interaction_sequence, _runs, _smooth


@dataclass(frozen=True)
class FetchQuery:
    object_category: str = "bottle"
    hand: str = "right"
    pickup_origin_height_cm: float = 3.0
    place_origin_height_cm: float = 3.0
    max_height_adaptation_cm: float = 20.0
    allow_virtual_mirror: bool = True
    allow_reversed_pickup_for_place: bool = False
    require_place: bool = True

    def validate(self):
        if self.hand not in ("left", "right"):
            raise ValueError("fetch hand must be left or right")
        if not self.object_category:
            raise ValueError("fetch object category is required")
        if not all(np.isfinite(x) for x in (self.pickup_origin_height_cm,
                                           self.place_origin_height_cm,
                                           self.max_height_adaptation_cm)):
            raise ValueError("fetch heights must be finite")
        if self.max_height_adaptation_cm < 0:
            raise ValueError("fetch height adaptation must be non-negative")


@dataclass(frozen=True)
class FetchClip:
    motion_id: str
    directory: str
    phase: str
    hand: str
    start: int
    end: int
    contact_frame: int
    fps: float
    origin_height_cm: float
    active_hand_distance_cm: float
    passive_hand_distance_cm: float
    mirrored: bool = False
    reversed: bool = False


def extract_clips(directory: Path, fps=15.) -> list[FetchClip]:
    """Find the pickup/put-down bookends, not the central annotated action.

    Only stationary supported bookends with sustained exclusive-hand proximity
    are accepted. This intentionally rejects recordings that begin already held,
    use two hands, or end without returning the object to a support.
    Object-origin distance is an eligibility heuristic, not a surface-contact
    proof. The returned raw source must also be visually checked before import.
    """
    seq = load_interaction_sequence(directory, fps=fps)
    p, o = seq.positions_cm, seq.object_positions_cm
    n = len(o)
    hands = np.stack([p[:, seq.joint_names.index(side+"Hand")]
                      for side in ("Left", "Right")], axis=1)
    distances = np.linalg.norm(hands-o[:, None], axis=2)
    height = _smooth(o[:, 1], radius=2)
    vertical_speed = np.gradient(height)*fps
    speed = np.linalg.norm(np.gradient(o, axis=0), axis=1)*fps
    stationary = speed < 3.
    support_runs = _runs(stationary, max(4, int(.3*fps)))
    if len(support_runs) < 2:
        return []
    clips = []
    for side_i, hand in enumerate(("left", "right")):
        exclusive = ((distances[:, side_i] < 30.)
                     & (distances[:, 1-side_i] > distances[:, side_i]+15.))
        # Fill only very short gaps; a genuinely two-handed phase is not bridged.
        for a, b in _runs(~exclusive, 1):
            if a > 0 and b < n and b-a <= int(.2*fps):
                exclusive[a:b] = True
        held_runs = _runs(exclusive, int(.8*fps))
        for a, b in held_runs:
            supports_before = [(s, e) for s, e in support_runs
                               if e <= a+int(.5*fps) and e >= a-int(2*fps)]
            supports_after = [(s, e) for s, e in support_runs
                              if s >= b-int(.5*fps) and s <= b+int(2*fps)]
            if not supports_before or not supports_after:
                continue
            before = supports_before[-1]
            after = supports_after[0]
            h0 = float(np.median(height[slice(*before)]))
            h1 = float(np.median(height[slice(*after)]))
            moving_up = np.flatnonzero((height[a:b] > h0+4.) & (vertical_speed[a:b] > 8.))
            if not len(moving_up):
                continue
            contact = a + int(moving_up[0])
            settle = np.flatnonzero((height[contact:b] > h0+20.)
                                   & (vertical_speed[contact:b] < 12.))
            if not len(settle):
                continue
            lift_end = min(b, contact + int(settle[0]) + 3)
            # Include authored reaching, but not the initial calibration T-pose.
            lift_start = max(0, a-int(.7*fps))
            # Select the final genuine lowering to support, not intermediate
            # dips in a pouring/waving action.
            release = min(n-1, after[0])
            lower_window = max(lift_end, release-int(2.5*fps))
            descent = np.flatnonzero((vertical_speed[lower_window:release] < -8.)
                                    & (height[lower_window:release] > h1+12.))
            if not len(descent):
                continue
            lower_start = lower_window+int(descent[0])
            if height[lower_start]-h1 < 20. or lower_start <= lift_end:
                continue
            passive_lift = float(np.median(distances[contact:lift_end, 1-side_i]))
            active_lift = float(np.median(distances[contact:lift_end, side_i]))
            if passive_lift < active_lift+15.:
                continue
            for phase, start, end, event, support in (
                ("pickup", lift_start, lift_end, contact, h0),
                ("place", lower_start, min(n, release+int(.6*fps)), release, h1),
            ):
                if phase == "pickup" and height[event] > h0 + 12.:
                    # Exclusive contact may begin only after a two-hand lift
                    # transfers the object to one shoulder. That is not a
                    # one-hand pickup from the detected support.
                    continue
                if phase == "place":
                    # A supported object may have been dropped: object settling
                    # alone is not a hand-release event. Require the selected
                    # hand to remain near it as it reaches the support, and
                    # reject a large separation increase relative to holding.
                    support_gap = float(distances[event, side_i])
                    held_gap = float(np.median(distances[max(start, event-int(fps)):event, side_i]))
                    if support_gap > 25. or support_gap > held_gap + 10.:
                        continue
                contact_window = slice(max(a, start), min(b, end))
                clips.append(FetchClip(seq.motion_id, str(directory), phase, hand,
                                       start, end, event, fps, support,
                                       float(np.median(distances[contact_window, side_i])),
                                       float(np.median(distances[contact_window, 1-side_i]))))
    return clips


def search(root: Path, query: FetchQuery) -> dict:
    query.validate()
    candidates = []
    considered = []
    for directory in sorted((root/"motions").iterdir()):
        path = directory/"metadata.json"
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("mirrored") or len(meta.get("objects", [])) != 1:
            continue
        if meta["objects"][0].get("object_category") != query.object_category:
            continue
        try:
            clips = extract_clips(directory)
        except FileNotFoundError as error:
            considered.append({"motion_id": directory.name, "clips": 0,
                               "excluded": "missing_source_file", "detail": str(error)})
            continue
        considered.append({"motion_id": directory.name, "clips": len(clips)})
        for clip in clips:
            mirror = clip.hand != query.hand
            if mirror and not query.allow_virtual_mirror:
                continue
            requested = (query.pickup_origin_height_cm if clip.phase == "pickup"
                         else query.place_origin_height_cm)
            delta = abs(clip.origin_height_cm-requested)
            if delta > query.max_height_adaptation_cm:
                continue
            score = delta / max(query.max_height_adaptation_cm, 1.)
            score += clip.active_hand_distance_cm/30.
            score += .001 if mirror else 0.
            candidates.append((score, replace(clip, mirrored=mirror)))
    chosen = {}
    for phase in (("pickup", "place") if query.require_place else ("pickup",)):
        options = sorted((item for item in candidates if item[1].phase == phase),
                         key=lambda item: (item[0], item[1].motion_id, item[1].start))
        if not options and phase == "place" and query.allow_reversed_pickup_for_place:
            # Explicit source-based time reversal; never label this as an
            # independently recorded controlled put-down.
            for score, clip in candidates:
                if clip.phase != "pickup":
                    continue
                delta = abs(clip.origin_height_cm-query.place_origin_height_cm)
                if delta <= query.max_height_adaptation_cm:
                    options.append((score+delta/max(query.max_height_adaptation_cm, 1.),
                                    replace(clip, phase="place", reversed=True)))
            options.sort(key=lambda item: (item[0], item[1].motion_id, item[1].start))
        if not options:
            raise ValueError(f"No single-hand {phase} matches {asdict(query)}; inspected {considered}")
        score, clip = options[0]
        item = asdict(clip)
        item["score"] = score
        item["source_sha256"] = hashlib.sha256((Path(clip.directory)/"motion_actor.bvh").read_bytes()).hexdigest()
        chosen[phase] = item
    return {"schema_version": 1, "query": asdict(query), "clips": chosen,
            "considered": considered, "status": "searched_source_requires_conversion_and_runtime_validation"}

