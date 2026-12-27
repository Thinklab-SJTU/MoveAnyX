"""SPEAR adapter for searched one-hand Fetch interactions."""
from dataclasses import dataclass
from pathlib import Path
import json
import math

from moveanyx.interactions.fetch import FetchInteraction
from moveanyx.interactions.model import InteractionStatus
from ...motion_search.fetch import FetchQuery, search
from .interaction import _field, _vector, _interaction_status_from_spear


@dataclass
class _FetchExecution:
    target: object
    spec: dict
    location: dict
    direction: dict
    started: bool = False
    terminal: InteractionStatus | None = None


class SpearFetchMixin:
    def configure_fetch_motion_library(self, *, hiphi_root, imported_manifests,
                                       locomotion_animation_asset="",
                                       constructed_high_reach_pickup_asset="",
                                       constructed_high_reach_place_asset=""):
        """Register converted search results; no fallback pickup animation."""
        self._fetch_hiphi_root = Path(hiphi_root)
        self._fetch_motion_catalog = []
        for path in imported_manifests:
            manifest = json.loads(Path(path).read_text(encoding="utf-8"))
            self._fetch_motion_catalog.extend(manifest.values())
        self._fetch_walk_animation = locomotion_animation_asset
        self._fetch_constructed_high_reach_pickup_asset = constructed_high_reach_pickup_asset
        self._fetch_constructed_high_reach_place_asset = constructed_high_reach_place_asset

    def _get_fetch_library(self):
        if getattr(self, "_fetch_library", None) is None:
            self._fetch_library = self.game.get_unreal_object(uclass="UFetchInteractionLibrary")
        return self._fetch_library

    def _start_fetch(self, humanoid, interaction, target):
        interaction.validate()
        if not hasattr(self, "_fetch_hiphi_root"):
            raise RuntimeError("Configure the searched Fetch motion library before starting Fetch")
        actor = self._get_interaction_target_handle(target)
        position = _vector(actor.K2_GetActorLocation())
        query = FetchQuery(object_category=interaction.object_category, hand=interaction.hand,
                           pickup_origin_height_cm=position["Z"]-interaction.ground_height_cm,
                           place_origin_height_cm=(interaction.destination[2] if interaction.destination else position["Z"])-interaction.ground_height_cm,
                           max_height_adaptation_cm=interaction.max_height_adaptation_cm,
                           allow_virtual_mirror=interaction.allow_virtual_mirror,
                           allow_reversed_pickup_for_place=interaction.allow_reversed_pickup_for_place,
                           require_place=interaction.place_after_hold)
        library = self._get_fetch_library()
        handle = self._get_humanoid_handle(humanoid)

        def compatible(asset):
            return bool(asset and library.IsFetchAnimationCompatible(Humanoid=handle, AnimationAsset=asset))

        constructed_high_reach = False
        try:
            plan = search(self._fetch_hiphi_root, query)
            # A broad vertical IK range must never make a ground source look
            # like a high-table retrieval.  Preserve the normal 20 cm source
            # semantic range; beyond it, use only the explicitly opted-in
            # constructed path below.
            if interaction.allow_constructed_high_reach:
                requested = {"pickup": query.pickup_origin_height_cm,
                             "place": query.place_origin_height_cm}
                if any(abs(clip["origin_height_cm"] - requested[phase]) > 20.0
                       for phase, clip in plan["clips"].items()):
                    raise ValueError("No semantically local high single-hand source; use constructed high reach")
        except ValueError as error:
            if not interaction.allow_constructed_high_reach:
                raise
            body_assets = getattr(humanoid.config, "animation_assets", {})
            pickup_asset = body_assets.get("fetch_high_reach_pickup", self._fetch_constructed_high_reach_pickup_asset)
            place_asset = body_assets.get("fetch_high_reach_place", self._fetch_constructed_high_reach_place_asset)
            if not compatible(pickup_asset) or (interaction.place_after_hold and not compatible(place_asset)):
                raise RuntimeError("No skeleton-compatible constructed high-reach pose assets are configured") from error
            # This is deliberately not labelled as a retrieved HiPHI clip:
            # it retargets the validated low Fetch body clips to the requested
            # task height and applies constrained IK only to the selected arm.
            constructed_high_reach = True
            plan = {"status": "constructed_high_reach", "search_rejection": str(error), "clips": {}}
            resolved = {
                "pickup": {"asset": pickup_asset, "contact_time_seconds": 1.0},
            }
            if interaction.place_after_hold:
                resolved["place"] = {"asset": place_asset, "contact_time_seconds": 1.2}
        else:
            resolved = {}
        if not constructed_high_reach:
            keys = ("motion_id", "start", "end", "mirrored", "source_sha256", "reversed")
            for phase, selected in plan["clips"].items():
                matches = [x for x in self._fetch_motion_catalog
                           if all(x.get("source", {}).get(k) == selected[k] for k in keys)
                           and x.get("source", {}).get("phase") == phase]
                if not matches:
                    raise RuntimeError(f"Fetch searched {phase} clip is not converted/imported: {selected}; run fetch_motion_search and cache_fetch_plan")
                choice = next((clip for clip in matches if compatible(clip["asset"])), None)
                if choice is None:
                    raise ValueError(f"No skeleton-compatible Fetch {phase} for motion {selected['motion_id']}")
                resolved[phase] = choice
        walk_asset = self._fetch_walk_animation
        if interaction.destination is not None and not compatible(walk_asset):
            walk_asset = getattr(humanoid.config, "animation_assets", {}).get("walk_forward", "")
            if not compatible(walk_asset):
                raise ValueError("Fetch travel requires a skeleton-compatible walk animation")
        spec = {
            "PickupAnimationAsset": resolved["pickup"]["asset"],
            "PlaceAnimationAsset": resolved.get("place", {}).get("asset", ""),
            "WalkAnimationAsset": walk_asset if interaction.destination is not None else "",
            "bLeftHand": interaction.hand == "left",
            "PickupContactTime": resolved["pickup"]["contact_time_seconds"],
            "PlaceReleaseTime": resolved.get("place", {}).get("contact_time_seconds", 0.),
            "GripOffset": dict(zip("XYZ", interaction.grip_offset_cm)),
            "bSurfaceGrip": interaction.surface_grip,
            "bProceduralHighReach": constructed_high_reach,
            "TransitionSeconds": humanoid.config.anim_transition,
            "HoldSeconds": interaction.hold_seconds,
            "MaxVerticalAdaptationCm": interaction.max_height_adaptation_cm,
            "MaxContactErrorCm": interaction.max_contact_error_cm,
            "SpeedCmPerSecond": interaction.speed_cm_per_second,
            "TurnRateDegreesPerSecond": humanoid.config.turn_rate_degrees_per_second,
            "bUseDestination": interaction.destination is not None,
            "Destination": dict(zip("XYZ", interaction.destination or (0, 0, 0))),
            "bPlaceAfterHold": interaction.place_after_hold,
            "bDrawDebug": interaction.draw_debug,
        }
        approach = library.ComputeFetchApproach(Humanoid=handle,
                                               Target=actor, Spec=spec, as_dict=True)
        if not _field(approach, "bValid", False):
            return InteractionStatus(state="Failed", kind="fetch", error=str(_field(approach, "Error", "Invalid approach")))
        location, direction = _vector(_field(approach, "Location")), _vector(_field(approach, "PushDirection"))
        navigation = self.navigate_to(humanoid, location, speed=interaction.navigation_speed, acceptance_radius=2.0)
        if navigation.state == "Failed":
            return InteractionStatus(state="Failed", kind="fetch", error=navigation.error)
        self._fetch_executions[humanoid] = _FetchExecution(target, spec, location, direction)
        return InteractionStatus(state="Approaching", kind="fetch", phase="approach", target_name=target.name,
                                 approach_location=location, navigation_state=navigation.state)

    def _fetch_status(self, humanoid):
        entry = self._fetch_executions[humanoid]
        if entry.terminal is not None:
            return entry.terminal
        if not entry.started:
            nav = self.navigation_status(humanoid)
            if nav.state in ("Failed", "Cancelled"):
                entry.terminal = InteractionStatus(state="Failed", kind="fetch", error=nav.error)
                return entry.terminal
            if nav.state not in ("Reached",):
                return InteractionStatus(state="Approaching", kind="fetch", phase="approach",
                                         target_name=entry.target.name, navigation_state=nav.state,
                                         approach_location=entry.location)
            # Cancel before installing Fetch's AnimInstance, never afterward.
            self.cancel_navigation(humanoid)
            entry.spec["FacingYaw"] = math.degrees(math.atan2(entry.direction["Y"], entry.direction["X"]))
            value = self._get_fetch_library().StartFetch(Humanoid=self._get_humanoid_handle(humanoid),
                Target=self._get_interaction_target_handle(entry.target), Spec=entry.spec, as_dict=True)
            entry.started = True
        else:
            value = self._get_fetch_library().GetFetchStatus(Humanoid=self._get_humanoid_handle(humanoid), as_dict=True)
        status = _interaction_status_from_spear(value)
        if status.state in ("Stopped", "Failed"):
            entry.terminal = status
        return status

    def _stop_fetch(self, humanoid):
        entry = self._fetch_executions.pop(humanoid)
        if not entry.started:
            self.cancel_navigation(humanoid)
            return InteractionStatus(state="Stopped", kind="fetch")
        return _interaction_status_from_spear(self._get_fetch_library().StopFetch(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True))
