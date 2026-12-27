"""SPEAR implementation of backend-independent humanoid navigation."""

from __future__ import annotations

from math import isfinite
from typing import Any, Mapping

from ...humanoid import Humanoid
from ...navigation import NavigationStatus
from .conversion import navigation_status_from_spear


class SpearNavigationMixin:
    def _get_navigation_library(self) -> Any:
        if self._navigation_library is None:
            self._navigation_library = self.game.get_unreal_object(
                uclass="UHumanoidNavigationLibrary"
            )
        return self._navigation_library

    @staticmethod
    def _destination(value: Mapping[str, float]) -> dict[str, float]:
        if not isinstance(value, Mapping):
            raise TypeError("destination must be a mapping with X, Y, and optional Z")
        normalized = {str(key).lower(): item for key, item in value.items()}
        if "x" not in normalized or "y" not in normalized:
            raise ValueError("destination must contain X and Y")
        result = {
            "X": float(normalized["x"]),
            "Y": float(normalized["y"]),
            "Z": float(normalized.get("z", 0.0)),
        }
        if not all(isfinite(component) for component in result.values()):
            raise ValueError("destination components must be finite")
        return result

    def navigate_to(
        self,
        humanoid: Humanoid,
        destination: Mapping[str, float],
        *,
        speed: float = 200.0,
        acceptance_radius: float = 15.0,
        move_backward: bool = False,
        walk_action: str = "",
        walk_animation_asset: str = "",
    ) -> NavigationStatus:
        if speed < 0.0:
            raise ValueError("speed cannot be negative")
        if acceptance_radius < 0.0:
            raise ValueError("acceptance_radius cannot be negative")
        value = self._get_navigation_library().NavigateTo(
            Humanoid=self._get_humanoid_handle(humanoid),
            Destination=self._destination(destination),
            Speed=float(speed),
            AcceptanceRadius=float(acceptance_radius),
            TransitionSeconds=float(humanoid.config.anim_transition),
			TurnRateDegreesPerSecond=float(
				humanoid.config.turn_rate_degrees_per_second),
            bMoveBackward=bool(move_backward),
            **({"WalkAction": walk_action} if walk_action else {}),
            **({"WalkAnimationAsset": walk_animation_asset} if walk_animation_asset else {}),
            as_dict=True,
        )
        return navigation_status_from_spear(value)

    def navigation_status(self, humanoid: Humanoid) -> NavigationStatus:
        value = self._get_navigation_library().GetNavigationStatus(
            Humanoid=self._get_humanoid_handle(humanoid),
            as_dict=True,
        )
        return navigation_status_from_spear(value)

    def set_navigation_upper_body_overlay(
        self,
        humanoid: Humanoid,
        animation_asset: str,
        *,
        start_time_seconds: float,
        end_time_seconds: float,
        play_rate: float = 1.0,
        blend_in_seconds: float = 0.35,
		loop_blend_seconds: float = 0.35,
        upper_body_root: str = "spine1",
    ) -> bool:
        """Layer an authored torso/arms clip over the active navigation pose."""
        value = self._get_navigation_library().SetNavigationUpperBodyOverlay(
            Humanoid=self._get_humanoid_handle(humanoid),
            AnimationAsset=str(animation_asset),
            StartTimeSeconds=float(start_time_seconds),
            EndTimeSeconds=float(end_time_seconds),
            PlayRate=float(play_rate),
            BlendInSeconds=float(blend_in_seconds),
			LoopBlendSeconds=float(loop_blend_seconds),
            UpperBodyRoot=str(upper_body_root),
            as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def clear_navigation_upper_body_overlay(
        self, humanoid: Humanoid, *, blend_out_seconds: float = 0.35,
    ) -> bool:
        value = self._get_navigation_library().ClearNavigationUpperBodyOverlay(
            Humanoid=self._get_humanoid_handle(humanoid),
            BlendOutSeconds=float(blend_out_seconds),
            as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def set_navigation_hand_contact_ik(
        self, humanoid: Humanoid, target_actor: Any,
        left_contact_world: Mapping[str, float],
        right_contact_world: Mapping[str, float], *, alpha: float = 1.0,
    ) -> bool:
        value = self._get_navigation_library().SetNavigationHandContactIK(
            Humanoid=self._get_humanoid_handle(humanoid),
            Target=target_actor,
            LeftContactWorld=self._destination(left_contact_world),
            RightContactWorld=self._destination(right_contact_world),
            Alpha=float(alpha), as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def navigation_upper_body_overlay_time(self, humanoid: Humanoid) -> float:
        """Return the authoritative UE source time of the active HOI overlay."""
        value = self._get_navigation_library().GetNavigationUpperBodyOverlayTime(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True,
        )
        if isinstance(value, dict):
            value = value.get("ReturnValue", value.get("return_value", -1.0))
        return float(value)

    def set_navigation_hand_surface_contact_ik(
        self, humanoid: Humanoid, target_actor: Any,
        left_contact_world: Mapping[str, float],
        right_contact_world: Mapping[str, float],
        left_surface_point_world: Mapping[str, float],
        left_surface_normal_world: Mapping[str, float],
        right_surface_point_world: Mapping[str, float],
        right_surface_normal_world: Mapping[str, float], *,
        surface_clearance_cm: float = 4.5, alpha: float = 1.0,
    ) -> bool:
        value = self._get_navigation_library().SetNavigationHandSurfaceContactIK(
            Humanoid=self._get_humanoid_handle(humanoid),
            Target=target_actor,
            LeftContactWorld=self._destination(left_contact_world),
            RightContactWorld=self._destination(right_contact_world),
            LeftSurfacePointWorld=self._destination(left_surface_point_world),
            LeftSurfaceNormalWorld=self._destination(left_surface_normal_world),
            RightSurfacePointWorld=self._destination(right_surface_point_world),
            RightSurfaceNormalWorld=self._destination(right_surface_normal_world),
            SurfaceClearanceCm=float(surface_clearance_cm),
            Alpha=float(alpha), as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def set_box_hand_grip(
        self, humanoid: Humanoid, target_actor: Any,
        box_center_local_cm: tuple[float, float, float],
        box_half_extent_cm: tuple[float, float, float],
        left_surface_normal_local: tuple[float, float, float],
        right_surface_normal_local: tuple[float, float, float], *,
        alpha: float = 1.0, align_wrist: bool = True,
    ) -> bool:
        """Project fingertip targets onto stable box faces.

        ``align_wrist=False`` is the HoiNav contact-polish contract: the
        validated authored wrist and every arm ancestor remain untouched while
        only the ten digit chains are solved.
        """
        vector = lambda xyz: dict(zip("XYZ", (float(x) for x in xyz)))
        value = self._get_navigation_library().SetBoxHandGrip(
            Humanoid=self._get_humanoid_handle(humanoid),
            Target=target_actor,
            BoxCenterLocal=vector(box_center_local_cm),
            BoxHalfExtentCm=vector(box_half_extent_cm),
            Alpha=float(alpha),
            LeftPreferredSurfaceNormalLocal=vector(left_surface_normal_local),
            RightPreferredSurfaceNormalLocal=vector(right_surface_normal_local),
            bAlignWrist=bool(align_wrist),
            as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def clear_box_hand_grip(self, humanoid: Humanoid) -> bool:
        value = self._get_navigation_library().ClearBoxHandGrip(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def set_navigation_hand_contact_ik_alpha(
        self, humanoid: Humanoid, alpha: float,
    ) -> bool:
        value = self._get_navigation_library().SetNavigationHandContactIKAlpha(
            Humanoid=self._get_humanoid_handle(humanoid),
            Alpha=float(alpha), as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def clear_navigation_hand_contact_ik(self, humanoid: Humanoid) -> bool:
        value = self._get_navigation_library().ClearNavigationHandContactIK(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True,
        )
        if isinstance(value, dict):
            return bool(value.get("ReturnValue", value.get("return_value", False)))
        return bool(value)

    def cancel_navigation(self, humanoid: Humanoid) -> NavigationStatus:
        value = self._get_navigation_library().CancelNavigation(
            Humanoid=self._get_humanoid_handle(humanoid),
            as_dict=True,
        )
        return navigation_status_from_spear(value)
