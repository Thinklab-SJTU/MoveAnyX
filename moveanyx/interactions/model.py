"""Backend-independent humanoid-object interaction API."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from moveanyx.backend import Backend
    from moveanyx.humanoid import Humanoid


class Interaction(ABC):
    """A reusable interaction request understood through the Backend contract."""

    @property
    @abstractmethod
    def kind(self) -> str:
        """Stable interaction type used for backend dispatch."""

    @abstractmethod
    def validate(self) -> None:
        """Reject invalid parameters before any backend call."""


class DoorMode(str, Enum):
    """Which side of the door motion the humanoid applies force toward."""

    PUSH = "push"
    PULL = "pull"
    CLOSE = "close"


@dataclass(frozen=True)
class DoorInteraction(Interaction):
    """Approach a hinged door, trigger its handle, and traverse the doorway."""

    mode: DoorMode | str = DoorMode.PUSH
    use_handle: bool = True
    open_angle_degrees: float = 95.0
    # Door reach needs room for the shoulder/elbow chain.  The SPEAR backend
    # still evaluates a per-frame candidate stance, while this value supplies
    # the navigation handoff target. 46 cm leaves the SMPL-X elbow in a usable
    # 110--125 degree range for the authored reach while retaining hand contact.
    approach_distance_cm: float = 46.0
    crossing_distance_cm: float = 150.0
    navigation_speed_cm_per_second: float = 150.0
    doorway_speed_cm_per_second: float = 90.0
    navigation_acceptance_radius_cm: float = 12.0

    @property
    def kind(self) -> str:
        return "open_door"

    @property
    def normalized_mode(self) -> DoorMode:
        try:
            return DoorMode(self.mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in DoorMode)
            raise ValueError(f"open_door mode must be one of: {choices}") from error

    def validate(self) -> None:
        mode = self.normalized_mode
        if mode in {DoorMode.PULL, DoorMode.CLOSE} and not self.use_handle:
            raise ValueError(f"{mode.value} doors require a handle")
        if not isfinite(self.open_angle_degrees) or not 70.0 <= self.open_angle_degrees <= 120.0:
            raise ValueError("open_door angle must be between 70 and 120 degrees")
        for name, value in (
            ("approach_distance_cm", self.approach_distance_cm),
            ("crossing_distance_cm", self.crossing_distance_cm),
            ("navigation_speed_cm_per_second", self.navigation_speed_cm_per_second),
            ("doorway_speed_cm_per_second", self.doorway_speed_cm_per_second),
            ("navigation_acceptance_radius_cm", self.navigation_acceptance_radius_cm),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"open_door {name} must be finite and positive")


@dataclass(frozen=True)
class SitInteraction(Interaction):
    """Approach a seat, sit, hold the seated pose, and stand back up."""

    animation_asset: str = "/Game/SMPL_ACTIONS/HiPHISit/HiPHI_Sit_0007_0_160.HiPHI_Sit_0007_0_160"
    action_name: str = "sit_down"
    pause_after_seconds: float | None = 8.0
    seated_hold_seconds: float = 1.5
    stand_up: bool = True
    stand_action_name: str = "stand_up"
    stand_start_position_seconds: float | None = None
    approach_standoff_cm: float = 30.0
    navigation_speed_cm_per_second: float = 150.0
    navigation_acceptance_radius_cm: float = 8.0

    @property
    def kind(self) -> str:
        return "sit"

    def validate(self) -> None:
        if not self.animation_asset or not self.action_name:
            raise ValueError("sit animation_asset cannot be empty")
        if (self.pause_after_seconds is not None
                and (not isfinite(self.pause_after_seconds) or self.pause_after_seconds <= 0.0)):
            raise ValueError("sit pause_after_seconds must be finite and positive")
        if not isfinite(self.seated_hold_seconds) or self.seated_hold_seconds < 0.0:
            raise ValueError("sit seated_hold_seconds must be finite and non-negative")
        if self.stand_up and not self.stand_action_name:
            raise ValueError("sit stand_action_name cannot be empty when stand_up is enabled")
        if (self.stand_up and self.pause_after_seconds is None
                and self.stand_start_position_seconds is None):
            raise ValueError(
                "sit requires pause_after_seconds or stand_start_position_seconds "
                "when stand_up is enabled"
            )
        if (self.stand_start_position_seconds is not None and
                (not isfinite(self.stand_start_position_seconds)
                 or self.stand_start_position_seconds <= 0.0)):
            raise ValueError(
                "sit stand_start_position_seconds must be finite and positive"
            )
        for name, value in (
            ("approach_standoff_cm", self.approach_standoff_cm),
            ("navigation_speed_cm_per_second", self.navigation_speed_cm_per_second),
            ("navigation_acceptance_radius_cm", self.navigation_acceptance_radius_cm),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"sit {name} must be finite and positive")


class InteractionMode(str, Enum):
    """How the engine couples the humanoid pose to the target object."""

    ANIMATION = "animation"
    PHYSICAL = "physical"


class InteractionPhysicsBackend(str, Enum):
    """Physical rigid-body solver hosted by the active UE runtime."""

    CHAOS = "chaos"
    MUJOCO = "mujoco"


class CarryHoldDirection(str, Enum):
    """Object surface supported by the humanoid's two hands."""

    BOTTOM = "bottom"
    SIDE = "side"


@dataclass(frozen=True)
class PushInteraction(Interaction):
    """Navigate behind a target, then perform a stationary two-hand push."""

    mode: InteractionMode | str = InteractionMode.ANIMATION
    physics_backend: InteractionPhysicsBackend | str = InteractionPhysicsBackend.CHAOS
    # The strict body clip keeps a relaxed, planar hand. Runtime palm and
    # skinned-surface IK provide the object contact without the fitted clip's
    # twisted finger pose.
    animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_push.interaction_push"
    )
    stop_animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_push_stop.interaction_push_stop"
    )
    surface_clearance_cm: float = 0.0
    hand_surface_padding_cm: float = 2.75
    palm_alignment_alpha: float = 1.0
    height_cm: float | None = None
    max_reach_scale: float = 1.08
    blend_in_seconds: float = 0.25
    face_target: bool = True
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    stand_off_cm: float = 35.0
    navigation_speed: float = 200.0
    navigation_acceptance_radius: float = 8.0
    draw_debug: bool = False
    attachment_bone: str = ""
    physical_force: float = 500000.0
    speed_cm_per_second: float = 25.0
    animation_reference_speed_cm_per_second: float | None = None
    min_animation_play_rate: float = 0.25
    max_animation_play_rate: float = 3.0
    physical_mass_kg: float | None = None
    destination: tuple[float, float, float] | None = None
    destination_tolerance_cm: float = 5.0

    @property
    def kind(self) -> str:
        return "push"

    @property
    def normalized_mode(self) -> InteractionMode:
        try:
            return InteractionMode(self.mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in InteractionMode)
            raise ValueError(f"{self.kind} mode must be one of: {choices}") from error

    @property
    def normalized_physics_backend(self) -> InteractionPhysicsBackend:
        try:
            return InteractionPhysicsBackend(self.physics_backend)
        except ValueError as error:
            choices = ", ".join(backend.value for backend in InteractionPhysicsBackend)
            raise ValueError(f"{self.kind} physics_backend must be one of: {choices}") from error

    def validate(self) -> None:
        mode = self.normalized_mode
        physics_backend = self.normalized_physics_backend
        label = self.kind
        if mode is not InteractionMode.PHYSICAL and physics_backend is not InteractionPhysicsBackend.CHAOS:
            raise ValueError(f"{label} physics_backend can only be selected in physical mode")
        if len(self.direction) != 3:
            raise ValueError(f"{label} direction must contain exactly three components")
        direction = tuple(float(component) for component in self.direction)
        if not all(isfinite(component) for component in direction):
            raise ValueError(f"{label} direction components must be finite")
        if direction[0] * direction[0] + direction[1] * direction[1] <= 1e-12:
            raise ValueError(f"{label} direction must have a non-zero horizontal component")
        if self.stand_off_cm < 0.0:
            raise ValueError(f"{label} stand_off_cm cannot be negative")
        if self.navigation_speed < 0.0 or self.navigation_acceptance_radius < 0.0:
            raise ValueError(f"{label} navigation speed and acceptance radius cannot be negative")
        if not self.animation_asset:
            raise ValueError(f"{label} animation_asset cannot be empty")
        if not self.stop_animation_asset:
            raise ValueError(f"{label} stop_animation_asset cannot be empty")
        if self.surface_clearance_cm < 0.0:
            raise ValueError(f"{label} surface_clearance_cm cannot be negative")
        if self.hand_surface_padding_cm < 0.0:
            raise ValueError(f"{label} hand_surface_padding_cm cannot be negative")
        if not 0.0 <= self.palm_alignment_alpha <= 1.0:
            raise ValueError(f"{label} palm_alignment_alpha must be between zero and one")
        if self.height_cm is not None and (
                not isfinite(self.height_cm) or self.height_cm < 0.0):
            raise ValueError(f"{label} height_cm must be finite and non-negative when specified")
        if self.max_reach_scale < 1.0:
            raise ValueError(f"{label} max_reach_scale must be at least 1.0")
        if self.blend_in_seconds < 0.0:
            raise ValueError(f"{label} blend_in_seconds cannot be negative")
        if self.physical_force < 0.0:
            raise ValueError(f"{label} physical_force cannot be negative")
        if self.speed_cm_per_second < 0.0:
            raise ValueError(f"{label} speed_cm_per_second cannot be negative")
        if (self.animation_reference_speed_cm_per_second is not None
                and self.animation_reference_speed_cm_per_second <= 0.0):
            raise ValueError(
                f"{label} animation_reference_speed_cm_per_second must be positive when specified"
            )
        if self.min_animation_play_rate <= 0.0:
            raise ValueError(f"{label} min_animation_play_rate must be positive")
        if self.max_animation_play_rate < self.min_animation_play_rate:
            raise ValueError(
                f"{label} max_animation_play_rate cannot be below min_animation_play_rate"
            )
        if self.physical_mass_kg is not None and self.physical_mass_kg <= 0.0:
            raise ValueError(f"{label} physical_mass_kg must be positive when specified")
        if self.destination is not None:
            if len(self.destination) != 3:
                raise ValueError(f"{label} destination must contain exactly three components")
            destination = tuple(float(component) for component in self.destination)
            if not all(isfinite(component) for component in destination):
                raise ValueError(f"{label} destination components must be finite")
        if (not isfinite(self.destination_tolerance_cm)
                or self.destination_tolerance_cm < 0.0):
            raise ValueError(
                f"{label} destination_tolerance_cm must be finite and non-negative"
            )


@dataclass(frozen=True)
class PullInteraction(PushInteraction):
    """Navigate ahead of a target, face it, and pull it toward a destination."""

    # Pulling needs a longer body-to-surface gap than pushing: it keeps the
    # elbows in a useful range and lets the target retreat without crossing
    # the character's capsule, legs, or feet.
    stand_off_cm: float = 60.0

    animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_pull.interaction_pull"
    )
    stop_animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_pull_stop.interaction_pull_stop"
    )

    @property
    def kind(self) -> str:
        return "pull"


@dataclass(frozen=True)
class KickInteraction(Interaction):
    """Approach a movable object, kick it with one leg, and let physics respond."""

    mode: InteractionMode | str = InteractionMode.PHYSICAL
    animation_asset: str = (
        "/Game/SMPL_ACTIONS/MotionLibrary/idle_neutral.idle_neutral"
    )
    foot: str = "right"
    stand_off_cm: float = 48.0
    height_cm: float | None = None
    foot_surface_offset_cm: float = 11.0
    windup_distance_cm: float = 18.0
    windup_lift_cm: float = 13.0
    windup_seconds: float = 0.45
    strike_seconds: float = 0.24
    recover_seconds: float = 0.55
    impulse_kg_cm_per_second: float = 4200.0
    physical_mass_kg: float | None = 12.0
    navigation_speed: float = 180.0
    navigation_acceptance_radius: float = 5.0
    face_target: bool = True
    draw_debug: bool = False

    @property
    def kind(self) -> str:
        return "kick"

    @property
    def normalized_mode(self) -> InteractionMode:
        try:
            return InteractionMode(self.mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in InteractionMode)
            raise ValueError(f"kick mode must be one of: {choices}") from error

    def validate(self) -> None:
        if self.normalized_mode is not InteractionMode.PHYSICAL:
            raise ValueError("kick currently requires physical mode")
        if not self.animation_asset:
            raise ValueError("kick animation_asset cannot be empty")
        if self.foot not in {"left", "right"}:
            raise ValueError("kick foot must be 'left' or 'right'")
        positive = (
            ("stand_off_cm", self.stand_off_cm),
            ("windup_seconds", self.windup_seconds),
            ("strike_seconds", self.strike_seconds),
            ("recover_seconds", self.recover_seconds),
            ("impulse_kg_cm_per_second", self.impulse_kg_cm_per_second),
            ("navigation_speed", self.navigation_speed),
        )
        for name, value in positive:
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"kick {name} must be finite and positive")
        non_negative = (
            ("foot_surface_offset_cm", self.foot_surface_offset_cm),
            ("windup_distance_cm", self.windup_distance_cm),
            ("windup_lift_cm", self.windup_lift_cm),
            ("navigation_acceptance_radius", self.navigation_acceptance_radius),
        )
        for name, value in non_negative:
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"kick {name} must be finite and non-negative")
        if self.height_cm is not None and (
                not isfinite(self.height_cm) or self.height_cm < 0.0):
            raise ValueError("kick height_cm must be finite and non-negative")
        if self.physical_mass_kg is not None and (
                not isfinite(self.physical_mass_kg) or self.physical_mass_kg <= 0.0):
            raise ValueError("kick physical_mass_kg must be positive when specified")


@dataclass(frozen=True)
class BoxingInteraction(Interaction):
    """Navigate to a target, strike it with one fist, and let physics respond."""

    mode: InteractionMode | str = InteractionMode.PHYSICAL
    animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_hold_idle.interaction_hold_idle"
    )
    hand: str = "right"
    stand_off_cm: float = 58.0
    height_cm: float | None = None
    fist_surface_offset_cm: float = 9.0
    windup_distance_cm: float = 24.0
    windup_seconds: float = 0.34
    strike_seconds: float = 0.18
    recover_seconds: float = 0.46
    impulse_kg_cm_per_second: float = 2600.0
    physical_mass_kg: float | None = None
    navigation_speed: float = 180.0
    navigation_acceptance_radius: float = 5.0
    face_target: bool = True
    draw_debug: bool = False

    @property
    def kind(self) -> str:
        return "boxing"

    @property
    def normalized_mode(self) -> InteractionMode:
        try:
            return InteractionMode(self.mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in InteractionMode)
            raise ValueError(f"boxing mode must be one of: {choices}") from error

    def validate(self) -> None:
        if self.normalized_mode is not InteractionMode.PHYSICAL:
            raise ValueError("boxing currently requires physical mode")
        if not self.animation_asset:
            raise ValueError("boxing animation_asset cannot be empty")
        if self.hand not in {"left", "right"}:
            raise ValueError("boxing hand must be 'left' or 'right'")
        for name, value in (
            ("stand_off_cm", self.stand_off_cm),
            ("windup_seconds", self.windup_seconds),
            ("strike_seconds", self.strike_seconds),
            ("recover_seconds", self.recover_seconds),
            ("impulse_kg_cm_per_second", self.impulse_kg_cm_per_second),
            ("navigation_speed", self.navigation_speed),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"boxing {name} must be finite and positive")
        for name, value in (
            ("fist_surface_offset_cm", self.fist_surface_offset_cm),
            ("windup_distance_cm", self.windup_distance_cm),
            ("navigation_acceptance_radius", self.navigation_acceptance_radius),
        ):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"boxing {name} must be finite and non-negative")
        if self.height_cm is not None and (
                not isfinite(self.height_cm) or self.height_cm < 0.0):
            raise ValueError("boxing height_cm must be finite and non-negative")
        if self.physical_mass_kg is not None and (
                not isfinite(self.physical_mass_kg) or self.physical_mass_kg <= 0.0):
            raise ValueError("boxing physical_mass_kg must be positive when specified")


@dataclass(frozen=True)
class PressButtonInteraction(Interaction):
    """Navigate to a task button, press it with one hand, hold, and release."""

    mode: InteractionMode | str = InteractionMode.ANIMATION
    animation_asset: str = "press_button"
    hand: str = "right"
    # This is a lower bound. The native approach solver normally increases it
    # from the selected skeleton's arm length so the elbow is not over-bent.
    stand_off_cm: float = 35.0
    auto_fit_stand_off: bool = True
    preferred_arm_extension: float = 0.86
    palm_surface_offset_cm: float = 3.0
    index_finger_reach_cm: float = 2.0
    reach_seconds: float = 1.40
    press_seconds: float = 0.24
    hold_seconds: float = 0.18
    recover_seconds: float = 1.20
    navigation_speed: float = 150.0
    navigation_acceptance_radius: float = 5.0
    face_target: bool = True
    draw_debug: bool = False

    @property
    def kind(self) -> str:
        return "press_button"

    @property
    def normalized_mode(self) -> InteractionMode:
        try:
            return InteractionMode(self.mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in InteractionMode)
            raise ValueError(f"press_button mode must be one of: {choices}") from error

    def validate(self) -> None:
        if self.normalized_mode is not InteractionMode.ANIMATION:
            raise ValueError("press_button currently requires animation mode")
        if not self.animation_asset:
            raise ValueError("press_button animation_asset cannot be empty")
        if self.hand not in {"left", "right"}:
            raise ValueError("press_button hand must be 'left' or 'right'")
        for name, value in (
            ("stand_off_cm", self.stand_off_cm),
            ("reach_seconds", self.reach_seconds),
            ("press_seconds", self.press_seconds),
            ("recover_seconds", self.recover_seconds),
            ("navigation_speed", self.navigation_speed),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"press_button {name} must be finite and positive")
        for name, value in (
            ("palm_surface_offset_cm", self.palm_surface_offset_cm),
            ("index_finger_reach_cm", self.index_finger_reach_cm),
            ("hold_seconds", self.hold_seconds),
            ("navigation_acceptance_radius", self.navigation_acceptance_radius),
        ):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"press_button {name} must be finite and non-negative")
        if not isfinite(self.preferred_arm_extension) or not 0.5 <= self.preferred_arm_extension <= 0.98:
            raise ValueError(
                "press_button preferred_arm_extension must be finite and between 0.5 and 0.98"
            )


@dataclass(frozen=True)
class CarryInteraction(Interaction):
    """Pick up, carry, and put down an object using two simultaneous grips."""

    mode: InteractionMode | str = InteractionMode.ANIMATION
    # Optional Chaos mass override. Zero preserves the asset's authored mass.
    physical_mass_kg: float = 8.0
    # Compliant, force-limited two-wrist grasp used only in physical mode.
    physical_grip_linear_limit_cm: float = 3.0
    physical_grip_stiffness: float = 180.0
    physical_grip_damping: float = 28.0
    physical_grip_max_force_newtons: float = 220.0
    physical_grip_break_force_newtons: float = 320.0
    physical_grip_break_distance_cm: float = 18.0
    hold_direction: CarryHoldDirection | str = CarryHoldDirection.BOTTOM
    pickup_animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_hold_down.interaction_hold_down"
    )
    pickup_animation_contains_lift: bool = False
    idle_animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_hold_idle.interaction_hold_idle"
    )
    walk_animation_asset: str = (
        "/Game/SMPL_ACTIONS/Sep13StrictInteraction/"
        "interaction_hold_walk.interaction_hold_walk"
    )
    loop_walk_animation: bool = True
    # Optional authored placement clip. When absent, legacy carry reverses
    # pickup; motion-search plans should always supply an independent clip.
    place_animation_asset: str = ""
    destination: tuple[float, float, float] | None = None
    stand_off_cm: float = 45.0
    navigation_speed: float = 200.0
    navigation_acceptance_radius: float = 8.0
    speed_cm_per_second: float = 80.0
    walk_animation_reference_speed_cm_per_second: float = 0.0
    destination_tolerance_cm: float = 5.0
    # Object-origin height relative to the humanoid actor origin. 45 cm places
    # an ordinary box at the chest for the default SMPL-X humanoid.
    carry_height: float = 45.0
    # Lift clear of the current/target support before changing travel height.
    lift_clearance_cm: float = 5.0
    pickup_body_lowering_cm: float = 0.0
    adjust_duration_seconds: float = 0.6
    max_retreat_cm: float = 250.0
    # Compatibility alias for callers written before ``carry_height`` became
    # the public domain parameter. When supplied, it takes precedence.
    carry_height_cm: float | None = None
    carry_forward_cm: float = 42.0
    animation_vertical_motion_scale: float = 1.0
    animation_lateral_motion_scale: float = 1.0
    max_animation_vertical_offset_cm: float = 8.0
    max_animation_lateral_offset_cm: float = 6.0
    grip_half_width_scale: float = 0.50
    grip_forward_scale: float = 0.75
    grip_height_from_bottom_cm: float = 0.0
    side_grip_height_fraction: float = 0.25
    side_contact_tolerance_cm: float = 22.0
    # Zero preserves legacy wrist-to-knuckle spacing. Positive values model
    # palm thickness along the side-face normal.
    side_palm_thickness_cm: float = 0.0
    entry_blend_seconds: float = 0.35
    reach_duration_seconds: float = 0.6
    lift_duration_seconds: float = 0.8
    lower_duration_seconds: float = 0.8
    release_duration_seconds: float = 0.35
    max_reach_scale: float = 1.25
    carry_ik_alpha: float = 1.0
    min_lift_ik_alpha: float = 0.08
    lift_ik_full_error_cm: float = 14.0
    max_placement_crouch_alpha: float = 0.70
    palm_alignment_alpha: float = 1.0
    face_target: bool = True
    draw_debug: bool = False

    @property
    def kind(self) -> str:
        return "carry"

    @property
    def normalized_mode(self) -> InteractionMode:
        try:
            return InteractionMode(self.mode)
        except ValueError as error:
            choices = ", ".join(mode.value for mode in InteractionMode)
            raise ValueError(f"carry mode must be one of: {choices}") from error

    @property
    def normalized_hold_direction(self) -> CarryHoldDirection:
        try:
            return CarryHoldDirection(self.hold_direction)
        except ValueError as error:
            choices = ", ".join(direction.value for direction in CarryHoldDirection)
            raise ValueError(
                f"carry hold_direction must be one of: {choices}"
            ) from error

    def validate(self) -> None:
        for name, asset in (
            ("pickup_animation_asset", self.pickup_animation_asset),
            ("idle_animation_asset", self.idle_animation_asset),
            ("walk_animation_asset", self.walk_animation_asset),
        ):
            if not asset:
                raise ValueError(f"carry {name} cannot be empty")
        if self.destination is not None:
            if len(self.destination) != 3:
                raise ValueError("carry destination must contain exactly three components")
            if not all(isfinite(float(value)) for value in self.destination):
                raise ValueError("carry destination components must be finite")
        non_negative = {
            "stand_off_cm": self.stand_off_cm,
            "pickup_body_lowering_cm": self.pickup_body_lowering_cm,
            "navigation_speed": self.navigation_speed,
            "navigation_acceptance_radius": self.navigation_acceptance_radius,
            "speed_cm_per_second": self.speed_cm_per_second,
            "walk_animation_reference_speed_cm_per_second": self.walk_animation_reference_speed_cm_per_second,
            "destination_tolerance_cm": self.destination_tolerance_cm,
            "animation_vertical_motion_scale": self.animation_vertical_motion_scale,
            "animation_lateral_motion_scale": self.animation_lateral_motion_scale,
            "max_animation_vertical_offset_cm": self.max_animation_vertical_offset_cm,
            "max_animation_lateral_offset_cm": self.max_animation_lateral_offset_cm,
            "grip_height_from_bottom_cm": self.grip_height_from_bottom_cm,
            "side_palm_thickness_cm": self.side_palm_thickness_cm,
            "entry_blend_seconds": self.entry_blend_seconds,
            "physical_mass_kg": self.physical_mass_kg,
            "physical_grip_linear_limit_cm": self.physical_grip_linear_limit_cm,
            "physical_grip_stiffness": self.physical_grip_stiffness,
            "physical_grip_damping": self.physical_grip_damping,
            "physical_grip_max_force_newtons": self.physical_grip_max_force_newtons,
            "physical_grip_break_force_newtons": self.physical_grip_break_force_newtons,
            "physical_grip_break_distance_cm": self.physical_grip_break_distance_cm,
        }
        for name, value in non_negative.items():
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"carry {name} must be finite and non-negative")
        for name, value in (
            ("physical_grip_linear_limit_cm", self.physical_grip_linear_limit_cm),
            ("physical_grip_stiffness", self.physical_grip_stiffness),
            ("physical_grip_damping", self.physical_grip_damping),
            ("physical_grip_max_force_newtons", self.physical_grip_max_force_newtons),
            ("physical_grip_break_force_newtons", self.physical_grip_break_force_newtons),
        ):
            if value <= 0.0:
                raise ValueError(f"carry {name} must be positive")
        if self.physical_grip_break_distance_cm <= self.physical_grip_linear_limit_cm:
            raise ValueError(
                "carry physical_grip_break_distance_cm must exceed "
                "physical_grip_linear_limit_cm"
            )
        carry_height = self.resolved_carry_height
        if (not isfinite(carry_height)
                or not -100.0 <= carry_height <= 250.0):
            raise ValueError(
                "carry carry_height must be finite and between -100 and 250 cm"
            )

        for name, value in (
            ("reach_duration_seconds", self.reach_duration_seconds),
            ("adjust_duration_seconds", self.adjust_duration_seconds),
            ("lift_clearance_cm", self.lift_clearance_cm),
            ("max_retreat_cm", self.max_retreat_cm),
            ("lift_duration_seconds", self.lift_duration_seconds),
            ("lower_duration_seconds", self.lower_duration_seconds),
            ("release_duration_seconds", self.release_duration_seconds),
            ("side_contact_tolerance_cm", self.side_contact_tolerance_cm),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"carry {name} must be finite and positive")
        if not 0.0 < self.grip_half_width_scale <= 1.0:
            raise ValueError("carry grip_half_width_scale must be in (0, 1]")
        if not 0.0 <= self.grip_forward_scale <= 1.0:
            raise ValueError("carry grip_forward_scale must be in [0, 1]")
        if not 0.0 <= self.side_grip_height_fraction <= 1.0:
            raise ValueError("carry side_grip_height_fraction must be in [0, 1]")
        if self.max_reach_scale < 1.0:
            raise ValueError("carry max_reach_scale must be at least 1.0")
        if not 0.0 <= self.carry_ik_alpha <= 1.0:
            raise ValueError("carry carry_ik_alpha must be between zero and one")
        if not 0.0 <= self.min_lift_ik_alpha <= self.carry_ik_alpha:
            raise ValueError(
                "carry min_lift_ik_alpha must be between zero and carry_ik_alpha"
            )
        if not isfinite(self.lift_ik_full_error_cm) or self.lift_ik_full_error_cm <= 0.0:
            raise ValueError("carry lift_ik_full_error_cm must be finite and positive")
        if not 0.0 <= self.max_placement_crouch_alpha <= 1.0:
            raise ValueError(
                "carry max_placement_crouch_alpha must be between zero and one"
            )
        if not 0.0 <= self.palm_alignment_alpha <= 1.0:
            raise ValueError("carry palm_alignment_alpha must be between zero and one")

    @property
    def resolved_carry_height(self) -> float:
        """Return the canonical humanoid-relative object-origin height in cm."""
        return float(self.carry_height if self.carry_height_cm is None
                     else self.carry_height_cm)


@dataclass(frozen=True)
class InteractionStatus:
    state: str
    kind: str = ""
    phase: str = ""
    mode: str = ""
    target_name: str = ""
    error: str = ""
    left_hand_error_cm: float = 0.0
    right_hand_error_cm: float = 0.0
    left_elbow_interior_angle_degrees: float = 0.0
    right_elbow_interior_angle_degrees: float = 0.0
    left_shoulder_ik_swing_degrees: float = 0.0
    right_shoulder_ik_swing_degrees: float = 0.0
    left_elbow_ik_swing_degrees: float = 0.0
    right_elbow_ik_swing_degrees: float = 0.0
    left_elbow_ik_twist_degrees: float = 0.0
    right_elbow_ik_twist_degrees: float = 0.0
    left_wrist_ik_swing_degrees: float = 0.0
    right_wrist_ik_swing_degrees: float = 0.0
    left_wrist_ik_twist_degrees: float = 0.0
    right_wrist_ik_twist_degrees: float = 0.0
    left_arm_joint_limit_active: bool = False
    right_arm_joint_limit_active: bool = False
    door_handle_press_alpha: float = 0.0
    door_open_angle_degrees: float = 0.0
    kick_foot_error_cm: float = 0.0
    kick_foot_target_world: dict[str, float] | None = None
    kick_target_displacement_cm: float = 0.0
    kick_actor_drift_cm: float = 0.0
    kick_impulse_applied: bool = False
    action_hand_target_world: dict[str, float] | None = None
    action_contact_point_world: dict[str, float] | None = None
    action_target_displacement_cm: float = 0.0
    button_press_alpha: float = 0.0
    action_triggered: bool = False
    left_hand_surface_clearance_cm: float = 0.0
    right_hand_surface_clearance_cm: float = 0.0
    left_hand_forward_extent_cm: float = 0.0
    right_hand_forward_extent_cm: float = 0.0
    using_skinned_hand_surface: bool = False
    left_hand_surface_vertex_count: int = 0
    right_hand_surface_vertex_count: int = 0
    left_palm_angle_error_degrees: float = 180.0
    right_palm_angle_error_degrees: float = 180.0
    left_finger_up_angle_error_degrees: float = 180.0
    right_finger_up_angle_error_degrees: float = 180.0
    requested_contact_height_cm: float = -1.0
    left_contact_height_cm: float = 0.0
    right_contact_height_cm: float = 0.0
    left_grip_curl_alpha: float = 0.0
    right_grip_curl_alpha: float = 0.0
    carry_posture_alpha: float = 0.0
    carry_wrist_height_cm: float = 0.0
    carry_target_bottom_z_cm: float = 0.0
    left_palm_contact_world: dict[str, float] | None = None
    right_palm_contact_world: dict[str, float] | None = None
    carry_contact_depth_offset_cm: float = 0.0
    carry_posture_height_resolved: bool = False
    carry_object_clearance_blocked_this_frame: bool = False
    carry_object_clearance_block_count: int = 0
    carry_object_clearance_blocking_actor: str = ""
    carry_object_clearance_rejected_location_cm: dict[str, float] | None = None
    carry_object_clearance_last_safe_location_cm: dict[str, float] | None = None
    target_attached: bool = False
    target_simulating_physics: bool = False
    physical_grip_active: bool = False
    physical_grip_broken: bool = False
    physical_grip_force_newtons: float = 0.0
    physical_grip_guide_error_cm: float = 0.0
    target_speed_cm_per_second: float = 0.0
    humanoid_speed_cm_per_second: float = 0.0
    animation_reference_speed_cm_per_second: float = 0.0
    root_motion_scale: float = 0.0
    animation_play_rate: float = 1.0
    animation_time_seconds: float = 0.0
    animation_phase: float = 0.0
    authored_phase_speed_cm_per_second: float = 0.0
    requested_profile_speed_cm_per_second: float = 0.0
    requested_travel_cm: float = 0.0
    actual_travel_cm: float = 0.0
    movement_blocked: bool = False
    animation_finished: bool = False
    use_destination: bool = False
    destination: dict[str, float] | None = None
    destination_remaining_distance_cm: float = 0.0
    destination_reached: bool = False
    navigation_state: str = ""
    approach_location: dict[str, float] | None = None
    handle_location: dict[str, float] | None = None
    push_direction: tuple[float, float, float] | None = None
    navigation_remaining_distance_cm: float = 0.0
    navigation_recovery_count: int = 0
    navigation_turning: bool = False
    navigation_locomotion_action: str = ""
    navigation_turn_progress: float = 0.0
    navigation_turn_target_angle: float = 0.0
    navigation_turn_count: int = 0
    navigation_left_foot_planted: bool = False
    navigation_right_foot_planted: bool = False
    navigation_left_foot_lock_error_cm: float = 0.0
    navigation_right_foot_lock_error_cm: float = 0.0
    navigation_max_foot_lock_error_cm: float = 0.0
    route_points: tuple[dict[str, float], ...] = ()
    navmesh_samples: tuple[dict[str, float], ...] = ()
    button_hand_contact_world: dict[str, float] | None = None


class InteractionTarget:
    """A backend-bound reference to an existing world actor."""

    def __init__(
        self, backend: Backend, handle: Any, name: str, *,
        local_bounds_size_cm: tuple[float, float, float] | None = None,
    ):
        self._backend = backend
        self._handle = handle
        self._name = name
        self._local_bounds_size_cm = local_bounds_size_cm

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_valid(self) -> bool:
        return self._handle is not None

    @property
    def local_bounds_size_cm(self) -> tuple[float, float, float] | None:
        """Exact actor-local bounds when the scene declaration provides them."""
        return self._local_bounds_size_cm

    @classmethod
    def find(cls, backend: Backend, name: str) -> InteractionTarget | None:
        return backend.find_interaction_target(name)

    def _get_backend_handle(self, backend: Backend) -> Any:
        if backend is not self._backend:
            raise ValueError("InteractionTarget belongs to a different backend")
        if self._handle is None:
            raise RuntimeError("InteractionTarget is no longer valid in this world")
        return self._handle

    def _invalidate_from_backend(self, backend: Backend) -> None:
        if backend is not self._backend:
            raise ValueError("InteractionTarget belongs to a different backend")
        self._handle = None


def interact(
    humanoid: Humanoid, interaction: Interaction, target: InteractionTarget
) -> InteractionStatus:
    """Functional spelling of ``humanoid.interact(interaction, target)``."""
    return humanoid.interact(interaction, target)
