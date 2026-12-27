"""Backend contract for world, humanoid, and sensor operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Iterable, Mapping, TYPE_CHECKING
from weakref import WeakSet

if TYPE_CHECKING:
    from ..humanoid import AnimationRequest, AnimationStatus, AnimationStatusFuture, Humanoid, HumanoidConfig
    from moveanyx.interactions.model import Interaction, InteractionStatus, InteractionTarget
    from ..navigation import NavigationStatus
    from ..sensor import Sensor, SensorCaptureFuture, SensorConfig, SensorFrame, SensorMount, SensorPose


class Backend(ABC):
    """Backend-independent contract used by user-facing domain objects."""

    def __init__(self) -> None:
        self._world_generation = 0
        self._humanoids: WeakSet[Humanoid] = WeakSet()
        self._sensors: WeakSet[Sensor] = WeakSet()
        self._interaction_targets: WeakSet[InteractionTarget] = WeakSet()

    def _create_interaction_target(
        self, handle: Any, name: str,
        local_bounds_size_cm: tuple[float, float, float] | None = None,
    ) -> InteractionTarget:
        from moveanyx.interactions.model import InteractionTarget

        target = InteractionTarget(
            self, handle, name, local_bounds_size_cm=local_bounds_size_cm,
        )
        self._interaction_targets.add(target)
        return target

    def _get_interaction_target_handle(self, target: InteractionTarget) -> Any:
        return target._get_backend_handle(self)

    def _invalidate_all_interaction_targets(self) -> None:
        for target in tuple(self._interaction_targets):
            target._invalidate_from_backend(self)
        self._interaction_targets.clear()

    def set_hoi_nav_humanoid_appearance(self, actor, appearance):
        """Assign visual-only skin and clothing to a replay humanoid."""
        raise NotImplementedError("This backend does not implement replay human appearance")

    def set_hoi_nav_object_appearance(self, actor, appearance, *, role="target_object"):
        """Apply visual-only appearance without changing geometry, motion or physics."""
        raise NotImplementedError("This backend does not implement HOI object appearance")

    def get_hoi_nav_replay_root_poses(self, replay: Any, embodiment: str) -> Any:
        """Optional executed root track, public cm/XYZW, before layout offsets.

        Return None to use the replay package's mesh root representation.
        Backends with a different structural root must supply their own track.
        """
        return None

    def spawn_actor(self, resource, *, location=None, rotation=None):
        raise NotImplementedError("Backend has no generic actor resource adapter")

    def find_actor(self, name):
        raise NotImplementedError("Backend has no generic actor lookup")

    def entity_identity(self, entity):
        """Stable identity for checking whether two pool entries share one actor."""
        from ..humanoid import Humanoid
        native = self._get_humanoid_handle(entity) if isinstance(entity, Humanoid) else entity
        return id(native)

    def destroy_actor(self, actor):
        raise NotImplementedError("Backend has no generic actor destruction")

    def get_entity_pose(self, entity):
        raise NotImplementedError("Backend has no generic entity pose readback")

    def set_entity_pose(self, entity, pose):
        raise NotImplementedError("Backend has no generic entity pose write")

    def get_entity_state(self, entity):
        raise NotImplementedError("Backend has no generic entity state readback")

    def set_entity_state(self, entity, *, visible=None, collision=None):
        raise NotImplementedError("Backend has no generic entity state write")

    def check_hoi_entity_binding(self, humanoid, target, embodiment):
        raise NotImplementedError("Backend has no logical entity binding for HOI")

    def validate_hoi_sensor_mount(self, mount: SensorMount, *, object_target: bool) -> None:
        raise NotImplementedError("Backend has no sensor mount transfer for HOI")

    @property
    def world_generation(self) -> int:
        return self._world_generation

    def _create_humanoid(self, handle: Any, config: HumanoidConfig) -> Humanoid:
        from ..humanoid import Humanoid

        humanoid = Humanoid(self, handle, config)
        self._humanoids.add(humanoid)
        return humanoid

    def _get_humanoid_handle(self, humanoid: Humanoid) -> Any:
        return humanoid._get_backend_handle(self)

    def _invalidate_all_humanoids(self) -> None:
        for humanoid in tuple(self._humanoids):
            humanoid._invalidate_from_backend(self)
        self._humanoids.clear()

    def invalidate_humanoid(self, humanoid: Humanoid) -> None:
        self._get_humanoid_handle(humanoid)
        humanoid._invalidate_from_backend(self)
        self._humanoids.discard(humanoid)

    def _create_sensor(self, handle: Any, config: SensorConfig) -> Sensor:
        from ..sensor import Sensor

        sensor = Sensor(self, handle, config)
        self._sensors.add(sensor)
        return sensor

    def _get_sensor_handle(self, sensor: Sensor) -> Any:
        return sensor._get_backend_handle(self)

    def _invalidate_all_sensors(self) -> None:
        for sensor in tuple(self._sensors):
            sensor._invalidate_from_backend(self)
        self._sensors.clear()

    def invalidate_sensor(self, sensor: Sensor) -> None:
        self._get_sensor_handle(sensor)
        sensor._invalidate_from_backend(self)
        self._sensors.discard(sensor)

    @abstractmethod
    def load_world(self, level_name: str, **kwargs: Any) -> Any:
        """Replace the current world and return the backend's new world scope."""

    @abstractmethod
    def call(self, function: Callable[[], Any]) -> Any:
        """Execute one domain operation in the backend's required frame scope."""

    @abstractmethod
    def start_world(self) -> Any:
        """Enter the backend's running world state."""

    @abstractmethod
    def step_world(
        self,
        frames: int = 1,
        *,
        render: bool = True,
        before_step: Callable[[], Any] | None = None,
        after_step: Callable[[], Any] | None = None,
    ) -> Any:
        """Advance control frames and invoke after_step once per committed frame."""

    def validate_step_options(self, *, render: bool = True) -> None:
        """Reject unsupported modes before changing simulation or task state."""
        if not render:
            raise NotImplementedError(f"{type(self).__name__} does not support render-free stepping")

    @abstractmethod
    def stop_world(self) -> Any:
        """Pause or stop the backend's current world."""

    def enable_automatic_locomotion(self, humanoid, *, speed=55.0, draw_debug=False):
        raise NotImplementedError("This backend does not support automatic locomotion")

    def disable_automatic_locomotion(self, humanoid):
        raise NotImplementedError("This backend does not support automatic locomotion")

    def locomotion_status(self, humanoid):
        raise NotImplementedError("This backend does not support automatic locomotion")

    @abstractmethod
    def spawn_humanoid(
        self,
        config: HumanoidConfig,
        *,
        location: dict[str, float] | None = None,
        ground_location: dict[str, float] | None = None,
        rotation: dict[str, float] | None = None,
    ) -> Humanoid:
        """Spawn a humanoid by actor center or by a point under its capsule."""

    @abstractmethod
    def find_humanoid(self, name: str) -> Humanoid | None:
        """Bind a domain Humanoid to an existing actor in the current world."""

    @abstractmethod
    def navigate_to(
        self,
        humanoid: Humanoid,
        destination: Mapping[str, float],
        *,
        speed: float = 200.0,
        acceptance_radius: float = 15.0,
    ) -> NavigationStatus:
        """Start native navigation toward a world-space destination."""

    @abstractmethod
    def navigation_status(self, humanoid: Humanoid) -> NavigationStatus:
        """Read the current native navigation request state."""

    @abstractmethod
    def cancel_navigation(self, humanoid: Humanoid) -> NavigationStatus:
        """Cancel the current native navigation request."""

    @abstractmethod
    def play_animation(
        self, humanoid: Humanoid, action: str, *, loop: bool = False
    ) -> AnimationStatus:
        """Start an animation and return its accepted state."""

    @abstractmethod
    def play_animation_async(
        self, humanoid: Humanoid, action: str, *, loop: bool = False
    ) -> AnimationStatusFuture:
        """Start an animation through the backend's result-bearing async path."""

    @abstractmethod
    def send_animation(
        self, humanoid: Humanoid, action: str, *, loop: bool = False
    ) -> None:
        """Start an animation through the backend's fire-and-forget path."""

    @abstractmethod
    def schedule_animations(
        self, humanoid: Humanoid, actions: Iterable[AnimationRequest]
    ) -> AnimationStatus:
        """Replace the deterministic animation schedule."""

    @abstractmethod
    def schedule_animations_async(
        self, humanoid: Humanoid, actions: Iterable[AnimationRequest]
    ) -> AnimationStatusFuture:
        """Replace the schedule through a result-bearing async path."""

    @abstractmethod
    def send_schedule(
        self, humanoid: Humanoid, actions: Iterable[AnimationRequest]
    ) -> None:
        """Replace the schedule through a fire-and-forget path."""

    @abstractmethod
    def animation_status(self, humanoid: Humanoid) -> AnimationStatus:
        """Read the current animation state."""

    @abstractmethod
    def animation_status_async(self, humanoid: Humanoid) -> AnimationStatusFuture:
        """Read animation state through a result-bearing async path."""

    @abstractmethod
    def stop_animation(self, humanoid: Humanoid) -> AnimationStatus:
        """Stop animation playback and return the resulting state."""

    @abstractmethod
    def stop_animation_async(self, humanoid: Humanoid) -> AnimationStatusFuture:
        """Stop playback through a result-bearing async path."""

    @abstractmethod
    def send_stop_animation(self, humanoid: Humanoid) -> None:
        """Stop playback through a fire-and-forget path."""

    @abstractmethod
    def destroy_humanoid(self, humanoid: Humanoid) -> None:
        """Destroy a humanoid owned by this backend."""

    @abstractmethod
    def find_interaction_target(self, name: str) -> InteractionTarget | None:
        """Bind to an existing world actor without exposing a backend handle."""

    @abstractmethod
    def start_interaction(
        self, humanoid: Humanoid, interaction: Interaction, target: InteractionTarget
    ) -> InteractionStatus:
        """Start a typed humanoid-object interaction."""

    @abstractmethod
    def interaction_status(self, humanoid: Humanoid) -> InteractionStatus:
        """Read the current interaction state and contact errors."""

    @abstractmethod
    def stop_interaction(self, humanoid: Humanoid) -> InteractionStatus:
        """Stop the active interaction and restore normal animation."""

    @abstractmethod
    def list_sensor_types(self) -> Mapping[str, str]:
        """Return logical and native sensor channel names supported by the backend."""

    @abstractmethod
    def spawn_sensor(self, config: SensorConfig, *, mount: SensorMount | None = None) -> Sensor:
        """Spawn and initialize a world-scoped sensor."""

    @abstractmethod
    def get_sensor_actor(self, sensor: Sensor) -> Any:
        """Return the backend-native actor handle."""

    @abstractmethod
    def attach_sensor(self, sensor: Sensor, mount: SensorMount) -> None:
        """Attach a sensor to an actor, component, bone, or socket."""

    @abstractmethod
    def set_sensor_pose(self, sensor: Sensor, pose: SensorPose, *, relative: bool = False) -> None:
        """Set a sensor pose in world or parent-relative coordinates."""

    @abstractmethod
    def capture_sensor(self, sensor: Sensor, *, copy: bool = True) -> SensorFrame:
        """Read all configured channels."""

    @abstractmethod
    def capture_sensor_async(self, sensor: Sensor, *, copy: bool = True) -> SensorCaptureFuture:
        """Schedule reads for all configured channels."""

    @abstractmethod
    def capture_sensor_trajectory(
        self,
        sensor: Sensor,
        poses: Iterable[SensorPose | Mapping[str, float] | Any],
        *,
        relative: bool = False,
        single_step: bool = True,
        copy: bool = True,
    ) -> list[SensorFrame]:
        """Move and capture once for each custom trajectory pose."""

    @abstractmethod
    def destroy_sensor(self, sensor: Sensor) -> None:
        """Terminate all channels and destroy the sensor actor."""
