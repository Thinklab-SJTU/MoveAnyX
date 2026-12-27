"""Named scene instances and deterministic simulation lifecycle."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from ._cleanup import cleanup_all
from moveanyx.capture.recording import _ArrayRecorder, _SensorComparisonRecorder, _VideoRecorder, _to_bgr as _to_bgr
from .humanoid import AnimationRequest, Humanoid, HumanoidConfig
from .sensor import Sensor, SensorConfig, SensorMount, SensorPose, SensorType


_TERMINAL_ANIMATION_STATES = {"Completed", "Failed", "Stopped"}
_TERMINAL_NAVIGATION_STATES = {"Reached", "Succeeded", "Failed", "Cancelled"}


@dataclass(frozen=True)
class _HumanoidDefinition:
    config: HumanoidConfig
    location: Mapping[str, float] | None
    ground_location: Mapping[str, float] | None
    rotation: Mapping[str, float] | None


@dataclass(frozen=True)
class _SensorDefinition:
    config: SensorConfig
    mount: SensorMount | None


@dataclass(frozen=True)
class _ActorDefinition:
    class_path: str
    location: Mapping[str, float] | None
    rotation: Mapping[str, float] | None


@dataclass(frozen=True)
class _BoxDefinition:
    size_cm: tuple[float, float, float]
    location: Mapping[str, float] | None
    rotation: Mapping[str, float] | None
    collision: bool


@dataclass(frozen=True)
class _ResourceDefinition:
    resource: Any
    location: Mapping[str, float] | None
    rotation: Mapping[str, float] | None


@dataclass(frozen=True)
class _ExistingActorDefinition:
    existing_name: str


class SceneInstance:
    """One named actor-pool entry, defined before it is spawned."""

    def __init__(self, world: World, name: str):
        self.world = world
        self.name = name
        self._generation = getattr(world.backend, "world_generation", 0)
        self._owned = True
        self.embodiment = None
        self._value: Any | None = None

    @property
    def ref(self):
        from .tasks import EntityRef
        return EntityRef(self.world.identity, self._generation, self.name)

    @property
    def owned(self) -> bool:
        return self._owned

    @property
    def resource(self):
        definition = self.world.actors._definitions[self.name]
        if isinstance(definition, _ResourceDefinition):return definition.resource
        if isinstance(definition, _HumanoidDefinition):return definition.config
        if isinstance(definition, _SensorDefinition):return definition.config
        from .entities import ActorResource
        if isinstance(definition, _BoxDefinition):
            return ActorResource("box", size_cm=definition.size_cm, collision=definition.collision)
        if isinstance(definition, _ActorDefinition):return ActorResource("class", definition.class_path)
        return None

    @property
    def pose(self):
        return self.world.representations.pose(self)

    def set_pose(self, pose):
        if any((kind, self.name) in self.world.tasks._claims for kind in ("actor", "object")):
            raise RuntimeError("Entity pose is controlled by an active task")
        pose.validate()
        self.world.representations.release(self)
        self.world._call(lambda: self.world.backend.set_entity_pose(self.value, pose))

    @property
    def state(self):
        return self.world.representations.state(self)

    def set_state(self, *, visible=None, collision=None):
        if any((kind, self.name) in self.world.tasks._claims for kind in ("actor", "object")):
            raise RuntimeError("Entity state is controlled by an active task")
        self.world.representations.release(self)
        self.world._call(lambda: self.world.backend.set_entity_state(self.value,
            visible=visible, collision=collision))

    @property
    def spawned(self) -> bool:
        # Pool lifecycle is local; UnrealObject.is_valid would issue an RPC
        # outside a backend frame. Native liveness belongs to backend state queries.
        return self._value is not None

    @property
    def value(self) -> Any:
        if self.world._closed or self._generation!=getattr(self.world.backend,'world_generation',0):
            raise RuntimeError('Scene entity belongs to a closed or unloaded world')
        if not self.spawned:
            raise RuntimeError(f"Scene instance {self.name!r} has not been spawned")
        return self._value


class HumanoidInstance(SceneInstance):
    def _native_control(self):
        if ('actor',self.name) in self.world.tasks._claims:
            raise RuntimeError('Entity is controlled by an active task; use its handle to cancel')
        self.world.representations.release(self)

    def schedule(self, actions: Iterable[AnimationRequest]):
        self._native_control()
        return self.world._call(lambda: self.value.schedule_animations(tuple(actions)))

    def animation_status(self):
        return self.world._call(self.value.animation_status)

    def stop_animation(self):
        self._native_control()
        return self.world._call(self.value.stop_animation)

    def navigate_to(self, destination: Mapping[str, float], *, speed: float = 200.0,
                    acceptance_radius: float = 15.0):
        self._native_control()
        return self.world._call(lambda: self.value.navigate_to(
            dict(destination), speed=speed, acceptance_radius=acceptance_radius))

    def navigation_status(self):
        return self.world._call(self.value.navigation_status)

    def interact(self, interaction, target):
        if isinstance(target,ActorInstance) and ('object',target.name) in self.world.tasks._claims:
            raise RuntimeError('Target is controlled by an active task')
        self._native_control()
        if isinstance(target, ActorInstance):
            self.world.representations.release(target)
            target = target.as_interaction_target()
        return self.world._call(lambda: self.value.interact(interaction, target))

    def interaction_status(self):
        return self.world._call(self.value.interaction_status)

    def stop_interaction(self):
        self._native_control()
        return self.world._call(self.value.stop_interaction)

    def cancel_navigation(self):
        self._native_control()
        return self.world._call(self.value.cancel_navigation)

    def enable_automatic_locomotion(self, *, speed: float = 55.0,
                                    draw_debug: bool = False):
        self._native_control()
        return self.world._call(lambda: self.value.enable_automatic_locomotion(
            speed=speed, draw_debug=draw_debug))

    def disable_automatic_locomotion(self):
        self._native_control()
        return self.world._call(self.value.disable_automatic_locomotion)


class ActorInstance(SceneInstance):
    """Named generic Unreal Actor available as a mount or task target."""

    def __init__(
        self, world: World, name: str, *,
        local_bounds_size_cm: tuple[float, float, float] | None = None,
    ):
        super().__init__(world, name)
        self._interaction_target = None
        self._local_bounds_size_cm = local_bounds_size_cm

    def as_interaction_target(self):
        """Return this spawned actor as a stable interaction target."""
        # ``UnrealObject.is_valid`` is an RPC and may only be queried inside a
        # SPEAR frame. ActorPool owns this local handle, so its presence is the
        # correct lifecycle check at this API boundary.
        if self._value is None:
            raise RuntimeError(f"Scene actor {self.name!r} has not been spawned")
        if self._interaction_target is None or not self._interaction_target.is_valid:
            self._interaction_target = self.world.backend._create_interaction_target(
                self._value, self.name,
                local_bounds_size_cm=self._local_bounds_size_cm,
            )
        return self._interaction_target

    def destroy(self) -> None:
        if not self.spawned:
            return
        actor = self.value
        if any((kind, self.name) in self.world.tasks._claims for kind in ("actor", "object")):
            raise RuntimeError("Entity is controlled by an active task")
        self.world.representations.release(self)
        if self._owned:
            self.world._call(lambda: self.world.backend.destroy_actor(actor))
        if self._interaction_target is not None:
            self._interaction_target._invalidate_from_backend(self.world.backend)
        self._value = None
        self._interaction_target = None


class SensorInstance(SceneInstance):
    def __init__(self, world: World, name: str):
        super().__init__(world, name)
        self._recorder: _VideoRecorder | _ArrayRecorder | None = None
        self._capture_stride = 1
        self._capture_step = 0

    @property
    def capturing(self) -> bool:
        return self._recorder is not None

    def start_capture(self, path: str | Path, *, channel: str = "rgb",
                      fps: float = 30.0, every_n_frames: int = 1) -> Path:
        if self.capturing:
            raise RuntimeError(f"Sensor {self.name!r} is already capturing")
        if channel not in self.value.config.channel_names():
            raise ValueError(f"Sensor {self.name!r} does not provide channel {channel!r}")
        if every_n_frames < 1:
            raise ValueError("sensor capture stride must be at least one frame")
        self._recorder = _VideoRecorder(path, self.value.config, channel=channel, fps=fps)
        self._capture_stride = int(every_n_frames)
        self._capture_step = 0
        return self._recorder.path

    def start_data_capture(self, directory: str | Path, *, every_n_frames: int = 1) -> Path:
        """Record all numeric sensor arrays and metadata during each sampled world step."""
        if self.capturing:
            raise RuntimeError(f"Sensor {self.name!r} is already capturing")
        if not self.spawned:
            raise RuntimeError("Spawn the sensor before starting data capture")
        if not isinstance(every_n_frames, int) or every_n_frames < 1:
            raise ValueError("sensor capture stride must be a positive integer")
        self._recorder = _ArrayRecorder(directory)
        self._capture_stride = every_n_frames
        self._capture_step = 0
        return self._recorder.path

    def stop_capture(self) -> Path | None:
        if self._recorder is None:
            return None
        path = self._recorder.path
        try:
            self._recorder.close()
        finally:
            self._recorder = None
            self._capture_stride = 1
            self._capture_step = 0
        return path

    def set_pose(self, pose: SensorPose, *, relative: bool = False) -> None:
        self.world._call(lambda: self.value.set_pose(pose, relative=relative))

    def attach(self, mount):
        """Install a logical mount before spawn, or rebind a native sensor."""
        from dataclasses import replace
        mount.validate()
        if self.spawned:
            target=self.world.tasks.entity(mount.target)
            binding=self.world.representations.get(target)
            if binding is not None:
                raise NotImplementedError('Change an active replay mount through its next task preparation')
            self.world._call(lambda:self.value.attach(self.world.actors._resolve_mount(mount)))
        self.world.actors._definitions[self.name]=replace(
            self.world.actors._definitions[self.name],mount=mount)

    def capture(self):
        return self.world._call(self.value.capture)


class ActorPool:
    """Definitions and spawned values indexed by stable user-provided names."""

    def __init__(self, world: World):
        self.world = world
        self._definitions: dict[
            str, _ActorDefinition | _BoxDefinition | _HumanoidDefinition | _SensorDefinition
        ] = {}
        self._instances: dict[str, SceneInstance] = {}

    def _reserve(self, name: str, instance: SceneInstance, definition: Any) -> SceneInstance:
        if not name or not name.strip():
            raise ValueError("scene instance name cannot be empty")
        if name in self._definitions:
            raise ValueError(f"duplicate scene instance name {name!r}")
        self._definitions[name] = definition
        self._instances[name] = instance
        return instance

    def humanoid(self, name: str, config: HumanoidConfig, *,
                 location: Mapping[str, float] | None = None,
                 ground_location: Mapping[str, float] | None = None,
                 rotation: Mapping[str, float] | None = None,
                 embodiment: str | None = None) -> HumanoidInstance:
        config.validate()
        if location is not None and ground_location is not None:
            raise ValueError("location and ground_location are mutually exclusive")
        instance = HumanoidInstance(self.world, name)
        instance.embodiment = embodiment
        return self._reserve(name, instance, _HumanoidDefinition(
            config, location, ground_location, rotation))  # type: ignore[return-value]

    def actor(self, name: str, class_path: str, *,
              location: Mapping[str, float] | None = None,
              rotation: Mapping[str, float] | None = None) -> ActorInstance:
        if not class_path or not class_path.strip():
            raise ValueError("actor class_path cannot be empty")
        instance = ActorInstance(self.world, name)
        return self._reserve(name, instance, _ActorDefinition(
            class_path.strip(), location, rotation))  # type: ignore[return-value]

    def resource(self, name, resource, *, location=None, rotation=None):
        resource.validate()
        instance = ActorInstance(self.world, name,
            local_bounds_size_cm=resource.size_cm if resource.kind=="box" else None)
        return self._reserve(name, instance, _ResourceDefinition(resource, location, rotation))

    def bind_actor(self, name, existing_name):
        instance = ActorInstance(self.world, name)
        instance._owned = False
        return self._reserve(name, instance, _ExistingActorDefinition(existing_name))

    def hinged_door(self, name: str, *,
                    location: Mapping[str, float] | None = None,
                    rotation: Mapping[str, float] | None = None) -> ActorInstance:
        """Declare a procedural, collision-enabled MoveAnyX hinged door."""
        return self.actor(
            name, "/Script/SimCapture.WalkAnywhereHingedDoor",
            location=location, rotation=rotation,
        )

    def sofa(self, name: str, *,
             location: Mapping[str, float] | None = None,
             rotation: Mapping[str, float] | None = None) -> ActorInstance:
        """Declare a procedural loveseat with a 54 cm seat surface."""
        return self.actor(
            name, "/Script/SimCapture.WalkAnywhereSofa",
            location=location, rotation=rotation,
        )

    def button(self, name: str, *,
               location: Mapping[str, float] | None = None,
               rotation: Mapping[str, float] | None = None) -> ActorInstance:
        """Declare a visible stateful button for ``PressButtonInteraction``."""
        return self.actor(
            name, "/Script/SimCapture.WalkAnywhereButton",
            location=location, rotation=rotation,
        )

    def box(self, name: str, size_cm: Iterable[float], *,
            location: Mapping[str, float] | None = None,
            rotation: Mapping[str, float] | None = None,
            collision: bool = True) -> ActorInstance:
        """Declare a visible cube prop sized in centimetres."""
        size = tuple(float(value) for value in size_cm)
        if len(size) != 3 or any(value <= 0.0 for value in size):
            raise ValueError("box size_cm must contain three positive values")
        instance = ActorInstance(
            self.world, name, local_bounds_size_cm=size,
        )
        return self._reserve(name, instance, _BoxDefinition(
            size, location, rotation, bool(collision)))  # type: ignore[return-value]

    def sensor(self, name: str, config: SensorConfig, *,
               mount: SensorMount | None = None) -> SensorInstance:
        config.validate()
        instance = SensorInstance(self.world, name)
        return self._reserve(name, instance, _SensorDefinition(
            config, mount))  # type: ignore[return-value]

    def __getitem__(self, name: str) -> SceneInstance:
        return self._instances[name]

    def __iter__(self):
        return iter(self._instances.values())

    def mounted_sensors(self, entity):
        """Return declared sensors whose logical attachment target is this entity."""
        from .tasks import EntityRef

        for name, definition in self._definitions.items():
            if not isinstance(definition, _SensorDefinition) or definition.mount is None:
                continue
            target = definition.mount.target
            if isinstance(target, SceneInstance):
                target = target.ref
            if isinstance(target, EntityRef):
                attached = target == entity.ref
            elif isinstance(target, str):
                attached = target == entity.name
            else:
                attached = entity.spawned and target is entity.value
            if attached:
                yield self._instances[name], definition.mount

    def _resolve_mount(self, mount: SensorMount | None) -> SensorMount | None:
        if mount is None:return None
        from .tasks import EntityRef
        if isinstance(mount.target, (EntityRef, SceneInstance)):
            target=self.world.tasks.entity(mount.target)
            return replace(mount,target=target.value)
        if not isinstance(mount.target,str):return mount
        if mount.target not in self._instances:
            raise KeyError(f"sensor mount target {mount.target!r} is not defined")
        target = self._instances[mount.target]
        if not target.spawned:
            raise RuntimeError(f"sensor mount target {mount.target!r} is not spawned")
        return replace(mount, target=target.value)

    def spawn_all(self) -> None:
        if any(instance.spawned for instance in self):
            raise RuntimeError("actor pool has already been spawned")

        def spawn() -> None:
            for name, definition in self._definitions.items():
                if isinstance(definition, _ResourceDefinition):
                    self._instances[name]._value = self.world.backend.spawn_actor(definition.resource,
                        location=dict(definition.location) if definition.location else None,
                        rotation=dict(definition.rotation) if definition.rotation else None)
                elif isinstance(definition, (_ActorDefinition, _BoxDefinition)):
                    from .entities import ActorResource
                    resource = (ActorResource("class", definition.class_path)
                        if isinstance(definition, _ActorDefinition) else
                        ActorResource("box", size_cm=definition.size_cm, collision=definition.collision))
                    actor = self.world.backend.spawn_actor(resource,
                        location=dict(definition.location) if definition.location else None,
                        rotation=dict(definition.rotation) if definition.rotation else None)
                    self._instances[name]._value = actor
                elif isinstance(definition, _HumanoidDefinition):
                    instance = self._instances[name]
                    instance._value = Humanoid.spawn(
                        self.world.backend, definition.config,
                        location=dict(definition.location) if definition.location else None,
                        ground_location=(dict(definition.ground_location)
                                         if definition.ground_location else None),
                        rotation=dict(definition.rotation) if definition.rotation else None,
                    )
            identity = getattr(self.world.backend, 'entity_identity', id)
            registered = {identity(item._value): item.name for item in self if item.spawned}
            for name, definition in self._definitions.items():
                if not isinstance(definition, _ExistingActorDefinition):
                    continue
                actor = self.world.backend.find_actor(definition.existing_name)
                if actor is None:
                    raise ValueError(f"Existing actor not found: {definition.existing_name}")
                key = identity(actor)
                if key in registered:
                    raise ValueError(
                        f"Actor {name!r} already registered as {registered[key]!r}; use that entity")
                registered[key] = name
                self._instances[name]._value = actor

            for name, definition in self._definitions.items():
                if isinstance(definition, _SensorDefinition):
                    instance = self._instances[name]
                    instance._value = Sensor.spawn(
                        self.world.backend, definition.config,
                        mount=self._resolve_mount(definition.mount),
                    )
                    instance.value._world = self.world

        try:
            self.world._call(spawn)
        except BaseException as error:
            cleanup_all(self._destroy_all, primary=error)
            raise

    def destroy_all(self) -> None:
        self.world.destroy_all()

    def _destroy_all(self) -> None:
        sensors = [item for item in self if isinstance(item, SensorInstance)]
        ordered = sensors + [item for item in self if isinstance(item, HumanoidInstance)]
        ordered += [item for item in self if isinstance(item, ActorInstance)]

        def destroy(instance):
            if isinstance(instance, ActorInstance):
                if instance._owned:
                    self.world.backend.destroy_actor(instance.value)
                if instance._interaction_target is not None:
                    instance._interaction_target._invalidate_from_backend(self.world.backend)
                    instance._interaction_target = None
            else:
                instance.value.destroy()
                if isinstance(instance, SensorInstance):
                    instance.value._world = None
            instance._value = None

        def destroy_spawned():
            spawned = [instance for instance in ordered if instance.spawned]
            if spawned:
                self.world._call(lambda: cleanup_all(
                    *(lambda instance=instance: destroy(instance) for instance in spawned)))

        cleanup_all(*(sensor.stop_capture for sensor in sensors), destroy_spawned)


class World:
    """One loaded world with named instances and deterministic stepping."""

    def __init__(self, simulator: Any, level_name: str, backend: Any):
        self.simulator = simulator
        self.level_name = level_name
        self.backend = backend
        import uuid
        from .tasks import Resources, TaskScheduler
        self.identity = uuid.uuid4().hex
        self.resources = Resources()
        self.frame_index = 0
        self._stepping = False
        self.tasks = TaskScheduler(self)
        from .representations import Representations
        self.representations = Representations(self)
        self.actors = ActorPool(self)
        self.running = False
        self._closed = False
        self._gameplay = None
        self._comparison_recorder: _SensorComparisonRecorder | None = None

    def start_sensor_comparison(self, path: str | Path, *, rgb: SensorInstance,
                                lidar: SensorInstance, radar: SensorInstance,
                                fps: float = 30.0, every_n_frames: int = 1) -> Path:
        if self._comparison_recorder is not None:
            raise RuntimeError("sensor comparison capture is already active")
        selected = (rgb, lidar, radar)
        if not all(isinstance(sensor, SensorInstance) and sensor.world is self and sensor.spawned
                   for sensor in selected):
            raise ValueError("Comparison requires three sensors spawned in this world")
        self._comparison_recorder = _SensorComparisonRecorder(
            path, rgb, lidar, radar, fps=fps, every_n_frames=every_n_frames,
        )
        return self._comparison_recorder.path

    def _call(self, function):
        return self.backend.call(function)

    def spawn_all(self) -> None:
        if self._closed:raise RuntimeError('World is closed; load a new world')
        self.actors.spawn_all()

    def start(self) -> None:
        if self._closed:raise RuntimeError('World is closed; load a new world')
        if self.running:
            return
        self.backend.start_world()
        self.running = True

    def capture(self, config):
        from moveanyx.capture.session import CaptureSession
        return CaptureSession(self, config)

    def prepare(self, task, **options):
        return self.tasks.prepare(task, **options)

    def submit(self, task, **options):
        return self.tasks.submit(task, **options)

    def run(self, task, **options):
        return self.tasks.run(task, **options)

    def validate_step_options(self, *, render: bool) -> None:
        if not render:
            validate = getattr(self.backend, 'validate_step_options', None)
            if validate is not None:
                validate(render=render)

    def step(self, frames: int = 1, *, render: bool = True) -> None:
        self._advance(frames, render=render)

    def _capture_sensor_step(self, sensor, pose, *, relative, copy):
        return self._advance(1, render=True, sample=(sensor, pose, relative, copy))

    def _advance(self, frames: int, *, render: bool, sample=None):
        if not self.running:
            raise RuntimeError("world must be started before stepping")
        if frames < 1:
            raise ValueError("frames must be positive")
        if self._stepping:
            raise RuntimeError("Recursive simulation stepping is forbidden")
        self.validate_step_options(render=render)
        self._stepping = True
        try:
            for _ in range(frames):
                # Native flow relates consecutive render frames. A standalone
                # SPEAR task-status RPC would render an extra paused frame.
                atomic = getattr(self.backend, "task_callbacks_in_frame", False) and any(
                    isinstance(item, SensorInstance) and item.spawned
                    and SensorType.OPTICAL_FLOW.value in item.value.config.channel_names()
                    for item in self.actors
                )
                if not atomic:
                    self.tasks.before_step()
                captured = self._advance_frame(render=render, sample=sample, atomic_tasks=atomic)
            return captured
        finally:
            self._stepping = False

    def _advance_frame(self, *, render, sample, atomic_tasks=False):
        recording = [item for item in self.actors
                     if isinstance(item, SensorInstance) and item.capturing]
        active = [item for item in recording if item._capture_step % item._capture_stride == 0]
        comparison = self._comparison_recorder
        if comparison is not None and not comparison.samples_frame(self.frame_index):
            comparison = None
        requested = dict.fromkeys(active)
        if comparison is not None:
            requested.update(dict.fromkeys(comparison.sensors))
        futures = {}
        comparison_poses = None
        captured = {}
        capture_error = None
        trajectory_frame = None
        committed = False

        def before_step():
            nonlocal comparison_poses
            if atomic_tasks:
                self.tasks.before_step()
            if sample is not None:
                sensor, pose, relative, copy = sample
                sensor.set_pose(pose, relative=relative)
                futures[None] = sensor.capture_async(copy=copy)
            for item in requested:
                if sample is not None and item.value is sample[0] and sample[3]:
                    futures[item.name] = futures[None]
                else:
                    futures[item.name] = item.value.capture_async()
            if comparison is not None:
                comparison_poses = comparison.capture_world_poses()

        def after_step():
            nonlocal committed, capture_error, trajectory_frame
            committed = True
            try:
                resolved = {}
                for name, future in futures.items():
                    key = id(future)
                    if key not in resolved:
                        resolved[key] = future.get()
                    captured[name] = resolved[key]
                trajectory_frame = captured.pop(None, None)
            except BaseException as error:
                # Finish the native frame scope before surfacing a failed read.
                capture_error = error
            if atomic_tasks:
                try:
                    if capture_error is None:
                        write_frame()
                except BaseException as error:
                    capture_error = error
                finally:
                    try:
                        finish_frame()
                    except BaseException as error:
                        if capture_error is None:
                            capture_error = error

        def write_frame():
            for item in active:
                item._recorder.write(captured[item.name])
            if comparison is not None:
                comparison.write(captured, comparison_poses)

        def finish_frame():
            self.frame_index += 1
            for item in recording:
                item._capture_step += 1
            self.tasks.after_step()

        options = {} if render else {"render": False}
        try:
            self.backend.step_world(
                1, before_step=before_step, after_step=after_step, **options,
            )
            if not committed:
                raise RuntimeError("Backend advanced without acknowledging the frame")
            if capture_error is not None:
                raise capture_error
            if not atomic_tasks:
                write_frame()
        except BaseException as error:
            if not committed:
                cleanup_all(lambda error=error: self.tasks.fail_uncommitted_step(error), primary=error)
            raise
        finally:
            if committed and not atomic_tasks:
                finish_frame()
        return trajectory_frame

    def run_until_animation_complete(self, humanoid: HumanoidInstance,
                                     *, max_frames: int = 10000):
        return self.tasks.wait_existing(humanoid, "animation", max_frames=max_frames)

    def run_until_navigation_complete(self, humanoid: HumanoidInstance,
                                      *, max_frames: int = 10000):
        return self.tasks.wait_existing(humanoid, "navigation", max_frames=max_frames)

    def run_until_interaction_complete(self, humanoid: HumanoidInstance,
                                       *, max_frames: int = 10000):
        return self.tasks.wait_existing(humanoid, "interaction", max_frames=max_frames)

    def run_hiphi_hoi_nav(self, request, *, frame_observer=None, render_step=True):
        """Run HoiNav, optionally observing each applied pose before capture."""
        from moveanyx.hoi.pipeline import run_hiphi_hoi_nav
        return run_hiphi_hoi_nav(self, request, frame_observer=frame_observer,
                                  render_step=render_step)

    def run_searched_hiphi_hoi_nav(self, request, *, render_step=True):
        """Search HiPHI and run the selected SMPL-X/G1 HoiNav replay."""
        from moveanyx.hoi.search import run_searched_hiphi_hoi_nav
        return run_searched_hiphi_hoi_nav(self, request, render_step=render_step)

    def stop(self) -> None:
        def stop_backend():
            if self.running:
                self.backend.stop_world()
                self.running = False

        recorder, self._comparison_recorder = self._comparison_recorder, None
        stop_recorders = [item.stop_capture for item in self.actors if isinstance(item, SensorInstance)]
        if recorder is not None:
            stop_recorders.append(recorder.close)
        cleanup_all(*stop_recorders, stop_backend)

    def destroy_all(self) -> None:
        if self._stepping or self.tasks.has_claims:
            raise RuntimeError("Cannot destroy entities while a task owns control or a frame is in progress")
        self.tasks.close()
        self._destroy_all()

    def _destroy_all(self) -> None:
        cleanup_all(self.representations.handback_external,
                    self.actors._destroy_all, self.representations.close)

    def close(self) -> None:
        if self._closed:return
        if self._stepping:
            raise RuntimeError("Cannot close the world during a frame")
        cleanup_all(self.tasks.close, self.stop, self._destroy_all)
        self._closed = True
