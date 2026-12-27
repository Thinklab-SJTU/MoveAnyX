"""MoveAnyX Backend implementation backed by an Isaac worker."""

from __future__ import annotations

from dataclasses import asdict, fields
import base64
from typing import Any, Callable, Iterable, Mapping

from ..base import Backend
from ...humanoid import (
    AnimationRequest, AnimationStatus, AnimationStatusFuture, Humanoid, HumanoidConfig,
)
from moveanyx.interactions.model import Interaction, InteractionStatus, InteractionTarget
from ...locomotion import LocomotionStatus
from ...navigation import NavigationStatus
from ...sensor import Sensor, SensorCaptureFuture, SensorConfig, SensorFrame, SensorMount, SensorPose
from .client import IsaacProcessClient
from .config import IsaacBackendConfig, IsaacHumanoidConfig
from .conversion import unreal_rotator_to_wxyz, vector_cm_to_m
from moveanyx.backend.isaac.replay.hoi_nav_replay import IsaacHoiNavReplayMixin
from .handles import (
    ImmediateResult, IsaacHoiNavReplayHandle, IsaacHumanoidHandle, IsaacSensorHandle,
)


def _dataclass_from_payload(cls, value: Mapping[str, Any]):
    names = {field.name for field in fields(cls)}
    return cls(**{key: item for key, item in value.items() if key in names})


def _animation_status(value: Mapping[str, Any]) -> AnimationStatus:
    defaults = {
        "state": "Idle", "action": "", "error": "", "queue_index": -1,
        "queue_length": 0, "repeats_remaining": 0,
        "playback_position_seconds": 0.0,
    }
    defaults.update(value)
    return _dataclass_from_payload(AnimationStatus, defaults)


def _navigation_status(value: Mapping[str, Any]) -> NavigationStatus:
    defaults = {
        "state": "Idle", "error": "",
        "destination": {axis: 0.0 for axis in "XYZ"},
        "current_location": {axis: 0.0 for axis in "XYZ"},
        "remaining_distance": 0.0, "speed": 0.0,
    }
    defaults.update(value)
    if defaults["state"] == "Succeeded":
        defaults["state"] = "Reached"
    defaults["route_points"] = tuple(defaults.get("route_points", ()))
    defaults["navmesh_samples"] = tuple(defaults.get("navmesh_samples", ()))
    return _dataclass_from_payload(NavigationStatus, defaults)


def _locomotion_status(value: Mapping[str, Any]) -> LocomotionStatus:
    return _dataclass_from_payload(LocomotionStatus, value)


class IsaacBackend(IsaacHoiNavReplayMixin, Backend):
    """Isaac Sim provider with no Kit types in the public API."""

    def __init__(
        self, client: IsaacProcessClient | None = None,
        config: IsaacBackendConfig | None = None,
    ):
        super().__init__()
        self.config = config or IsaacBackendConfig()
        self.client = client or IsaacProcessClient(self.config)
        self._owns_client = client is None
        if self._owns_client:
            self.client.start()

    def close(self) -> None:
        self._invalidate_all_sensors()
        self._invalidate_all_interaction_targets()
        self._invalidate_all_humanoids()
        if self._owns_client:
            self.client.close()

    def load_world(self, level_name: str, **kwargs: Any) -> dict[str, Any]:
        if not str(level_name).strip():
            raise ValueError("Isaac world name/path cannot be empty")
        self._invalidate_all_sensors()
        self._invalidate_all_interaction_targets()
        self._invalidate_all_humanoids()
        result = self.client.request("load_world", {
            "world": str(level_name), "fix_map": bool(kwargs.get("fix_map", False)),
        })
        self._world_generation += 1
        return result

    def call(self, function: Callable[[], Any]) -> Any:
        return function()

    def start_world(self) -> dict[str, Any]:
        return self.client.request("start_world", {})

    def validate_step_options(self, *, render: bool = True) -> None:
        """Isaac supports both rendered and render-free physics steps."""

    def step_world(
        self,
        frames: int = 1,
        *,
        render: bool = True,
        before_step: Callable[[], Any] | None = None,
        after_step: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        if frames < 1:
            raise ValueError("frames must be positive")
        result: dict[str, Any] = {}
        for _ in range(frames):
            if before_step is not None:
                before_step()
            result = self.client.request(
                "step_world", {"frames": 1, "render": bool(render)},
            )
            if after_step is not None:
                after_step()
        return result

    def stop_world(self) -> dict[str, Any]:
        return self.client.request("stop_world", {})

    def enable_automatic_locomotion(
        self, humanoid: Humanoid, *, speed: float = 55.0,
        draw_debug: bool = False,
    ) -> LocomotionStatus:
        handle = self._get_humanoid_handle(humanoid)
        value = self.client.request("enable_automatic_locomotion", {
            "identifier": handle.identifier,
            "speed_cm_s": float(speed),
            "draw_debug": bool(draw_debug),
        })
        return _locomotion_status(value)

    def disable_automatic_locomotion(self, humanoid: Humanoid) -> LocomotionStatus:
        handle = self._get_humanoid_handle(humanoid)
        return _locomotion_status(self.client.request(
            "disable_automatic_locomotion", {"identifier": handle.identifier},
        ))

    def locomotion_status(self, humanoid: Humanoid) -> LocomotionStatus:
        handle = self._get_humanoid_handle(humanoid)
        return _locomotion_status(self.client.request(
            "locomotion_status", {"identifier": handle.identifier},
        ))

    def spawn_humanoid(
        self, config: HumanoidConfig, *, location: dict[str, float] | None = None,
        ground_location: dict[str, float] | None = None,
        rotation: dict[str, float] | None = None,
    ) -> Humanoid:
        if location is not None and ground_location is not None:
            raise ValueError("provide location or ground_location, not both")
        provider = IsaacHumanoidConfig.from_humanoid_config(config)
        provider.validate()
        result = self.client.request("spawn_humanoid", {
            "config": provider.to_worker_payload(),
            "location_m": vector_cm_to_m(location) if location is not None else None,
            "ground_location_m": (
                vector_cm_to_m(ground_location) if ground_location is not None else None
            ),
            "orientation_wxyz": unreal_rotator_to_wxyz(rotation or {}),
        })
        handle = IsaacHumanoidHandle(str(result["identifier"]), str(result["prim_path"]))
        return self._create_humanoid(handle, provider)

    def find_humanoid(self, name: str) -> Humanoid | None:
        result = self.client.request("find_humanoid", {"name": str(name)})
        if not result.get("found", False):
            return None
        config = IsaacHumanoidConfig(name=str(name))
        return self._create_humanoid(
            IsaacHumanoidHandle(str(result["identifier"]), str(result["prim_path"])), config
        )

    def destroy_humanoid(self, humanoid: Humanoid) -> None:
        handle = self._get_humanoid_handle(humanoid)
        self.client.request("destroy_humanoid", {"identifier": handle.identifier})
        self.invalidate_humanoid(humanoid)

    def navigate_to(
        self, humanoid: Humanoid, destination: Mapping[str, float], *,
        speed: float = 200.0, acceptance_radius: float = 15.0,
    ) -> NavigationStatus:
        handle = self._get_humanoid_handle(humanoid)
        return _navigation_status(self.client.request("navigate_to", {
            "identifier": handle.identifier,
            "destination_m": vector_cm_to_m(destination),
            "speed_m_s": float(speed) / 100.0,
            "acceptance_radius_m": float(acceptance_radius) / 100.0,
        }))

    def navigation_status(self, humanoid: Humanoid) -> NavigationStatus:
        handle = self._get_humanoid_handle(humanoid)
        return _navigation_status(self.client.request(
            "navigation_status", {"identifier": handle.identifier}
        ))

    def cancel_navigation(self, humanoid: Humanoid) -> NavigationStatus:
        handle = self._get_humanoid_handle(humanoid)
        return _navigation_status(self.client.request(
            "cancel_navigation", {"identifier": handle.identifier}
        ))

    def _animation_call(self, humanoid: Humanoid, command: str, payload: dict[str, Any]):
        handle = self._get_humanoid_handle(humanoid)
        return self.client.request(command, {"identifier": handle.identifier, **payload})

    def play_animation(self, humanoid: Humanoid, action: str, *, loop: bool = False) -> AnimationStatus:
        return _animation_status(self._animation_call(
            humanoid, "play_animation", {"action": str(action), "loop": bool(loop)}
        ))

    def play_animation_async(self, humanoid: Humanoid, action: str, *, loop: bool = False) -> AnimationStatusFuture:
        result = self._animation_call(
            humanoid, "play_animation", {"action": str(action), "loop": bool(loop)}
        )
        return AnimationStatusFuture(ImmediateResult(result), _animation_status)

    def send_animation(self, humanoid: Humanoid, action: str, *, loop: bool = False) -> None:
        self._animation_call(
            humanoid, "play_animation", {"action": str(action), "loop": bool(loop)}
        )

    def schedule_animations(self, humanoid: Humanoid, actions: Iterable[AnimationRequest]) -> AnimationStatus:
        values = list(actions)
        for value in values:
            value.validate()
        return _animation_status(self._animation_call(
            humanoid, "schedule_animations", {"actions": [asdict(item) for item in values]}
        ))

    def schedule_animations_async(self, humanoid: Humanoid, actions: Iterable[AnimationRequest]) -> AnimationStatusFuture:
        values = list(actions)
        for value in values:
            value.validate()
        result = self._animation_call(
            humanoid, "schedule_animations", {"actions": [asdict(item) for item in values]}
        )
        return AnimationStatusFuture(ImmediateResult(result), _animation_status)

    def send_schedule(self, humanoid: Humanoid, actions: Iterable[AnimationRequest]) -> None:
        self.schedule_animations(humanoid, actions)

    def animation_status(self, humanoid: Humanoid) -> AnimationStatus:
        return _animation_status(self._animation_call(humanoid, "animation_status", {}))

    def animation_status_async(self, humanoid: Humanoid) -> AnimationStatusFuture:
        result = self._animation_call(humanoid, "animation_status", {})
        return AnimationStatusFuture(ImmediateResult(result), _animation_status)

    def stop_animation(self, humanoid: Humanoid) -> AnimationStatus:
        return _animation_status(self._animation_call(humanoid, "stop_animation", {}))

    def stop_animation_async(self, humanoid: Humanoid) -> AnimationStatusFuture:
        result = self._animation_call(humanoid, "stop_animation", {})
        return AnimationStatusFuture(ImmediateResult(result), _animation_status)

    def send_stop_animation(self, humanoid: Humanoid) -> None:
        self._animation_call(humanoid, "stop_animation", {})

    def find_interaction_target(self, name: str) -> InteractionTarget | None:
        return None

    def start_interaction(self, humanoid: Humanoid, interaction: Interaction, target: InteractionTarget) -> InteractionStatus:
        raise NotImplementedError("IsaacBackend interaction API is outside the current G1 milestone")

    def interaction_status(self, humanoid: Humanoid) -> InteractionStatus:
        return InteractionStatus(state="Idle")

    def stop_interaction(self, humanoid: Humanoid) -> InteractionStatus:
        return InteractionStatus(state="Stopped")

    def list_sensor_types(self) -> Mapping[str, str]:
        from moveanyx.backend.isaac.capture.sensor_channels import SENSOR_CHANNELS
        return dict(SENSOR_CHANNELS)

    def spawn_sensor(self, config: SensorConfig, *, mount: SensorMount | None = None) -> Sensor:
        config.validate()
        channels = config.channel_names()
        unsupported = set(channels) - set(self.list_sensor_types())
        if unsupported:
            raise NotImplementedError(
                f"IsaacBackend does not support sensor channels {sorted(unsupported)}"
            )
        mount_payload = self._sensor_mount_payload(mount) if mount is not None else None
        result = self.client.request("spawn_sensor", {
            "config": {**asdict(config), "channels": list(channels)},
        })
        sensor = self._create_sensor(
            IsaacSensorHandle(str(result["identifier"]), str(result["prim_path"])),
            config,
        )
        if mount_payload is not None:
            try:
                self._attach_sensor(sensor, mount_payload)
            except BaseException as error:
                from ..._cleanup import cleanup_all
                cleanup_all(lambda: self.destroy_sensor(sensor), primary=error)
                raise
        return sensor

    def get_sensor_actor(self, sensor: Sensor) -> Any:
        return self._get_sensor_handle(sensor)

    def attach_sensor(self, sensor: Sensor, mount: SensorMount) -> None:
        self._attach_sensor(sensor, self._sensor_mount_payload(mount))

    def _sensor_mount_payload(self, mount: SensorMount) -> dict[str, Any]:
        mount.validate()
        if (mount.component_name or mount.socket_name or mount.view
                or mount.tracking != "socket" or mount.apply_smpl_axis_correction
                or mount.use_head_eye_midpoint):
            raise NotImplementedError("Isaac generic sensor mounts support only humanoid roots")
        target = mount.target
        if isinstance(target, Humanoid):
            target_handle = self._get_humanoid_handle(target)
            target_payload = {"kind": "humanoid", "identifier": target_handle.identifier}
        elif isinstance(target, IsaacHoiNavReplayHandle):
            target_payload = {"kind": "hoi_nav", "identifier": target.identifier}
        elif hasattr(target, "identifier"):
            target_payload = {"kind": "handle", "identifier": str(target.identifier)}
        else:
            raise TypeError("Isaac sensor mounts need a Humanoid or Isaac replay handle")
        return {
            "target": target_payload,
            "component_name": mount.component_name,
            "socket_name": mount.socket_name,
            "tracking": mount.tracking,
            "pose": asdict(mount.pose),
        }

    def _attach_sensor(self, sensor: Sensor, payload: dict[str, Any]) -> None:
        handle = self._get_sensor_handle(sensor)
        self.client.request("attach_sensor", {"identifier": handle.identifier, **payload})

    def set_sensor_pose(self, sensor: Sensor, pose: SensorPose, *, relative: bool = False) -> None:
        handle = self._get_sensor_handle(sensor)
        self.client.request("set_sensor_pose", {
            "identifier": handle.identifier, "pose": asdict(pose),
            "relative": bool(relative),
        })

    def capture_sensor(self, sensor: Sensor, *, copy: bool = True) -> SensorFrame:
        handle = self._get_sensor_handle(sensor)
        result = self.client.request("capture_sensor", {"identifier": handle.identifier})
        return self._decode_sensor_frame(result, copy=copy)

    def capture_sensor_async(self, sensor: Sensor, *, copy: bool = True) -> SensorCaptureFuture:
        # Worker commands are serialized; expose the domain future contract
        # after the RPC completes, as animation async methods do.
        handle = self._get_sensor_handle(sensor)
        result = self.client.request("capture_sensor", {"identifier": handle.identifier})
        return SensorCaptureFuture(
            {"frame": ImmediateResult(result)},
            lambda values: self._decode_sensor_frame(values["frame"], copy=copy),
        )

    def capture_sensor_trajectory(
        self, sensor: Sensor, poses: Iterable[SensorPose | Mapping[str, float] | Any], *,
        relative: bool = False, single_step: bool = True, copy: bool = True,
    ) -> list[SensorFrame]:
        frames = []
        for value in poses:
            self.set_sensor_pose(sensor, SensorPose.from_value(value), relative=relative)
            if single_step:
                self.step_world(1)
            frames.append(self.capture_sensor(sensor, copy=copy))
        return frames

    def destroy_sensor(self, sensor: Sensor) -> None:
        handle = self._get_sensor_handle(sensor)
        self.client.request("destroy_sensor", {"identifier": handle.identifier})
        self.invalidate_sensor(sensor)

    @staticmethod
    def _decode_sensor_frame(value: Mapping[str, Any], *, copy: bool) -> SensorFrame:
        import numpy as np

        arrays = {}
        spatial_metadata = value.get("spatial_sensors", {})
        for channel, encoded in value.get("arrays", {}).items():
            if 'data_bytes' in encoded:
                if 'data_base64' in encoded:
                    raise ValueError('Sensor array has conflicting transport encodings')
                buffer = encoded['data_bytes']
                if not isinstance(buffer, (bytes, bytearray, memoryview)):
                    raise ValueError('Binary sensor data must be a byte buffer')
            else:
                buffer = base64.b64decode(encoded['data_base64'])
            data = np.frombuffer(
                buffer, dtype=np.dtype(encoded["dtype"]),
            ).reshape(tuple(int(item) for item in encoded["shape"]))
            arrays[str(channel)] = {
                **spatial_metadata.get(channel, {}),
                "data": data.copy() if copy else data,
                "frame": int(value.get("frame", -1)),
                "timestamp": float(value.get("timestamp", 0.0)),
            }
        return SensorFrame(arrays=arrays, metadata={k:v for k,v in value.items() if k != "arrays"})
