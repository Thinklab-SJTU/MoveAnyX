"""Backend-independent render sensor API."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from .calibration import CameraLensConfig
from typing import Any, Callable, Iterable, Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from .backend import Backend


class SensorType(str, Enum):
    """Stable names for the most commonly used render channels."""

    RGB = "rgb"
    INSTANCE = "instance"
    SEG = "seg"
    DEPTH = "depth"
    NORMAL = "normal"
    LIDAR = "lidar"
    RADAR = "radar"
    GNSS = "gnss"
    IMU = "imu"
    VERTEX = "vertex"       
    OPTICAL_FLOW = "optical_flow"


@dataclass(frozen=True)
class SensorPose:
    """Unreal pose in centimeters and degrees."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0

    @property
    def location(self) -> dict[str, float]:
        return {"X": self.x, "Y": self.y, "Z": self.z}

    @property
    def rotation(self) -> dict[str, float]:
        return {"Pitch": self.pitch, "Yaw": self.yaw, "Roll": self.roll}

    @classmethod
    def from_value(cls, value: SensorPose | Mapping[str, float] | Any) -> SensorPose:
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            normalized = {str(key).lower(): item for key, item in value.items()}
            return cls(**{name: float(normalized.get(name, 0.0)) for name in cls.__dataclass_fields__})
        names = tuple(cls.__dataclass_fields__)
        if all(hasattr(value, name) for name in names):
            return cls(**{name: float(getattr(value, name)) for name in names})
        raise TypeError("pose must be a SensorPose, pose mapping, or CameraPose-like object")


@dataclass(frozen=True)
class SensorMount:
    """Attach a sensor to an actor, component, bone, or socket.

    In SPEAR, auto frames use anatomical axes for known body bones and palm
    axes for known hand bones. A semantic first-person view also selects an
    eye or optical origin when available. Offsets in calibrated frames are
    in centimetres. Unrecognized mounts and frame="native" use asset axes.
    """

    target: Any
    pose: SensorPose = field(default_factory=SensorPose)
    component_name: str | None = None
    socket_name: str | None = None
    tracking: str = "socket"
    apply_smpl_axis_correction: bool = False
    use_head_eye_midpoint: bool = False
    view: str | None = None
    frame: str = "auto"

    def validate(self) -> None:
        if self.view not in {None,"first_person","third_person"}:
            raise ValueError("Unknown semantic sensor mount view")
        if self.frame not in {"auto", "native"}:
            raise ValueError("Sensor mount frame must be 'auto' or 'native'")
        if self.frame == "native" and self.view is not None:
            raise ValueError("Select a bone or socket by name for a native frame")
        if self.tracking not in {"socket", "smpl"}:
            raise ValueError("sensor mount tracking must be 'socket' or 'smpl'")
        if self.tracking == "smpl" and not self.socket_name:
            raise ValueError("SMPL tracking requires a bone/socket name")


@dataclass(frozen=True)
class SensorConfig:
    """Backend-independent configuration for one logical render sensor."""

    name: str = "sensor"
    channels: tuple[SensorType | str, ...] = (SensorType.RGB,)
    width: int = 640
    height: int = 480
    fov: float = 90.0
    pose: SensorPose = field(default_factory=SensorPose)
    lens: CameraLensConfig | None = None

    def validate(self) -> None:
        if not self.name:
            raise ValueError("sensor name cannot be empty")
        if not self.channels:
            raise ValueError("a sensor needs at least one channel")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("sensor width and height must be positive")
        if not 0.0 < self.fov < 180.0:
            raise ValueError("sensor fov must be between 0 and 180 degrees")
        if self.lens is not None:
            self.lens.validate(self.width, self.height)

    def normalized_channels(self) -> tuple[str, ...]:
        self.validate()
        names = tuple(
            item.value if isinstance(item, SensorType) else str(item)
            for item in self.channels
        )
        if any(not name for name in names):
            raise ValueError("sensor channel names cannot be empty")
        if len(names) != len(set(names)):
            raise ValueError("sensor channel names must be unique")
        return names

    def channel_names(self) -> tuple[str, ...]:
        """Channels as public names, independent of provider descriptors."""
        return self.normalized_channels()


@dataclass(frozen=True)
class LidarSensorConfig(SensorConfig):
    """CARLA-style rotating ray-cast LiDAR configuration."""

    channels: tuple[SensorType | str, ...] = (SensorType.LIDAR,)
    width: int = 640
    height: int = 640
    range_m: float = 100.0
    laser_channels: int = 32
    points_per_second: int = 56000
    rotation_frequency_hz: float = 10.0
    upper_fov_deg: float = 10.0
    lower_fov_deg: float = -30.0
    horizontal_fov_deg: float = 360.0
    atmosphere_attenuation_rate: float = 0.004
    noise_stddev_m: float = 0.0
    dropoff_general_rate: float = 0.0
    random_seed: int = 0
    # Opt in for imported visual scenes with no query collision. Requires CPU LOD0 data.
    include_static_visual_triangles: bool = False

    def validate(self) -> None:
        super().validate()
        names = tuple(item.value if isinstance(item, SensorType) else str(item)
                      for item in self.channels)
        if names != (SensorType.LIDAR.value,):
            raise ValueError("LiDAR config must provide exactly the 'lidar' channel")
        if self.range_m <= 0.0 or self.laser_channels <= 0 or self.points_per_second <= 0:
            raise ValueError("LiDAR range, laser_channels, and points_per_second must be positive")
        if self.rotation_frequency_hz <= 0.0:
            raise ValueError("LiDAR rotation_frequency_hz must be positive")
        if not 0.0 < self.horizontal_fov_deg <= 360.0:
            raise ValueError("LiDAR horizontal_fov_deg must be in (0, 360]")
        if self.lower_fov_deg > self.upper_fov_deg:
            raise ValueError("LiDAR lower_fov_deg cannot exceed upper_fov_deg")
        if not 0.0 <= self.dropoff_general_rate <= 1.0:
            raise ValueError("LiDAR dropoff_general_rate must be in [0, 1]")

@dataclass(frozen=True)
class RadarSensorConfig(SensorConfig):
    """CARLA-style ray-cast radar configuration."""

    channels: tuple[SensorType | str, ...] = (SensorType.RADAR,)
    width: int = 640
    height: int = 360
    range_m: float = 100.0
    horizontal_fov_deg: float = 30.0
    vertical_fov_deg: float = 30.0
    points_per_second: int = 1500
    random_seed: int = 0
    include_static_visual_triangles: bool = False

    def validate(self) -> None:
        super().validate()
        names = tuple(item.value if isinstance(item, SensorType) else str(item)
                      for item in self.channels)
        if names != (SensorType.RADAR.value,):
            raise ValueError("Radar config must provide exactly the 'radar' channel")
        if self.range_m <= 0.0 or self.points_per_second <= 0:
            raise ValueError("Radar range and points_per_second must be positive")
        if not 0.0 < self.horizontal_fov_deg < 180.0:
            raise ValueError("Radar horizontal_fov_deg must be in (0, 180)")
        if not 0.0 < self.vertical_fov_deg < 180.0:
            raise ValueError("Radar vertical_fov_deg must be in (0, 180)")


@dataclass(frozen=True)
class GnssSensorConfig(SensorConfig):
    """GNSS sensor using a configurable WGS84 datum at the Unreal origin."""

    channels: tuple[SensorType | str, ...] = (SensorType.GNSS,)
    origin_latitude_deg: float = 0.0
    origin_longitude_deg: float = 0.0
    origin_altitude_m: float = 0.0

    def validate(self) -> None:
        super().validate()
        names = tuple(item.value if isinstance(item, SensorType) else str(item)
                      for item in self.channels)
        if names != (SensorType.GNSS.value,):
            raise ValueError("GNSS config must provide exactly the 'gnss' channel")
        if not -90.0 <= self.origin_latitude_deg <= 90.0:
            raise ValueError("origin_latitude_deg must be in [-90, 90]")
        if not -180.0 <= self.origin_longitude_deg <= 180.0:
            raise ValueError("origin_longitude_deg must be in [-180, 180]")


@dataclass(frozen=True)
class ImuSensorConfig(SensorConfig):
    """IMU: acceleration (m/s²), gyro (rad/s), compass (rad)."""

    channels: tuple[SensorType | str, ...] = (SensorType.IMU,)
    gravity_m_s2: float = 9.81
    accelerometer_noise_stddev: float = 0.0
    gyroscope_noise_stddev: float = 0.0
    random_seed: int = 0

    def validate(self) -> None:
        super().validate()
        names = tuple(item.value if isinstance(item, SensorType) else str(item)
                      for item in self.channels)
        if names != (SensorType.IMU.value,):
            raise ValueError("IMU config must provide exactly the 'imu' channel")
        if self.gravity_m_s2 <= 0 or self.accelerometer_noise_stddev < 0 or self.gyroscope_noise_stddev < 0:
            raise ValueError("IMU gravity must be positive and noise standard deviations non-negative")


@dataclass(frozen=True)
class OpticalFlowSensorConfig(SensorConfig):
    """Capture native motion vectors from the selected backend.

    Keep rendered frames consecutive so that the flow has temporal history.
    Read the returned frame metadata for its direction and validity.
    """

    channels: tuple[SensorType | str, ...] = (SensorType.OPTICAL_FLOW,)

    def validate(self) -> None:
        super().validate()
        names = tuple(item.value if isinstance(item, SensorType) else str(item)
                      for item in self.channels)
        if names != (SensorType.OPTICAL_FLOW.value,):
            raise ValueError("Optical-flow config must provide exactly the 'optical_flow' channel")

@dataclass(frozen=True)
class SensorFrame:
    """Captured arrays keyed by logical channel name."""

    arrays: Mapping[str, Mapping[str, Any]]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def data(self, channel: SensorType | str = SensorType.RGB) -> Any:
        name = channel.value if isinstance(channel, SensorType) else str(channel)
        return self.arrays[name]["data"]


class SensorCaptureFuture:
    def __init__(self, futures: Mapping[str, Any], convert: Callable[[Mapping[str, Any]], SensorFrame]):
        self._futures = dict(futures)
        self._convert = convert
        self._resolved = False
        self._result = None
        self._error = None

    def get(self) -> SensorFrame:
        # Native futures can be consumed once; converters may advance history.
        # Resolving the same capture twice must not resample or recompute flow.
        if not self._resolved:
            try:
                self._result = self._convert({name: future.get() for name, future in self._futures.items()})
            except Exception as error:
                self._error = error
            self._resolved = True
        if self._error is not None:
            raise self._error
        return self._result


class Sensor:
    """World-scoped sensor whose work is delegated to its Backend."""

    def __init__(self, backend: Backend, handle: Any, config: SensorConfig):
        self._world = None
        self._backend = backend
        self._handle = handle
        self._config = config

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def config(self) -> SensorConfig:
        return self._config

    @property
    def actor(self) -> Any:
        return self._backend.get_sensor_actor(self)

    @property
    def is_valid(self) -> bool:
        return self._handle is not None

    def _get_backend_handle(self, backend: Backend) -> Any:
        if backend is not self._backend:
            raise ValueError("Sensor belongs to a different backend")
        if self._handle is None:
            raise RuntimeError("Sensor is no longer valid; spawn it in the current world")
        return self._handle

    def _invalidate_from_backend(self, backend: Backend) -> None:
        if backend is not self._backend:
            raise ValueError("Sensor belongs to a different backend")
        self._handle = None

    @classmethod
    def spawn(cls, backend: Backend, config: SensorConfig, *, mount: SensorMount | None = None) -> Sensor:
        return backend.spawn_sensor(config, mount=mount)

    def attach(self, mount: SensorMount) -> None:
        self._backend.attach_sensor(self, mount)

    def set_pose(self, pose: SensorPose | Mapping[str, float] | Any, *, relative: bool = False) -> None:
        self._backend.set_sensor_pose(self, SensorPose.from_value(pose), relative=relative)

    def capture(self, *, copy: bool = True) -> SensorFrame:
        return self._backend.capture_sensor(self, copy=copy)

    def capture_async(self, *, copy: bool = True) -> SensorCaptureFuture:
        return self._backend.capture_sensor_async(self, copy=copy)

    def capture_trajectory(
        self,
        poses: Iterable[SensorPose | Mapping[str, float] | Any],
        *,
        relative: bool = False,
        single_step: bool = True,
        copy: bool = True,
    ) -> list[SensorFrame]:
        if single_step and self._world is not None:
            self._get_backend_handle(self._backend)
            return [
                self._world._capture_sensor_step(
                    self, SensorPose.from_value(value), relative=relative, copy=copy)
                for value in poses
            ]
        return self._backend.capture_sensor_trajectory(
            self, poses, relative=relative, single_step=single_step, copy=copy
        )

    def destroy(self) -> None:
        if self.is_valid:
            self._backend.destroy_sensor(self)
