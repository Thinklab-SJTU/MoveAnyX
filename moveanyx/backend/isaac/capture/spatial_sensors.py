"""Snapshot ray sensors and pose-derived measurements in Isaac's metre stage."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from math import atan2, cos, degrees, hypot, pi, radians, sin
from typing import Any, Mapping

import numpy as np

from moveanyx.calibration import quaternion_matrix
from moveanyx.quaternions import inverse_wxyz, multiply_wxyz, normalize_wxyz
from moveanyx.sensor import GnssSensorConfig, ImuSensorConfig, LidarSensorConfig, RadarSensorConfig


SPATIAL_SENSOR_CONFIGS = {
    "lidar": LidarSensorConfig,
    "radar": RadarSensorConfig,
    "imu": ImuSensorConfig,
    "gnss": GnssSensorConfig,
}

_FIELDS = {
    "lidar": ("x", "y", "z", "intensity"),
    "radar": ("velocity", "azimuth", "elevation", "depth"),
    "imu": ("accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2",
            "gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s", "compass_rad"),
    "gnss": ("latitude_deg", "longitude_deg", "altitude_m"),
}
_UNITS = {
    "lidar": ("m", "m", "m", "1"),
    "radar": ("m/s", "rad", "rad", "m"),
    "imu": ("m/s^2", "m/s^2", "m/s^2", "rad/s", "rad/s", "rad/s", "rad"),
    "gnss": ("deg", "deg", "m"),
}
_SENSOR_AXES = ("forward", "left", "up")
_WGS84_A = 6378137.0
_WGS84_E2 = 6.6943799901413165e-3


def _gnss_fix(enu: np.ndarray, latitude_deg: float, longitude_deg: float,
              altitude_m: float) -> np.ndarray:
    """Transform local ENU through ECEF to WGS84 geodetic coordinates."""
    if not np.any(enu):
        return np.array([latitude_deg, longitude_deg, altitude_m], dtype=np.float64)
    phi, lam = radians(latitude_deg), radians(longitude_deg)
    sin_phi, cos_phi = sin(phi), cos(phi)
    sin_lam, cos_lam = sin(lam), cos(lam)
    n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_phi**2)
    origin = np.array(((n + altitude_m) * cos_phi * cos_lam,
                       (n + altitude_m) * cos_phi * sin_lam,
                       (n * (1.0 - _WGS84_E2) + altitude_m) * sin_phi))
    basis = np.array(((-sin_lam, cos_lam, 0),
                      (-sin_phi * cos_lam, -sin_phi * sin_lam, cos_phi),
                      (cos_phi * cos_lam, cos_phi * sin_lam, sin_phi)))
    x, y, z = origin + enu @ basis
    p = hypot(x, y)
    if p < 1e-9:
        polar_radius = _WGS84_A * np.sqrt(1.0 - _WGS84_E2)
        return np.array([90.0 if z >= 0.0 else -90.0, longitude_deg, abs(z) - polar_radius])
    latitude = atan2(z, p * (1.0 - _WGS84_E2))
    for _ in range(6):
        n = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin(latitude)**2)
        latitude = atan2(z + _WGS84_E2 * n * sin(latitude), p)
    altitude = p * cos(latitude) + z * sin(latitude) - _WGS84_A * np.sqrt(
        1.0 - _WGS84_E2 * sin(latitude)**2)
    return np.array([degrees(latitude), degrees(atan2(y, x)), altitude])


@dataclass(frozen=True)
class _Pose:
    position: np.ndarray
    orientation: np.ndarray
    time: float


class SpatialSensor:
    """One spatial channel. Capturing neither renders nor steps simulation."""

    def __init__(self, config: Mapping[str, Any]):
        (self.kind,) = config["channels"]
        self.config = asdict(SPATIAL_SENSOR_CONFIGS[self.kind]())
        self.config.update(config)
        for field, value in self.config.items():
            if isinstance(value, (int, float)) and not np.isfinite(value):
                raise ValueError(f"{self.kind} {field} must be finite")
        if self.kind == "lidar" and min(self.config["noise_stddev_m"],
                                        self.config["atmosphere_attenuation_rate"]) < 0:
            raise ValueError("LiDAR attenuation and noise must be non-negative")
        self._poses: deque[_Pose] = deque(maxlen=3)
        self._rigid_views: dict[str, Any] = {}
        self._physics_view = None
        self._visual_scene = None
        self._clock_origin: float | None = None
        self._cached_measurement = None

    def reset_history(self) -> None:
        self._poses.clear()
        self._rigid_views.clear()
        self._physics_view = None
        self._visual_scene = None
        self._clock_origin = None
        self._cached_measurement = None

    def sample_pose(self, position_m: Any, orientation_wxyz: Any, timestamp: float) -> None:
        """Register a control tick, including ticks that are not recorded."""
        position = np.asarray(position_m, dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(timestamp):
            raise ValueError("Spatial sensor requires a finite XYZ pose and simulation timestamp")
        orientation = normalize_wxyz(orientation_wxyz)
        if self._poses and timestamp < self._poses[-1].time:
            self.reset_history()
        if self._clock_origin is None:
            self._clock_origin = timestamp
        if self._poses and timestamp == self._poses[-1].time:
            previous = self._poses[-1]
            if np.array_equal(previous.position, position) and (
                np.array_equal(previous.orientation, orientation)
                or np.array_equal(previous.orientation, -orientation)
            ):
                return
            self._poses.pop()
        self._poses.append(_Pose(position.copy(), orientation, timestamp))
        self._cached_measurement = None

    def _rng(self, timestamp: float) -> np.random.Generator:
        seed = int(self.config.get("random_seed", 0)) & 0xFFFFFFFF
        tick_ns = round(timestamp * 1e9)
        return np.random.default_rng([seed, tick_ns & 0xFFFFFFFF, (tick_ns >> 32) & 0xFFFFFFFF])

    def _imu(self, pose: _Pose) -> tuple[np.ndarray, dict[str, Any]]:
        rotation = quaternion_matrix(pose.orientation)
        world_accel = np.zeros(3)
        gyro = np.zeros(3)
        if len(self._poses) >= 2:
            previous = self._poses[-2]
            dt = pose.time - previous.time
            delta = multiply_wxyz(pose.orientation, inverse_wxyz(previous.orientation))
            if delta[0] < 0.0:
                delta = -delta
            axis_length = np.linalg.norm(delta[1:])
            if axis_length > 1e-14:
                angle = 2.0 * atan2(axis_length, delta[0])
                gyro = ((angle / (axis_length * dt)) * delta[1:]) @ rotation
            if len(self._poses) == 3:
                earlier = self._poses[0]
                prior_dt = previous.time - earlier.time
                world_accel = ((pose.position - previous.position) / dt
                               - (previous.position - earlier.position) / prior_dt) / (0.5 * (dt + prior_dt))
        world_accel[2] += self.config["gravity_m_s2"]
        accel = world_accel @ rotation
        rng = self._rng(pose.time)
        accel += rng.normal(0.0, self.config["accelerometer_noise_stddev"], size=3)
        gyro += rng.normal(0.0, self.config["gyroscope_noise_stddev"], size=3)
        heading = rotation[:2, 0]
        compass_valid = bool(np.linalg.norm(heading) > 1e-10)
        compass = atan2(*heading) % (2.0 * pi) if compass_valid else 0.0
        return np.array([*accel, *gyro, compass], dtype=np.float32), {
            "source": "isaac_mount_pose_history", "frame_axes": _SENSOR_AXES,
            "gyro_valid": len(self._poses) >= 2, "acceleration_valid": len(self._poses) == 3,
            "compass_valid": compass_valid, "gravity_m_s2": self.config["gravity_m_s2"],
            "compass_convention": "clockwise_from_world_+Y_north_toward_+X_east",
        }

    def _ray_directions(self, timestamp: float, dt: float,
                        rng: np.random.Generator) -> np.ndarray:
        cfg = self.config
        count = max(1, round(cfg["points_per_second"] * dt))
        if self.kind == "lidar":
            channels = cfg["laser_channels"]
            points_per_channel = max(1, count // channels)
            horizontal_fov = cfg["horizontal_fov_deg"]
            scan_hz = cfg["rotation_frequency_hz"]
            # Use a periodic sector for partial FOVs as well as a full spin.
            phase = ((timestamp - self._clock_origin) * scan_hz
                     + (np.arange(points_per_channel) + 0.5) * dt * scan_hz / points_per_channel)
            azimuth = np.deg2rad((phase % 1.0 - 0.5) * horizontal_fov)
            elevations = (np.linspace(cfg["upper_fov_deg"], cfg["lower_fov_deg"], channels)
                          if channels > 1 else np.array([(cfg["upper_fov_deg"] + cfg["lower_fov_deg"]) / 2.0]))
            azimuth, elevation = np.meshgrid(azimuth, np.deg2rad(elevations))
            directions = np.column_stack((np.cos(elevation).ravel() * np.cos(azimuth).ravel(),
                                          np.cos(elevation).ravel() * np.sin(azimuth).ravel(),
                                          np.sin(elevation).ravel()))
            if cfg["dropoff_general_rate"]:
                directions = directions[rng.random(len(directions)) >= cfg["dropoff_general_rate"]]
            return directions
        az = rng.uniform(-1.0, 1.0, size=count) * np.tan(radians(cfg["horizontal_fov_deg"]) / 2.0)
        el = rng.uniform(-1.0, 1.0, size=count) * np.tan(radians(cfg["vertical_fov_deg"]) / 2.0)
        direction = np.column_stack((np.ones(count), az, el))
        return direction / np.linalg.norm(direction, axis=1, keepdims=True)

    def _ray_measurement(self, pose: _Pose, sample_dt: float, ignore_path: str | None,
                         physics_view: Any) -> tuple[np.ndarray, dict[str, Any]]:
        import carb
        import omni.usd
        from omni.physx import get_physx_scene_query_interface

        if not np.isfinite(sample_dt) or sample_dt <= 0.0:
            raise ValueError("Ray sensor sample duration must be positive and finite")
        rng = self._rng(pose.time)
        local = self._ray_directions(pose.time, sample_dt, rng)
        world = local @ quaternion_matrix(pose.orientation).T
        origin = carb.Float3(*pose.position.tolist())
        max_range = self.config["range_m"]
        query = get_physx_scene_query_interface()
        stage = omni.usd.get_context().get_stage()
        if physics_view is not self._physics_view:
            self._rigid_views.clear()
            self._physics_view = physics_view
        visual_enabled = bool(self.config.get("include_static_visual_triangles"))
        if visual_enabled:
            import omni.timeline
            from moveanyx.backend.isaac.capture.spatial_visual_rays import VisualRayScene

            if self._visual_scene is None:
                self._visual_scene = VisualRayScene()
            stage_time_code = omni.timeline.get_timeline_interface().get_current_time() * stage.GetTimeCodesPerSecond()
            visual_distance, visual_velocity, visual_valid = self._visual_scene.query(
                stage, pose.position, world, max_range, pose.time, stage_time_code, ignore_path,
                velocity=self.kind == "radar")
        else:
            visual_distance = np.full(len(world), np.inf)
        sensor_velocity_valid = len(self._poses) >= 2
        sensor_velocity = np.zeros(3)
        if sensor_velocity_valid:
            previous = self._poses[-2]
            sensor_velocity = (pose.position - previous.position) / (pose.time - previous.time)
        rows = []
        velocity_valid = []
        visual_hits = 0
        body_states: dict[str, Any] = {}
        for index, (d_local, d_world) in enumerate(zip(local, world)):
            hit = _closest_hit(query, origin, carb.Float3(*d_world.tolist()), max_range, ignore_path)
            distance = float(hit[0]) if hit is not None else np.inf
            use_visual = visual_distance[index] < distance
            if use_visual:
                distance = float(visual_distance[index])
                visual_hits += 1
            if not np.isfinite(distance):
                continue
            if self.kind == "lidar":
                depth = max(0.0, distance + rng.normal(0.0, self.config["noise_stddev_m"]))
                intensity = np.exp(-self.config["atmosphere_attenuation_rate"] * depth)
                rows.append((*tuple(d_local * depth), intensity))
                continue
            if use_visual:
                velocity = visual_velocity[index]
                target_valid = bool(visual_valid[index])
            else:
                _, body, hit_position, instanced = hit
                if body not in body_states:
                    body_states[body] = self._rigid_state(stage, body)
                state = body_states[body]
                velocity = np.zeros(3)
                target_valid = state is not None and not instanced
                if state is not None and state is not False:
                    linear, angular, center = state
                    velocity = linear + np.cross(angular, np.asarray(hit_position) - center)
            # Matches the public radar fields: positive radial speed is receding.
            radial = float((velocity - sensor_velocity) @ d_world)
            azimuth = atan2(d_local[1], d_local[0])
            elevation = atan2(d_local[2], hypot(d_local[0], d_local[1]))
            rows.append((radial, azimuth, elevation, distance))
            velocity_valid.append(sensor_velocity_valid and target_valid)
        metadata = {
            "source": "isaac_physx_and_usd_visual_triangles" if visual_enabled else "isaac_physx_scene_query",
            "frame_axes": _SENSOR_AXES, "sample_window_s": sample_dt,
            "rays_cast": len(world), "visual_triangle_hits": visual_hits,
            "surface_time_model": "all_rays_at_capture_timestamp",
        }
        if self.kind == "radar":
            metadata.update(velocity_valid=velocity_valid, velocity_convention="positive_receding")
        else:
            metadata["intensity_model"] = "exponential_range_attenuation"
        return np.asarray(rows, dtype=np.float32).reshape(-1, 4), metadata

    def _rigid_state(self, stage: Any, path: str) -> Any:
        """Return None for unavailable velocities and False for static colliders."""
        from pxr import UsdPhysics

        prim = stage.GetPrimAtPath(path) if path else None
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return False
        if self._physics_view is None:
            return None
        view = self._rigid_views.get(path)
        if view is None:
            view = self._physics_view.create_rigid_body_view(path)
            if view is None or view.count != 1:
                return None
            self._rigid_views[path] = view
        if hasattr(view, "check") and not view.check():
            self._rigid_views.pop(path, None)
            return None
        velocity = np.asarray(view.get_velocities())[0]
        pose = np.asarray(view.get_transforms())[0]
        com_local = np.asarray(view.get_coms())[0, :3]
        com_world = pose[:3] + quaternion_matrix(pose[[6, 3, 4, 5]]) @ com_local
        return velocity[:3], velocity[3:], com_world

    def capture(self, position_m: Any, orientation_wxyz: Any, timestamp: float,
                sample_dt: float, *, ignore_path: str | None = None,
                physics_view: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.sample_pose(position_m, orientation_wxyz, timestamp)
        pose = self._poses[-1]
        # Keep deterministic same-instant readouts and avoid updating ray/pose history
        # on duplicate captures. Geometry may change externally at the same time.
        if self.kind == "imu":
            if self._cached_measurement is None:
                self._cached_measurement = self._imu(pose)
            data, metadata = self._cached_measurement
        elif self.kind == "gnss":
            datum = [self.config[f"origin_{name}"] for name in ("latitude_deg", "longitude_deg", "altitude_m")]
            data = _gnss_fix(pose.position, *datum)
            metadata = {"source": "isaac_mount_position_wgs84", "datum": datum,
                        "world_axes": ("east", "north", "up")}
        else:
            data, metadata = self._ray_measurement(pose, sample_dt, ignore_path, physics_view)
        return data, {**metadata, "fields": _FIELDS[self.kind], "units": _UNITS[self.kind]}


def _closest_hit(query: Any, origin: Any, direction: Any, max_range: float,
                 ignore_path: str | None) -> tuple | None:
    def ignored(path: str) -> bool:
        return bool(ignore_path and (path == ignore_path or path.startswith(ignore_path + "/")))

    hit = query.raycast_closest(origin, direction, max_range, True)
    if not hit["hit"]:
        return None
    if not ignored(hit["rigidBody"]) and not ignored(hit["collision"]):
        return hit["distance"], hit["rigidBody"], hit["position"], hit.get("protoIndex", 0xFFFFFFFF) != 0xFFFFFFFF

    nearest = None

    def report(candidate: Any) -> bool:
        nonlocal nearest
        if not ignored(candidate.rigid_body) and not ignored(candidate.collision) and (
            nearest is None or candidate.distance < nearest[0]
        ):
            nearest = (candidate.distance, candidate.rigid_body, candidate.position,
                       getattr(candidate, "protoIndex", 0xFFFFFFFF) != 0xFFFFFFFF)
        return True

    query.raycast_all(origin, direction, max_range, report, True)
    return nearest
