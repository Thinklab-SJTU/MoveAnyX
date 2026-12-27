"""Video writers and sensor visualizations, independent of simulation stepping."""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING

from moveanyx.sensor import SensorConfig, SensorPose

if TYPE_CHECKING:
    from moveanyx.scene import SensorInstance


def _to_bgr(pixels: Any) -> Any:
    import numpy as np

    image = pixels[:, :, :3]
    if np.issubdtype(image.dtype, np.floating):
        image = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    # SensorFrame RGB data follows the public RGB channel contract. OpenCV's
    # VideoWriter expects BGR byte order.
    return np.ascontiguousarray(image[:, :, ::-1])


def _ray_sensor_visualization(channel: str, data: Any, config: SensorConfig) -> Any:
    import cv2
    import numpy as np

    values = np.asarray(data, dtype=np.float32).reshape(-1, 4)
    image = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    range_m = max(float(getattr(config, "range_m", 100.0)), 1.0)
    # Sensor ranges are often tens of metres, while comparison scenes are
    # concentrated around the ego. Use a close-range top view so nearby
    # geometry remains legible, and keep the ego at the image centre.
    view_range_m = min(range_m, 12.0)
    scale = 0.46 * min(config.width, config.height) / view_range_m
    cx, cy = config.width // 2, config.height // 2
    for radius_m in range(2, int(view_range_m) + 1, 2):
        radius_px = int(round(radius_m * scale))
        cv2.circle(image, (cx, cy), radius_px, (32, 32, 32), 1, cv2.LINE_AA)
        cv2.putText(image, f"{radius_m}m", (cx + 4, cy - radius_px + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.line(image, (cx, 0), (cx, config.height - 1), (24, 24, 24), 1)
    cv2.line(image, (0, cy), (config.width - 1, cy), (24, 24, 24), 1)
    if channel == "lidar" and values.size:
        px = np.rint(cx - values[:, 1] * scale).astype(np.int32)
        py = np.rint(cy - values[:, 0] * scale).astype(np.int32)
        valid = (px >= 0) & (px < config.width) & (py >= 0) & (py < config.height)
        strength = np.clip(values[:, 3] * 255.0, 0, 255).astype(np.uint8)
        for x, y, value in zip(px[valid], py[valid], strength[valid]):
            cv2.circle(image, (int(x), int(y)), 1,
                       (int(value) // 4, int(value), int(value)), -1, cv2.LINE_AA)
    elif channel == "radar" and values.size:
        velocity, azimuth, elevation, depth = values.T
        planar = depth * np.cos(elevation)
        forward = planar * np.cos(azimuth)
        lateral = planar * np.sin(azimuth)
        px = np.rint(cx - lateral * scale).astype(np.int32)
        py = np.rint(cy - forward * scale).astype(np.int32)
        valid = (px >= 0) & (px < config.width) & (py >= 0) & (py < config.height)
        speed = np.clip(velocity / 15.0, -1.0, 1.0)
        for x, y, v in zip(px[valid], py[valid], speed[valid]):
            color = (int(255 * max(-v, 0.0)), 220, int(255 * max(v, 0.0)))
            cv2.circle(image, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 6, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(image, (cx, cy), (cx, max(0, cy - 30)),
                    (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)
    cv2.putText(image, channel.upper(), (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, f"+/- {view_range_m:g} m", (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return image


def _frame_to_bgr(frame: Any, channel: str, config: SensorConfig) -> Any:
    if channel in {"lidar", "radar"}:
        return _ray_sensor_visualization(channel, frame.data(channel), config)
    if channel == "optical_flow":
        import cv2
        import numpy as np

        flow = np.asarray(frame.data(channel), dtype=np.float32)
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
        hsv[..., 0] = np.mod(angle / 2.0, 180).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(magnitude * 12.0, 0, 255).astype(np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if "optical_flow_valid" in frame.arrays:
            image[~frame.data("optical_flow_valid")] = (32, 32, 32)
        return image
    if channel in {"gnss", "imu"}:
        import cv2
        import numpy as np

        data = np.asarray(frame.data(channel), dtype=np.float64).reshape(-1)
        fields = frame.arrays[channel].get("fields", ())
        image = np.full((config.height, config.width, 3), 245, dtype=np.uint8)
        cv2.putText(image, channel.upper(), (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (20, 20, 20), 2, cv2.LINE_AA)
        if channel == "gnss":
            lines = (f"Latitude:  {data[0]:.8f} deg", f"Longitude: {data[1]:.8f} deg",
                     f"Altitude:  {data[2]:.3f} m") if data.size >= 3 else ("No GNSS fix",)
            for index, line in enumerate(lines):
                cv2.putText(image, line, (18, 88 + index * 48), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (30, 30, 30), 2, cv2.LINE_AA)
        else:
            limits = (10.0, 10.0, 10.0, 2.0, 2.0, 2.0, np.pi)
            count = min(data.size, len(fields), len(limits))
            left, right = 150, max(151, config.width - 18)
            center = (left + right) // 2
            for index in range(count):
                y = 82 + index * max(28, (config.height - 100) // max(count, 1))
                label = fields[index]
                value = float(data[index])
                cv2.putText(image, f"{label}: {value:+.3f}", (18, y + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
                cv2.line(image, (left, y), (right, y), (190, 190, 190), 1)
                normalized = float(np.clip(value / limits[index], -1, 1))
                end = center + int(normalized * (right - left) / 2)
                cv2.rectangle(image, (min(center, end), y - 5), (max(center, end), y + 5),
                              (40, 120, 220) if normalized >= 0 else (220, 100, 40), -1)
        return image
    return _to_bgr(frame.data(channel))


class _VideoRecorder:
    def __init__(self, path: str | Path, config: SensorConfig, *, channel: str, fps: float):
        import cv2

        if fps <= 0.0:
            raise ValueError("capture fps must be positive")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.channel = channel
        self.config = config
        self.writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
            (config.width, config.height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not create video {self.path}")

    def write(self, frame: Any) -> None:
        self.writer.write(_frame_to_bgr(frame, self.channel, self.config))

    def close(self) -> None:
        self.writer.release()


class _ArrayRecorder:
    """Save one numeric SensorFrame per simulation sample with its frame IDs."""
    def __init__(self, directory: str | Path):
        self.path = Path(directory).resolve()
        self.path.mkdir(parents=True, exist_ok=False)
        self.frames = []

    def write(self, frame: Any) -> None:
        import numpy as np

        arrays = {name: np.asarray(frame.data(name)) for name in frame.arrays}
        if any(array.dtype.hasobject for array in arrays.values()):
            raise ValueError("Sensor data must contain numeric arrays")
        path = self.path / f"{len(self.frames):06d}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        self.frames.append({"file": path.name, **frame.metadata})

    def close(self) -> None:
        import json

        (self.path / "frames.json").write_text(
            json.dumps(self.frames, indent=2), encoding="utf8")


def _rotation_matrix(pose: Any) -> Any:
    import numpy as np

    pitch, yaw, roll = map(math.radians, (pose.pitch, pose.yaw, pose.roll))
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    sr, cr = math.sin(roll), math.cos(roll)
    return np.asarray((
        (cp * cy, -sr * sp * cy - cr * sy, -cr * sp * cy + sr * sy),
        (cp * sy, -sr * sp * sy + cr * cy, -cr * sp * sy - sr * cy),
        (sp, sr * cp, cr * cp),
    ), dtype=np.float32)


def _resize_panel(image: Any, width: int, height: int) -> Any:
    import cv2
    import numpy as np

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


class _SensorComparisonRecorder:
    """Synchronized top views and third-person ray projections."""

    def __init__(self, path: str | Path, rgb: SensorInstance, lidar: SensorInstance,
                 radar: SensorInstance, *, fps: float, every_n_frames: int = 1):
        import cv2

        if not math.isfinite(fps) or fps <= 0 or not isinstance(every_n_frames, int) or every_n_frames < 1:
            raise ValueError("Comparison recording requires positive fps and an integer frame stride")
        for sensor, channel in ((rgb, "rgb"), (lidar, "lidar"), (radar, "radar")):
            if channel not in sensor.value.config.channel_names():
                raise ValueError(f"Comparison sensor {sensor.name!r} does not provide {channel!r}")
        self.every_n_frames = every_n_frames
        self.sensors = (rgb, lidar, radar)
        self.start_frame = rgb.world.frame_index
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rgb, self.lidar, self.radar = rgb, lidar, radar
        self.panel_width, self.panel_height = rgb.value.config.width, rgb.value.config.height
        rotations_per_second = float(getattr(lidar.value.config, "rotation_frequency_hz", 10.0))
        sample_period = rgb.world.simulator.config.fixed_delta_time * self.every_n_frames
        history_frames = max(1, math.ceil(1.0 / (sample_period * rotations_per_second)))
        self.lidar_history: deque[Any] = deque(maxlen=history_frames)
        self.writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
            (self.panel_width * 3, self.panel_height * 2),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not create comparison video {self.path}")

    def samples_frame(self, frame_index: int) -> bool:
        return (frame_index - self.start_frame) % self.every_n_frames == 0

    @staticmethod
    def _to_world(points: Any, sensor_pose: SensorPose) -> Any:
        import numpy as np

        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        sensor_rotation = _rotation_matrix(sensor_pose)
        sensor_translation = np.asarray(
            (sensor_pose.x, sensor_pose.y, sensor_pose.z), dtype=np.float32) * 0.01
        return points @ sensor_rotation.T + sensor_translation

    def _project_world(self, world_points: Any,
                       camera_pose: SensorPose) -> tuple[Any, Any, Any]:
        import numpy as np

        world_points = np.asarray(world_points, dtype=np.float32).reshape(-1, 3)
        camera_rotation = _rotation_matrix(camera_pose)
        camera_translation = np.asarray(
            (camera_pose.x, camera_pose.y, camera_pose.z), dtype=np.float32) * 0.01
        camera_points = (world_points - camera_translation) @ camera_rotation
        forward = camera_points[:, 0]
        focal = self.panel_width / (
            2.0 * math.tan(math.radians(self.rgb.value.config.fov) * 0.5))
        valid = forward > 0.05
        u = self.panel_width * 0.5 + camera_points[:, 1] * focal / np.maximum(forward, 0.05)
        v = self.panel_height * 0.5 - camera_points[:, 2] * focal / np.maximum(forward, 0.05)
        valid &= (u >= 0) & (u < self.panel_width) & (v >= 0) & (v < self.panel_height)
        return np.rint(u[valid]).astype(np.int32), np.rint(v[valid]).astype(np.int32), valid

    def capture_world_poses(self) -> dict[str, SensorPose]:
        poses: dict[str, SensorPose] = {}
        for sensor in self.sensors:
            pose = sensor.world.backend.get_entity_pose(sensor.value.actor)
            poses[sensor.name] = SensorPose.from_value({**pose.location, **pose.rotation})
        return poses

    @staticmethod
    def _label(image: Any, text: str) -> None:
        import cv2

        height, width = image.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, text_height), _ = cv2.getTextSize(text, font, 1.0, 1)
        pad = max(1, min(12, width // 32, height // 8))
        scale = min(0.7, (width - 2 * pad) / text_width, (height - 2 * pad) / text_height)
        if scale <= 0:
            return
        (_, label_height), _ = cv2.getTextSize(text, font, scale, 1)
        cv2.rectangle(image, (0, 0), (width, label_height + 2 * pad), (0, 0, 0), -1)
        cv2.putText(image, text, (pad, label_height + pad), font, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)

    def write(self, frames: Mapping[str, Any], poses: Mapping[str, SensorPose]) -> None:
        import cv2
        import numpy as np

        rgb = _to_bgr(frames[self.rgb.name].data("rgb")).copy()
        lidar_data = np.asarray(frames[self.lidar.name].data("lidar"), dtype=np.float32).reshape(-1, 4)
        radar_data = np.asarray(frames[self.radar.name].data("radar"), dtype=np.float32).reshape(-1, 4)
        # Keep each sweep fragment with the LiDAR world pose at acquisition.
        # Historical points are transformed to world space before projection
        # into the current camera, compensating ego translation and rotation.
        self.lidar_history.append((lidar_data.copy(), poses[self.lidar.name]))

        lidar_top = _ray_sensor_visualization("lidar", lidar_data, self.lidar.value.config)
        radar_top = _ray_sensor_visualization("radar", radar_data, self.radar.value.config)
        lidar_overlay, radar_overlay = rgb.copy(), rgb.copy()

        accumulated_world = []
        accumulated_intensity = []
        for historical_data, historical_pose in self.lidar_history:
            if historical_data.size:
                accumulated_world.append(self._to_world(
                    historical_data[:, :3], historical_pose))
                accumulated_intensity.append(historical_data[:, 3])
        if accumulated_world:
            world_points = np.concatenate(accumulated_world, axis=0)
            intensities = np.concatenate(accumulated_intensity, axis=0)
            x, y, valid = self._project_world(world_points, poses[self.rgb.name])
            intensity = np.clip(intensities[valid] * 255.0, 0, 255).astype(np.uint8)
            overlay = lidar_overlay.copy()
            for px, py, value in zip(x, y, intensity):
                cv2.circle(overlay, (int(px), int(py)), 2,
                           (20, int(value), 255), -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.85, lidar_overlay, 0.15, 0, lidar_overlay)

        if radar_data.size:
            velocity, azimuth, elevation, depth = radar_data.T
            planar = depth * np.cos(elevation)
            points = np.column_stack((planar * np.cos(azimuth),
                                      planar * np.sin(azimuth),
                                      depth * np.sin(elevation)))
            radar_world = self._to_world(points, poses[self.radar.name])
            x, y, valid = self._project_world(radar_world, poses[self.rgb.name])
            speed = np.clip(velocity[valid] / 15.0, -1.0, 1.0)
            overlay = radar_overlay.copy()
            for px, py, value in zip(x, y, speed):
                color = (int(255 * max(-value, 0.0)), 220,
                         int(255 * max(value, 0.0)))
                cv2.circle(overlay, (int(px), int(py)), 5, color, -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.85, radar_overlay, 0.15, 0, radar_overlay)

        panels = [
            _resize_panel(rgb, self.panel_width, self.panel_height),
            _resize_panel(lidar_top, self.panel_width, self.panel_height),
            _resize_panel(radar_top, self.panel_width, self.panel_height),
            rgb.copy(), lidar_overlay, radar_overlay,
        ]
        labels = ("RGB", "LIDAR TOP VIEW", "RADAR TOP VIEW", "RGB REFERENCE",
                  f"LIDAR OVERLAY ({len(self.lidar_history)} SAMPLES)", "RADAR OVERLAY")
        for panel, label in zip(panels, labels):
            self._label(panel, label)
        self.writer.write(np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:]))))

    def close(self) -> None:
        self.writer.release()


