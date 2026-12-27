"""Recording configuration independent of task intent and solver settings."""
from dataclasses import dataclass
from pathlib import Path

from moveanyx._cleanup import cleanup_all


@dataclass(frozen=True)
class Recording:
    sensor: object
    path: str | Path
    channel: str = 'rgb'
    fps: float = 30.
    every_n_frames: int = 1


@dataclass(frozen=True)
class CaptureConfig:
    recordings: tuple[Recording, ...]


class CaptureSession:
    def __init__(self, world, config):
        self.world, self.config = world, config
        self._active = []
        self.receipts = []

    def __enter__(self):
        import math
        from moveanyx.scene import SensorInstance
        resolved = []
        sensors, paths = set(), set()
        for item in self.config.recordings:
            sensor = self.world.tasks.entity(item.sensor)
            if not isinstance(sensor, SensorInstance):raise TypeError('Recording requires a sensor entity')
            path = Path(item.path).expanduser().resolve()
            if path.exists():raise FileExistsError(f'Preserving existing recording: {path}')
            if sensor.name in sensors or path in paths:raise ValueError('Duplicate recording sensor or path')
            if sensor.capturing:raise RuntimeError('Sensor already has an active recorder')
            if item.channel not in sensor.value.config.channel_names():
                raise ValueError(f'Sensor does not provide {item.channel!r}')
            if not math.isfinite(item.fps) or item.fps <= 0 or item.every_n_frames < 1:
                raise ValueError('Invalid recording sampling rate')
            sensors.add(sensor.name);paths.add(path);resolved.append((sensor,item,path))
        try:
            for sensor,item,path in resolved:
                sensor.start_capture(path,channel=item.channel,fps=item.fps,
                                     every_n_frames=item.every_n_frames)
                self._active.append(sensor)
                from dataclasses import asdict
                self.receipts.append(dict(sensor=sensor.ref.name,entity_ref=asdict(sensor.ref),path=str(path),
                    channel=item.channel,fps=item.fps,every_n_frames=item.every_n_frames,
                    start_world_frame=self.world.frame_index))
        except BaseException as error:
            cleanup_all(self.close, primary=error)
            raise
        return self

    def close(self):
        active, self._active = self._active, []
        try:
            cleanup_all(*(sensor.stop_capture for sensor in reversed(active)))
        finally:
            for receipt in self.receipts:
                receipt.setdefault('end_world_frame', self.world.frame_index)

    def __exit__(self, exc_type, exc, traceback):
        cleanup_all(self.close, primary=exc)
