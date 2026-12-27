"""Read coordinated RTX camera samples from a continuously playing Replicator graph."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Mapping

import numpy as np

from moveanyx._cleanup import cleanup_all


_ANNOTATORS = {
    "rgb": "rgb",
    "depth": "distance_to_image_plane",
    "normal": "normals",
    "instance": "instance_id_segmentation_fast",
    "optical_flow": "motion_vectors",
}
_CAPTURE_SETTINGS = {"/omni/replicator/captureOnPlay": False, "/omni/replicator/RTSubframes": 1}


@dataclass(frozen=True)
class PlayingCameraFrame:
    sequence: int
    reference_time_s: float
    raw_by_sensor: Mapping[str, dict[str, Any]]


class PlayingCameraCapture:
    """Coalesce per-camera writer callbacks only at a shared render reference time.

    The worker owns the stage, physics step, and render loop. Call start and
    close with physics execution disabled, since Replicator performs Kit updates
    while priming or draining its graph. Camera render products are borrowed.
    """

    def __init__(self) -> None:
        self._writers: list[Any] = []
        self._settings: Any = None
        self._previous_settings: dict[str, Any] = {}
        self._sensor_ids: set[str] = set()
        self._pending: dict[Fraction, dict[str, dict[str, Any]]] = {}
        self._complete: deque[PlayingCameraFrame] = deque(maxlen=6)
        self._latest_stamp: Fraction | None = None
        self._started = False
        self._incomplete: dict[str, str] = {}

    @property
    def sequence(self) -> int:
        return self._complete[-1].sequence if self._complete else 0

    @property
    def incomplete(self) -> dict[str, str]:
        """Describe the latest missing buffer per render product for diagnostics."""
        return dict(self._incomplete)

    def start(self, cameras: Mapping[str, Any]) -> None:
        import carb.settings
        import omni.replicator.core as rep

        if self._started or self._writers:
            raise RuntimeError("Close the active Isaac camera writer before restarting it")
        if not cameras:
            raise ValueError("The active camera graph needs at least one camera")
        self._sensor_ids = set(cameras)
        self._settings = carb.settings.get_settings()
        self._previous_settings = {path: self._settings.get(path) for path in _CAPTURE_SETTINGS}
        try:
            for path, value in _CAPTURE_SETTINGS.items():
                self._settings.set(path, value)
            for identifier, channels in cameras.items():
                camera = channels.camera
                selected = {key: name for key, name in _ANNOTATORS.items() if key in channels.channels}
                writer = self._make_writer(rep, identifier, selected, camera.get_resolution())
                self._writers.append(writer)
                writer.attach([camera.get_render_product_path()])
            self._started = True
            rep.orchestrator.run(start_timeline=True)
        except BaseException as error:
            cleanup_all(self.close, primary=error)
            raise

    def _make_writer(self, rep, identifier, annotators, resolution):
        owner = self

        class CameraWriter(rep.Writer):
            data_structure = "legacy"

            def __init__(self):
                self.version = "1.0.0"
                self.annotators = [
                    rep.AnnotatorRegistry.get_annotator(name, init_params={"colorize": False})
                    if channel == "instance" else name
                    for channel, name in annotators.items()
                ]

            def write_metadata(self):
                self._is_metadata_written = True

            def write(self, data):
                owner._record(identifier, annotators, resolution, data)

        return CameraWriter()

    def _record(self, identifier, annotators, resolution, payload):
        reference_time = payload.get("reference_time")
        if not reference_time or reference_time[1] <= 0:
            self._incomplete[identifier] = "missing Replicator reference time"
            return
        stamp = Fraction(float(reference_time[0])) / Fraction(float(reference_time[1]))
        if self._latest_stamp is not None and stamp <= self._latest_stamp:
            return
        width, height = resolution
        image_shape = height, width
        raw = {}
        for channel, annotator in annotators.items():
            value = payload.get(annotator)
            if isinstance(value, dict):
                if channel == "instance":
                    labels = value.get("info", value).get("idToLabels")
                    if labels is None:
                        self._incomplete[identifier] = "missing instance ID labels"
                        return
                    raw["instance_labels"] = dict(labels)
                value = value.get("data")
            elif channel == "instance":
                self._incomplete[identifier] = "missing instance ID payload"
                return
            if value is None or value.shape[:2] != image_shape:
                self._incomplete[identifier] = f"missing or mis-sized {annotator} buffer"
                return
            if channel == "rgb":
                value = value[..., :3]
            raw[channel] = np.array(value, copy=True)
        self._incomplete.pop(identifier, None)
        pending = self._pending.setdefault(stamp, {})
        pending[identifier] = raw
        if pending.keys() == self._sensor_ids:
            self._complete.append(PlayingCameraFrame(self.sequence + 1, float(stamp), pending))
            self._latest_stamp = stamp
            self._pending = {time: partial for time, partial in self._pending.items() if time > stamp}
        elif len(self._pending) > 4:
            del self._pending[min(self._pending)]

    def latest_after(self, sequence: int, *, sensor_ids=None) -> PlayingCameraFrame | None:
        if not self._complete:
            return None
        frame = self._complete[-1]
        if frame.sequence <= sequence:
            return None
        if sensor_ids is not None and not frame.raw_by_sensor.keys() >= set(sensor_ids):
            return None
        return frame

    def first_at_or_after(self, reference_time_s: float, *, sequence: int) -> PlayingCameraFrame | None:
        """Return the earliest retained complete frame at or after a target stamp."""
        for frame in self._complete:
            if frame.sequence > sequence and frame.reference_time_s >= reference_time_s - 1e-5:
                return frame
        return None

    def close(self, render_update: Callable[[], None] | None = None) -> None:
        writers, self._writers = self._writers, []
        self._pending.clear()
        self._complete.clear()
        self._latest_stamp = None
        self._incomplete.clear()
        self._sensor_ids.clear()

        def stop():
            if self._started:
                import omni.replicator.core as rep

                self._started = False
                rep.orchestrator.stop()
                if render_update is not None:
                    for _ in range(8):
                        if rep.orchestrator.get_is_stopped():
                            break
                        render_update()

        def restore_settings():
            for path, value in self._previous_settings.items():
                if value is None:
                    self._settings.destroy_item(path)
                else:
                    self._settings.set(path, value)
            self._previous_settings.clear()

        cleanup_all(*(writer.detach for writer in reversed(writers)), stop, restore_settings)
