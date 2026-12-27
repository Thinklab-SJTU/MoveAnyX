"""Read synchronized native RTX annotations from the SDK camera's render product."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


class InstanceIds:
    """Map transient renderer IDs to numeric IDs bound to USD prim paths."""

    def __init__(self) -> None:
        self._by_path: dict[str, int] = {}

    def remap(self, native: np.ndarray, labels: Mapping[int | str, str]) -> tuple[np.ndarray, dict[str, str]]:
        native_ids, inverse = np.unique(native, return_inverse=True)
        stable_ids = np.zeros(native_ids.size, dtype=np.uint32)
        paths = {}
        for i, native_id in enumerate(native_ids):
            # Replicator can preserve integer keys or stringify legacy IDs.
            path = labels.get(int(native_id), labels.get(str(native_id), ""))
            if not isinstance(path, str) or not path.startswith("/"):
                continue
            stable_id = self._by_path.setdefault(path, len(self._by_path) + 1)
            stable_ids[i] = stable_id
            paths[str(stable_id)] = path
        return stable_ids[inverse.reshape(native.shape)], paths


def visibility_masks(
    flow: np.ndarray,
    depth: np.ndarray,
    instances: np.ndarray,
    previous_depth: np.ndarray,
    previous_instances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check the warped footprint against the previous instance/depth images.

    A footprint spanning different IDs, with invalid depth, or whose surface
    is unlabelled is unknown. A single USD prim can self-occlude, so an ID
    agreement alone does not attest visibility of the exact surface point.
    """
    height, width = depth.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    finite = np.isfinite(flow).all(axis=-1)
    candidate = finite & np.isfinite(depth) & (depth > 0) & (instances != 0)
    safe_flow = np.where(finite[..., None], flow, 0)
    x = xx + safe_flow[..., 0]
    y = yy + safe_flow[..., 1]
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = x - x0, y - y0
    same_instance = np.ones_like(candidate)
    other_instance = np.ones_like(candidate)
    for sy, sx, weight in (
        (y0, x0, (1 - dx) * (1 - dy)),
        (y0, x1, dx * (1 - dy)),
        (y1, x0, (1 - dx) * dy),
        (y1, x1, dx * dy),
    ):
        contributes = weight > 0.02
        observed = previous_depth[sy, sx]
        observed_instance = previous_instances[sy, sx]
        known = np.isfinite(observed) & (observed > 0) & (observed_instance != 0)
        matched = observed_instance == instances
        same_instance &= ~contributes | (known & matched)
        other_instance &= ~contributes | (known & ~matched)
    return candidate & inside & same_instance, candidate & inside & other_instance, candidate & ~inside


class CameraChannels:
    def __init__(self, camera: Any, channels: tuple[str, ...], instance_ids: InstanceIds):
        requested = set(channels)
        self.native_flow = "optical_flow" in requested
        if self.native_flow or "vertex" in requested:
            requested.update(("depth", "instance"))
        self.camera = camera
        self.channels = requested
        self.instance_ids = instance_ids
        self._render_path = None
        self._annotators: dict[str, Any] = {}
        self._history = None
        self._flow_result = None

    def attach(self) -> None:
        import omni.replicator.core as rep

        render_path = self.camera.get_render_product_path()
        if not render_path:
            raise RuntimeError("Initialize the Isaac camera before attaching annotators")
        if render_path == self._render_path:
            return
        self.detach()
        self._render_path = render_path
        if "depth" in self.channels:
            self.camera.add_distance_to_image_plane_to_frame()
        for channel, name, params in (
            ("normal", "normals", {}),
            ("instance", "instance_id_segmentation_fast", {"colorize": False}),
            ("optical_flow", "motion_vectors", {}),
        ):
            if channel in self.channels:
                try:
                    annotator = rep.AnnotatorRegistry.get_annotator(name, init_params=params, device="cpu")
                except rep.annotators.AnnotatorRegistryError:
                    if channel != "instance":
                        raise
                    annotator = rep.AnnotatorRegistry.get_annotator(
                        "instance_id_segmentation", init_params=params, device="cpu",
                    )
                annotator.attach([render_path])
                self._annotators[channel] = annotator

    def detach(self) -> None:
        for annotator in self._annotators.values():
            annotator.detach([self._render_path])
        self._annotators.clear()
        self._render_path = None
        self.reset_history()

    def reset_history(self) -> None:
        self._history = None
        self._flow_result = None

    def read_raw(self) -> dict[str, Any] | None:
        """Return only when every buffer has been produced at the camera resolution."""
        width, height = self.camera.get_resolution()
        image_shape = (height, width)
        raw = {}
        for channel in ("rgb", "depth"):
            if channel in self.channels:
                value = self.camera.get_rgb() if channel == "rgb" else self.camera.get_depth()
                if value is None or value.shape[:2] != image_shape:
                    return None
                raw[channel] = value
        for channel, annotator in self._annotators.items():
            value = annotator.get_data()
            if channel == "instance":
                if not isinstance(value, dict) or "idToLabels" not in value.get("info", {}):
                    return None
                raw["instance_labels"] = value["info"]["idToLabels"]
                value = value.get("data")
            if value is None or value.shape[:2] != image_shape:
                return None
            raw[channel] = value
        return raw

    def process(
        self,
        raw: dict[str, Any],
        *,
        frame: int,
        render_group: int,
        history_aligned: bool = True,
        native_to_backward_px: tuple[float, float] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        arrays = {channel: raw[channel] for channel in ("rgb", "depth") if channel in raw}
        metadata = {}
        if "normal" in raw:
            arrays["normal"] = np.asarray(raw["normal"][..., :3], dtype=np.float32)
            metadata["normal_space"] = "isaac_stage_xyz"
        if "instance" in raw:
            instances = raw["instance"].reshape(raw["instance"].shape[:2])
            arrays["instance"], metadata["instance_id_to_prim_path"] = self.instance_ids.remap(
                instances, raw["instance_labels"],
            )
        if self.native_flow:
            flow_arrays, flow_metadata = self._process_flow(
                raw["optical_flow"], arrays["depth"].reshape(arrays["instance"].shape),
                arrays["instance"], frame, render_group, history_aligned, native_to_backward_px,
            )
            arrays.update(flow_arrays)
            metadata.update(flow_metadata)
        return arrays, metadata

    def _process_flow(
        self, native, depth, instances, frame, render_group, history_aligned, native_to_backward_px,
    ):
        if self._history is not None and self._history[1] == render_group:
            return self._flow_result
        previous_frame = None
        previous_group = None
        native_xy = np.asarray(native[..., :2], dtype=np.float32).copy()
        flow = np.full_like(native_xy, np.nan)
        valid = np.zeros_like(instances, dtype=bool)
        occluded = np.zeros_like(valid)
        out_of_view = np.zeros_like(valid)
        if self._history is not None:
            candidate_frame, candidate_group, previous_depth, previous_instances = self._history
            if (history_aligned and native_to_backward_px is not None
                    and render_group == candidate_group + 1 and frame >= candidate_frame):
                previous_frame, previous_group = candidate_frame, candidate_group
                flow = native_xy * np.asarray(native_to_backward_px, dtype=np.float32)
                # RTX can return (-1, -1) for an invalid correspondence. Its
                # reason is ambiguous, so leave every visibility mask unset.
                flow[np.all(native_xy == -1.0, axis=-1)] = np.nan
                valid, occluded, out_of_view = visibility_masks(
                    flow, depth, instances, previous_depth, previous_instances,
                )
        self._history = frame, render_group, depth.copy(), instances
        status = "available" if previous_group is not None else "missing_aligned_render_history"
        if native_to_backward_px is None:
            status = "native_pixel_convention_unverified"
        self._flow_result = (
            {"optical_flow": flow, "optical_flow_native": native_xy, "optical_flow_valid": valid,
             "optical_flow_occluded": occluded, "optical_flow_out_of_view": out_of_view},
            {"optical_flow_method": "isaac_rtx_motion_vectors", "optical_flow_units": "px",
             "optical_flow_direction": "current_to_previous", "history_available": previous_group is not None,
             "previous_frame_id": previous_frame, "previous_render_group": previous_group,
             "optical_flow_status": status, "optical_flow_native_source": "Replicator TargetMotionSD XY (unscaled)",
             "optical_flow_native_invalid_xy": [-1.0, -1.0],
             "optical_flow_visibility": "warped_instance_id_and_finite_depth; self-occlusion unresolved"},
        )
        return self._flow_result
