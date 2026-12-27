"""Decode UE's per-pixel backward motion vectors and test prior visibility."""
from dataclasses import dataclass

import numpy as np

from ...sensor import SensorFrame


MOTION_TEXTURE = "MoveAnyXMotion"
DEPTH_TEXTURE = "MoveAnyXMotionDepth"
FRAME_MODULUS = 1 << 20


def backward_pixel_flow(native: np.ndarray) -> np.ndarray:
    """Convert UE current-minus-previous NDC to previous-minus-current pixels."""
    height, width = native.shape[:2]
    return np.asarray(native[..., :2], dtype=np.float32) * np.array(
        (-width / 2, height / 2), dtype=np.float32)


def depth_valid(depth):
    return np.isfinite(depth) & (depth > 0) & (depth < 65500)


def visibility_masks(flow, current_depth, predicted_previous_depth, previous_depth):
    """Conservative visibility on the previous frame's rasterized depth surface.

    A subpixel footprint that crosses a depth discontinuity is left uncertain.
    Occlusion is established when every contributing previous depth is closer
    than the reprojected surface. A visible correspondence requires all of them
    to agree within the depth tolerance.
    """
    height, width = current_depth.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    finite = np.isfinite(flow).all(axis=-1)
    candidate = finite & depth_valid(current_depth) & depth_valid(predicted_previous_depth)
    safe_flow = np.where(finite[..., None], flow, 0)
    x = xx + safe_flow[..., 0]
    y = yy + safe_flow[..., 1]
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = x - x0, y - y0
    tolerance = np.maximum(0.02, 0.005 * predicted_previous_depth)

    agreement = np.ones((height, width), dtype=bool)
    all_occluding = np.ones_like(agreement)
    for sy, sx, weight in (
        (y0, x0, (1 - dx) * (1 - dy)),
        (y0, x1, dx * (1 - dy)),
        (y1, x0, (1 - dx) * dy),
        (y1, x1, dx * dy),
    ):
        contributes = weight > 0.02
        observed = previous_depth[sy, sx]
        known = depth_valid(observed)
        delta = observed - predicted_previous_depth
        agreement &= ~contributes | (known & (np.abs(delta) <= tolerance))
        all_occluding &= ~contributes | (known & (delta < -tolerance))
    valid = candidate & inside & agreement
    occluded = candidate & inside & all_occluding
    out_of_view = candidate & ~inside
    return valid, occluded, out_of_view


@dataclass
class MotionVectorHistory:
    frame_id: int | None = None
    previous_depth: np.ndarray | None = None
    cached: SensorFrame | None = None

    def decode(self, bundle, frame_id: int | None = None, *, copy: bool):
        depth_data = np.asarray(bundle["arrays"][DEPTH_TEXTURE], dtype=np.float32)
        if depth_data.ndim != 3 or depth_data.shape[-1] < 3:
            raise ValueError("UE motion depth must include view depth and render frame ID")
        signs_and_frame = depth_data[..., 1:3]
        if frame_id is None:
            if (not np.isfinite(signs_and_frame).all() or (signs_and_frame < 0).any()
                    or (signs_and_frame > 2047).any()
                    or not np.equal(signs_and_frame, np.round(signs_and_frame)).all()):
                raise RuntimeError("UE motion render-frame metadata is unavailable; allow shader warm-up")
            packed = signs_and_frame.astype(np.uint16)
            timestamp = packed >> 1
            center = timestamp[timestamp.shape[0] // 2, timestamp.shape[1] // 2]
            if not np.equal(timestamp, center).all():
                raise RuntimeError("UE motion render-frame metadata is inconsistent")
            frame_id = int(center[0]) + 1024 * int(center[1])
            if self.frame_id is not None:
                frame_id += (self.frame_id // FRAME_MODULUS) * FRAME_MODULUS
                if frame_id < self.frame_id - FRAME_MODULUS // 2:
                    frame_id += FRAME_MODULUS
        if self.frame_id is not None and frame_id < self.frame_id:
            raise ValueError("Motion-vector captures resolved out of order")
        if frame_id == self.frame_id:
            return self._copy(self.cached) if copy else self.cached

        native = np.asarray(bundle["arrays"][MOTION_TEXTURE], dtype=np.float32)
        depth = depth_data[..., 0]
        if native.ndim != 3 or native.shape[-1] < 3:
            raise ValueError("UE motion texture must contain velocity XY and previous depth")
        if depth.shape != native.shape[:2]:
            raise ValueError("UE motion and depth textures must have the same resolution")
        signs = np.where(signs_and_frame.astype(np.uint16) & 1, -1.0, 1.0).astype(np.float32)
        flow = backward_pixel_flow(native) * signs
        predicted_depth = native[..., 2]
        history_available = (
            self.previous_depth is not None and self.frame_id == frame_id - 1
            and self.previous_depth.shape == depth.shape
            and depth_valid(depth).any() and depth_valid(self.previous_depth).any()
        )
        history_available = bool(history_available)
        if history_available:
            valid, occluded, out_of_view = visibility_masks(
                flow, depth, predicted_depth, self.previous_depth)
        else:
            valid = np.zeros(depth.shape, dtype=bool)
            occluded = np.zeros_like(valid)
            out_of_view = np.zeros_like(valid)
        self.previous_depth = depth.copy()
        self.frame_id = frame_id
        arrays = {
                "optical_flow": {"data": flow, "fields": ("u_px", "v_px"),
                                 "method": "ue_motion_vectors", "direction": "current_to_previous",
                                 "frame_id": frame_id, "previous_frame_id": frame_id - 1},
                "optical_flow_valid": {"data": valid},
                "optical_flow_occluded": {"data": occluded},
                "optical_flow_out_of_view": {"data": out_of_view},
                "optical_flow_depth": {"data": depth.copy(), "units": "m"},
                "optical_flow_previous_depth": {"data": predicted_depth.copy(), "units": "m"},
        }
        if "data" in bundle["arrays"]:
            pixels = np.asarray(bundle["arrays"]["data"])
            arrays["rgb"] = {"data": np.ascontiguousarray(pixels[..., [2, 1, 0]])}
        self.cached = SensorFrame(
            arrays=arrays,
            metadata={"history_available": history_available, "frame_id": frame_id,
                      "previous_frame_id": frame_id - 1},
        )
        return self._copy(self.cached) if copy else self.cached

    @staticmethod
    def _copy(frame):
        return SensorFrame(
            arrays={channel: {key: value.copy() if isinstance(value, np.ndarray) else value
                              for key, value in array.items()}
                    for channel, array in frame.arrays.items()},
            metadata=dict(frame.metadata))
