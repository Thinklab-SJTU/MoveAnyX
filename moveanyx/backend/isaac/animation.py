"""Articulation qpos clips and deterministic animation scheduling for Isaac Sim."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, floor, sin
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ...motion.articulation import ArticulationClip, RootMotionPose


class AnimationScheduler:
    """Engine-independent state machine matching ``AnimationRequest`` semantics."""

    IMPLEMENTATION_VERSION = "isaac_articulation_queue_v3_continuous_root"

    def __init__(
        self, animation_assets: Mapping[str, str | Path], *,
        robot_name: str = "",
    ):
        self._paths = {str(name): Path(path).expanduser().resolve()
                       for name, path in animation_assets.items()}
        self._clips: dict[str, ArticulationClip] = {}
        self._robot_name = str(robot_name)
        self._queue: list[dict[str, Any]] = []
        self._index = -1
        self._state = "Idle"
        self._error = ""
        self._position = 0.0
        self._elapsed = 0.0
        self._wait_remaining = 0.0
        self._repeats_remaining = 0
        self._effective_rate = 1.0
        self._reverse_hold_remaining = 0.0
        self._reversing = False
        self._root_cycle_index = 0
        self._root_start_position = 0.0

    def _clip(self, action: str) -> ArticulationClip:
        if action not in self._paths:
            raise KeyError(f"unknown Isaac animation action: {action}")
        if action not in self._clips:
            self._clips[action] = ArticulationClip.load(self._paths[action])
        return self._clips[action]

    @property
    def reference_dof_names(self) -> tuple[str, ...]:
        """Return the common source joint order used by every configured clip."""
        orders = [self._clip(action).dof_names for action in self._paths]
        if not orders:
            return ()
        if any(order != orders[0] for order in orders[1:]):
            raise ValueError("all animation assets for one humanoid need one DoF order")
        return orders[0]

    @staticmethod
    def _normalize_request(value: Mapping[str, Any]) -> dict[str, Any]:
        request = {
            "action": str(value.get("action", "")),
            "count": int(value.get("count", 1)),
            "wait_seconds": value.get("wait_seconds"),
            "end_after_seconds": value.get("end_after_seconds"),
            "pause_after_seconds": value.get("pause_after_seconds"),
            "start_position_seconds": value.get("start_position_seconds"),
            "play_rate": float(value.get("play_rate", 1.0)),
            "reverse_at_position_seconds": value.get("reverse_at_position_seconds"),
            "hold_before_reverse_seconds": float(value.get("hold_before_reverse_seconds", 0.0)),
            "final_pause_position_seconds": value.get("final_pause_position_seconds"),
            "root_motion_mode": str(value.get("root_motion_mode", "continue_root")),
        }
        if not request["action"]:
            raise ValueError("animation action cannot be empty")
        if request["count"] == 0 or request["count"] < -1:
            raise ValueError("animation count must be -1 or positive")
        for key in ("wait_seconds", "end_after_seconds"):
            if request[key] is not None and float(request[key]) < 0.0:
                raise ValueError(f"animation {key} cannot be negative")
        if request["pause_after_seconds"] is not None and float(request["pause_after_seconds"]) <= 0.0:
            raise ValueError("animation pause_after_seconds must be positive")
        if not np.isfinite(request["play_rate"]) or abs(request["play_rate"]) <= 1e-8:
            raise ValueError("animation play_rate must be finite and non-zero")
        if request["root_motion_mode"] not in {"continue_root", "force_origin", "freeze_root"}:
            raise ValueError("invalid animation root_motion_mode")
        return request

    def schedule(self, requests: list[Mapping[str, Any]]) -> dict[str, Any]:
        normalized = [self._normalize_request(item) for item in requests]
        for item in normalized:
            self._clip(item["action"])
        self._queue = normalized
        self._index = -1
        self._state = "Idle"
        self._error = ""
        if not self._queue:
            return self.status()
        self._advance_action()
        return self.status()

    def play(self, action: str, *, loop: bool = False) -> dict[str, Any]:
        return self.schedule([{"action": action, "count": -1 if loop else 1}])

    def stop(self) -> dict[str, Any]:
        self._state = "Stopped"
        self._wait_remaining = 0.0
        self._reverse_hold_remaining = 0.0
        return self.status()

    def _advance_action(self) -> None:
        self._index += 1
        if self._index >= len(self._queue):
            self._state = "Completed"
            self._wait_remaining = 0.0
            self._repeats_remaining = 0
            return
        request = self._queue[self._index]
        clip = self._clip(request["action"])
        self._wait_remaining = float(request["wait_seconds"] or 0.0)
        self._elapsed = 0.0
        self._repeats_remaining = int(request["count"])
        self._effective_rate = float(request["play_rate"])
        self._reversing = False
        self._reverse_hold_remaining = 0.0
        start = request["start_position_seconds"]
        self._position = float(
            start if start is not None else (0.0 if self._effective_rate > 0.0 else clip.duration_seconds)
        )
        self._position = float(np.clip(self._position, 0.0, clip.duration_seconds))
        self._root_cycle_index = 0
        self._root_start_position = self._position
        self._state = "Waiting" if self._wait_remaining > 1e-8 else "Playing"

    def tick(self, delta_seconds: float) -> np.ndarray | None:
        if delta_seconds <= 0.0 or not np.isfinite(delta_seconds):
            raise ValueError("animation tick delta must be finite and positive")
        if self._state in {"Idle", "Stopped", "Completed", "Failed"}:
            return None
        remaining = float(delta_seconds)
        if self._state == "Waiting":
            consumed = min(remaining, self._wait_remaining)
            self._wait_remaining -= consumed
            remaining -= consumed
            if self._wait_remaining <= 1e-8:
                self._wait_remaining = 0.0
                self._state = "Playing"
        if self._state == "Paused" and self._reverse_hold_remaining > 0.0:
            consumed = min(remaining, self._reverse_hold_remaining)
            self._reverse_hold_remaining -= consumed
            remaining -= consumed
            if self._reverse_hold_remaining <= 1e-8:
                self._reverse_hold_remaining = 0.0
                self._state = "Playing"
                self._effective_rate = -abs(self._effective_rate)
                self._reversing = True
        if self._state == "Playing" and remaining > 0.0:
            self._tick_playing(remaining)
        return self.current_sample()

    def _tick_playing(self, delta_seconds: float) -> None:
        request = self._queue[self._index]
        clip = self._clip(request["action"])
        self._elapsed += delta_seconds
        pause_after = request["pause_after_seconds"]
        end_after = request["end_after_seconds"]
        previous = self._position
        self._position += delta_seconds * self._effective_rate

        reverse_at = request["reverse_at_position_seconds"]
        if (reverse_at is not None and not self._reversing
                and previous <= float(reverse_at) <= self._position):
            self._position = float(reverse_at)
            self._reverse_hold_remaining = float(request["hold_before_reverse_seconds"])
            if self._reverse_hold_remaining > 1e-8:
                self._state = "Paused"
            else:
                self._effective_rate = -abs(self._effective_rate)
                self._reversing = True
            return
        final_pause = request["final_pause_position_seconds"]
        if (self._reversing and final_pause is not None
                and self._position <= float(final_pause)):
            self._position = float(final_pause)
            self._state = "Paused"
            return
        if pause_after is not None and self._elapsed >= float(pause_after):
            self._position = float(np.clip(self._position, 0.0, clip.duration_seconds))
            self._state = "Paused"
            return
        if end_after is not None:
            duration = clip.duration_seconds
            if duration > 0.0:
                self._root_cycle_index += int(floor(self._position / duration))
                self._position %= duration
            if self._elapsed >= float(end_after):
                self._advance_action()
            return
        reached_boundary = (
            self._position >= clip.duration_seconds if self._effective_rate > 0.0
            else self._position <= 0.0
        )
        if not reached_boundary:
            return
        if self._repeats_remaining == -1 or self._repeats_remaining > 1:
            if self._repeats_remaining > 1:
                self._repeats_remaining -= 1
            if self._effective_rate > 0.0:
                self._root_cycle_index += 1
                self._position %= clip.duration_seconds
            else:
                self._root_cycle_index -= 1
                self._position %= clip.duration_seconds
                if self._position <= 1e-12:
                    self._position = clip.duration_seconds
        else:
            self._advance_action()

    def current_sample(self) -> np.ndarray | None:
        if not self._queue or self._index < 0 or self._index >= len(self._queue):
            return None
        return self._clip(self._queue[self._index]["action"]).sample(self._position)

    def current_root_motion(self) -> RootMotionPose | None:
        if not self._queue or self._index < 0 or self._index >= len(self._queue):
            return None
        clip = self._clip(self._queue[self._index]["action"])
        return clip.root_motion_pose(
            self._position, cycle_index=self._root_cycle_index,
            start_seconds=self._root_start_position,
        )

    def current_playback_root_orientation(self, anchor_yaw_radians: float) -> np.ndarray | None:
        clip = self.current_clip
        if clip is None:
            return None
        return clip.playback_root_orientation(
            self._position, anchor_yaw_radians=anchor_yaw_radians,
            start_seconds=self._root_start_position,
            cycle_index=self._root_cycle_index,
        )

    @property
    def current_request(self) -> Mapping[str, Any] | None:
        if not self._queue or self._index < 0 or self._index >= len(self._queue):
            return None
        return self._queue[self._index]

    @property
    def current_clip(self) -> ArticulationClip | None:
        request = self.current_request
        return None if request is None else self._clip(str(request["action"]))

    def status(self) -> dict[str, Any]:
        request = (
            self._queue[self._index]
            if self._queue and 0 <= self._index < len(self._queue) else None
        )
        action = str(request["action"]) if request else ""
        clip_path = str(self._paths.get(action, "")) if action else ""
        return {
            "state": self._state,
            "action": action,
            "error": self._error,
            "queue_index": self._index,
            "queue_length": len(self._queue),
            "repeats_remaining": self._repeats_remaining,
            "playback_position_seconds": self._position,
            "wait_remaining_seconds": self._wait_remaining,
            "action_elapsed_seconds": self._elapsed,
            "mesh_asset": self._robot_name,
            "mesh_skeleton": self._robot_name,
            "sequence_skeleton": clip_path,
            "mesh_identity_preserved": True,
            "implementation_version": self.IMPLEMENTATION_VERSION,
            "root_motion_cycle_index": self._root_cycle_index,
            "effective_root_motion_mode": (
                str(request["root_motion_mode"]) if request else ""
            ),
        }
