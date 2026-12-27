"""Read and control MoveAnyX mesh and articulated HoiNav replay packages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from moveanyx.humanoid import HumanoidConfig
from moveanyx.backend.isaac.config import IsaacHumanoidConfig
from moveanyx.backend.isaac.handles import IsaacHoiNavReplayHandle
from moveanyx.replay.tracks import (
    ArticulatedHoiNavReplay, resolve_replay_track,
    is_legacy_g1_embodiment, normalize_replay_embodiment,
)


__all__ = ["IsaacHoiNavReplayMixin"]


# Compatibility for callers of the previous backend-local resolver.
_replay_track = resolve_replay_track


class IsaacHoiNavReplayMixin:
    @staticmethod
    def get_hoi_nav_replay_representation(actor: IsaacHoiNavReplayHandle) -> str:
        return actor.representation

    @property
    def hoi_nav_supports_object_relative_pose(self):
        return True

    @property
    def hoi_nav_supports_ground_push_pull(self):
        # Kinematic authored-pose tasks; real prop/support and pose readbacks
        # are checked by the shared pipeline. This does not enable dynamics.
        return True

    def prepare_hoi_nav_task_plan(self, plan, task_offsets_cm, *, fps, replay):
        _, representation = _replay_track(replay, plan.embodiment)
        if representation == "smplx_vertex_mesh":
            self.last_hoi_nav_task_adaptation = {"applied": False, "representation": "vertex_mesh"}
            return plan, task_offsets_cm
        from moveanyx.backend.isaac.replay.task_adaptation import continuous_object_plan
        plan, offsets, report = continuous_object_plan(plan, task_offsets_cm, fps=fps)
        self.last_hoi_nav_task_adaptation = report
        return plan, offsets

    def validate_hoi_nav_replay_sample(self, state, expected_poses, *,
            object_indices, roles, target_offset_cm, task_offset_cm,
            location_cm, yaw_degrees):
        """Validate actual object placement, root and joints against the task.

        The legacy procedural-mesh probes are not the articulated robot's FK,
        especially after custom-object IK. Never present them as live readback.
        """
        yaw = np.deg2rad(yaw_degrees)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        errors = []
        objects = {x["role"]: x for x in state["object_poses"]}
        for index in object_indices:
            role = roles[index]
            if role == "source_object" and role != state.get("contact_object_role"):
                continue
            wanted = np.asarray(location_cm) + R @ (
                expected_poses[index, :3] + target_offset_cm + task_offset_cm)
            actual = np.asarray(objects[role]["position_m"]) * (100., -100., 100.)
            errors.append(float(np.linalg.norm(actual - wanted)))
        # Existing runtime values are read back from the actual articulation.
        errors.append(float(state["g1_root_tracking_error_m"]) * 100.)
        if float(state.get("g1_joint_target_max_error_rad", 0.)) > 1e-5:
            raise RuntimeError("Isaac articulated joints differ from applied replay pose")
        return {"max_error_cm": max(errors),
                "hands": dict(state.get("kinematic_arm_adaptation", {}))}

    def get_hoi_nav_articulated_replay(self, replay: str | Path, embodiment: str) -> ArticulatedHoiNavReplay | None:
        path, representation = _replay_track(replay, embodiment)
        if representation == "smplx_vertex_mesh":
            return None
        return ArticulatedHoiNavReplay(path)

    def get_hoi_nav_replay_root_poses(self, replay: str | Path, embodiment: str) -> np.ndarray | None:
        articulation = self.get_hoi_nav_articulated_replay(replay, embodiment)
        return None if articulation is None else articulation.root_poses_ue_cm()

    def spawn_hoi_nav_replay(
        self, replay: str | Path, embodiment: str, *,
        object_physics: dict[str, Any] | None = None,
        humanoid_config: HumanoidConfig | None = None,
        lower_body_locomotion_animation_asset: str = "",
        lower_body_locomotion_target_animation_asset: str = "",
        foot_grounding_enabled: bool = True,
        foot_lock_enabled: bool = True,
    ) -> IsaacHoiNavReplayHandle:
        path, representation = _replay_track(replay, embodiment)
        if representation == "smplx_vertex_mesh":
            if lower_body_locomotion_animation_asset or lower_body_locomotion_target_animation_asset:
                raise NotImplementedError("SMPL-X mesh replay cannot use UE animation assets")
            if object_physics and object_physics.get("mode", "kinematic") != "kinematic":
                raise NotImplementedError("SMPL-X mesh replay currently supports kinematic objects")
            manifest_path = path
            root = path.parent
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("task_hand_pose_policy") == "ground_contact_position_v1":
                from moveanyx.contact.ground_contact import prepare_smplx_rig
                from moveanyx.hoi.pipeline import _smplx_model
                model=manifest.get("ground_contact_model") or _smplx_model(Path(manifest["source_object_mesh"]).parent)
                prepare_smplx_rig(manifest["ground_contact_source_replay"],model,root/"ground_contact_rig.npz")
                manifest["ground_contact_rig_file"]="ground_contact_rig.npz"
                manifest_path.write_text(json.dumps(manifest,separators=(",",":")),encoding="utf-8")
            result = self.client.request("spawn_hoi_nav_replay", {
                "replay": str(path), "embodiment": normalize_replay_embodiment(embodiment),
                "representation": representation,
            })
            return IsaacHoiNavReplayHandle(str(result["identifier"]), representation)
        if str(lower_body_locomotion_animation_asset).strip():
            raise NotImplementedError(
                "Isaac HoiNav cannot consume a UE AnimationSequence asset path; "
                "provide animation_assets['walk_forward'] in IsaacHumanoidConfig"
            )
        if str(lower_body_locomotion_target_animation_asset).strip():
            raise NotImplementedError(
                "Isaac HoiNav cannot consume a target UE AnimationSequence asset "
                "path; configure the TWIST2 reference clip in IsaacHumanoidConfig"
            )
        provider = IsaacHumanoidConfig.from_humanoid_config(
            humanoid_config or HumanoidConfig()
        )
        if representation == "g1_qpos_with_object_transforms" and not is_legacy_g1_embodiment(provider.robot):
            raise ValueError("Legacy G1 joint replay requires a G1 robot configuration")
        provider.validate()
        if representation == "named_articulation_with_object_transforms" and (
            humanoid_config is None or not provider.usd_path
            or provider.navigation_controller != "reference_replay"
        ):
            raise ValueError("Named articulation replay requires a configured USD and reference joint playback")
        result = self.client.request("spawn_hoi_nav_replay", {
            "replay": str(path),
            "object_physics": dict(object_physics or {"mode": "kinematic"}),
            "humanoid_config": provider.to_worker_payload(),
            "foot_grounding_enabled": bool(foot_grounding_enabled),
        })
        return IsaacHoiNavReplayHandle(str(result["identifier"]), representation)

    def set_hoi_nav_replay_frame(
        self, actor: IsaacHoiNavReplayHandle, frame: float, *,
        location_cm: tuple[float, float, float], yaw_degrees: float,
    ) -> dict[str, Any]:
        return self.client.request("set_hoi_nav_replay_frame", {
            "identifier": actor.identifier, "frame": float(frame),
            "location_cm": list(map(float, location_cm)), "yaw_degrees": float(yaw_degrees),
        })

    def set_hoi_nav_replay_blend(
        self, actor: IsaacHoiNavReplayHandle, frame_a: float, frame_b: float,
        blend_alpha: float, *, location_cm: tuple[float, float, float],
        yaw_degrees: float,
        route_location_cm: tuple[float, float, float] | None = None,
        lower_body_locomotion_time_seconds: float = 0.0,
        lower_body_locomotion_blend_alpha: float = 0.0,
        embodiment: str = "g1",
        delta_seconds: float = 1.0 / 30.0,
        foot_grounding_enabled: bool = True,
    ) -> dict[str, Any]:
        if float(delta_seconds) <= 0.0:
            raise ValueError("delta_seconds must be positive")
        if (
            abs(float(lower_body_locomotion_time_seconds)) > 1.0e-9
            or abs(float(lower_body_locomotion_blend_alpha)) > 1.0e-9
        ):
            raise NotImplementedError(
                "Isaac HoiNav lower-body locomotion uses the configured TWIST2 "
                "reference clip, not a UE AnimationSequence blend"
            )
        payload = {
            "identifier": actor.identifier,
            "frame_a": float(frame_a), "frame_b": float(frame_b),
            "blend_alpha": float(blend_alpha),
            "foot_grounding_enabled": bool(foot_grounding_enabled),
            "location_cm": list(map(float, location_cm)), "yaw_degrees": float(yaw_degrees),
        }
        if route_location_cm is not None:
            payload["route_location_cm"] = list(map(float, route_location_cm))
        return self.client.request("set_hoi_nav_replay_blend", payload)

    def set_hoi_nav_replay_task_offset(self, actor, offset_cm):
        return self._set_replay_offset(actor, "task", offset_cm)

    def set_hoi_nav_replay_root_offset(self, actor, embodiment, offset_cm):
        return self._set_replay_offset(actor, "root", offset_cm)

    def _set_replay_offset(self, actor, kind, offset_cm):
        offset = np.asarray(offset_cm, dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("replay offset must contain three finite centimetres")
        return self.client.request("set_hoi_nav_replay_offset", {
            "identifier": actor.identifier, "kind": kind,
            "offset_cm": offset.tolist(),
        })

    def set_hoi_nav_humanoid_appearance(self, actor, appearance):
        from moveanyx.human_appearance import HumanAppearance
        if not isinstance(appearance, HumanAppearance):
            raise TypeError("appearance must be HumanAppearance")
        if actor.representation != "smplx_vertex_mesh":
            raise ValueError("Human skin/clothing appearance requires a vertex mesh with a matching surface layout")
        return self.client.request("set_hoi_nav_humanoid_appearance", {
            "identifier": actor.identifier, "appearance": appearance.to_payload(),
            "material_cache": str(self.config.resolved_log_dir / "human_materials")})

    def set_hoi_nav_object_appearance(self, actor, appearance, *, role="target_object"):
        from moveanyx.appearance import ObjectAppearance
        if not isinstance(appearance, ObjectAppearance):
            raise TypeError("appearance must be ObjectAppearance")
        return self.client.request("set_hoi_nav_object_appearance", {
            "identifier": actor.identifier, "role": str(role),
            "appearance": appearance.to_payload(),
        })

    def destroy_hoi_nav_replay(self, actor: IsaacHoiNavReplayHandle) -> None:
        self.client.request("destroy_hoi_nav_replay", {"identifier": actor.identifier})

    def attach_hoi_nav_replay_sensor(
        self, actor: IsaacHoiNavReplayHandle, sensor: Any, *, embodiment: str,
        view: str, pose: Any,
    ) -> None:
        sensor_handle = self._get_sensor_handle(sensor)
        self.client.request("attach_hoi_nav_replay_sensor", {
            "identifier": actor.identifier, "sensor": sensor_handle.identifier,
            "embodiment": str(embodiment), "view": str(view),
            "pose": {
                "location_cm": [pose.x, pose.y, pose.z],
                "rotation_degrees": [pose.pitch, pose.yaw, pose.roll],
            },
        })
