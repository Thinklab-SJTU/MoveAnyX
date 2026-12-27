"""High-level default HiPHI retarget and HoiNav execution API.

The public request describes an action, embodiment, and route. Dataset fitting,
contact retargeting, replay export, and backend playback remain implementation
details owned by MoveAnyX.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence
from uuid import uuid4

from moveanyx.interactions.constraints import HoiContactStrategy
from moveanyx.replay.tracks import (
    PairedSkeletalTracks, normalize_replay_embodiment, paired_replay_track,
    paired_articulation_manifests,
    paired_replay_embodiments, paired_track_uses_legacy_adapter, pelvis_reference_poses, replay_object_indices,
)
from moveanyx.hoi.planning.plan import (
    HoiNavEmbodiment,
    HoiNavReplayPlan,
    _rotate_xy,
    _placed_replay_reference,
    _rotate_xy_frames,
    _object_geometry_centres_cm,
    _validated_route_points,
    _sample_polyline,
    _polyline_yaw,
    _route_progress_from_roots,
    _sample_frames,
    _public_object_poses_from_state,
    _sample_poses,
    _blend_frames,
    _skeletal_reference_sample,
    _blend_pose_sample,
    _blend_pose_frames,
    _support_ground_offset_cm,
    _phase_schedule,
    _root_route_metrics,
    plan_hiphi_hoi_nav,
)

import numpy as np
from moveanyx.hoi.planning.validation import (
    _grasp_closure_metrics,
    _object_trace_metrics,
    ankle_motion_metrics,
    backend_authored_pose_metrics,
)
from scipy.spatial.transform import Rotation
from moveanyx.hoi.planning.stance import (
    native_interaction_route,
    solve_arm_standoff,
    authored_object_motion_window,
)
from moveanyx.hoi.planning.validation import (
    authored_upper_body_metrics,
    authored_hand_pose_metrics,
    grounded_palm_patch_metrics,
    grounded_hand_surface_metrics,
    source_hand_pose_metrics,
    calibrated_camera_pose,
    body_follow_mount_pose,
    rigid_carry_metrics,
    object_endpoint_metrics,
    full_grasp_metrics,
    hand_contact_verdict,
    grounded_object_metrics,
)
from moveanyx.sensor import SensorPose
from moveanyx.humanoid import HumanoidConfig
from moveanyx.appearance import ObjectAppearance
from moveanyx.human_appearance import HumanAppearance

from moveanyx.retarget.hiphi.hiphi_pipeline import (
    HiphiRetargetConfig,
    HiphiRetargetExecutor,
)
from moveanyx.hoi.model import HoiNavMotionPlan, split_hoi_nav_motion


@dataclass(frozen=True)
class HiphiAction:
    """A HiPHI action supplied as a motion package or an existing replay.

    ``sample`` is the normal public entry point. MoveAnyX reads the
    package metadata, resolves its object mesh, selects one complete
    interaction cycle (lift/carry/place or engage/move/settle), and derives the
    retarget time range. Each source conversion gets a new output directory.
    An explicit cache_dir is an empty destination name, never a lookup key.
    The replay-only form binds a prepared track for playback within a run.
    """

    replay: str | Path | None = None
    sample: str | Path | None = None
    object_mesh: str | Path | None = None
    smplx_model: str | Path | None = None
    cache_dir: str | Path | None = None
    start_seconds: float | None = None
    seconds: float | None = None
    source_fps: float = 15.0
    cycle: int | None = None
    fit_iterations: int = 120
    resume_fit: str | Path | None = None
    executor: HiphiRetargetExecutor | None = None
    source_plan: HoiNavMotionPlan | None = field(default=None, repr=False)

    @classmethod
    def from_source(
        cls, sample: str | Path, *, cache_dir: str | Path | None = None,
        executor: HiphiRetargetExecutor | None = None,
    ) -> "HiphiAction":
        """Create the default new-retarget action from one HiPHI package."""
        return cls(sample=sample, cache_dir=cache_dir, executor=executor)

    def retarget_config(self) -> HiphiRetargetConfig:
        """Resolve dataset resources and an automatic complete action range."""
        if self.sample is None:
            raise ValueError("HiphiAction.from_source needs a HiPHI motion package")
        if self.resume_fit is not None or self.replay is not None:
            raise ValueError("HOI Nav source conversion requires a fresh fit and no supplied replay")
        sample = _motion_directory(Path(self.sample))
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        mesh = (
            Path(self.object_mesh).expanduser().resolve()
            if self.object_mesh is not None else _object_mesh(sample, metadata)
        )
        model = (
            Path(self.smplx_model).expanduser().resolve()
            if self.smplx_model is not None else _smplx_model(sample)
        )
        if (self.start_seconds is None) != (self.seconds is None):
            raise ValueError("start_seconds and seconds must be supplied together")
        if self.start_seconds is None:
            plan = self._source_plan(sample)
            start_seconds = plan.start.start / plan.start.fps
            seconds = (plan.end.end - plan.start.start) / plan.start.fps
            segment = (
                f"cycle_{plan.cycle}_{plan.start.start}_{plan.end.end}"
            )
        else:
            if self.source_plan is not None:
                raise ValueError("Use either the selected source phases or a custom time range")
            start_seconds = float(self.start_seconds)
            seconds = float(self.seconds)
            segment = f"seconds_{start_seconds:g}_{seconds:g}"
        cache = (
            Path(self.cache_dir).expanduser().resolve()
            if self.cache_dir is not None else
            Path(__file__).resolve().parents[2] / "output" / "hoi_nav"
            / uuid4().hex / f"{sample.name}_{segment}_conversion"
        )
        return HiphiRetargetConfig(
            sample=sample, mesh=mesh, model=model, output=cache,
            start_seconds=start_seconds, seconds=seconds, stage="convert",
            iterations=int(self.fit_iterations),
            resume_fit=None,
        )

    def _source_plan(self, sample: Path) -> HoiNavMotionPlan:
        plan = self.source_plan
        if plan is None:
            return split_hoi_nav_motion(sample, fps=float(self.source_fps), cycle=self.cycle)
        if Path(plan.motion_path).resolve() != sample or (self.cycle is not None and self.cycle != plan.cycle):
            raise ValueError("Selected phases belong to a different source action")
        return plan

    def resolve_replay(self) -> Path:
        if self.replay is not None:
            if self.sample is not None or self.resume_fit is not None:
                raise ValueError("Cannot mix a source request with a supplied replay or previous fit")
            replay = Path(self.replay).expanduser().resolve()
            if replay.is_file():
                replay = replay.parent
            _validate_replay(replay)
            return replay
        pipeline_config = self.retarget_config()
        cache = pipeline_config.output
        if cache.exists() or cache.is_symlink():
            raise FileExistsError(f"HOI Nav requires a fresh output directory, already exists: {cache}")
        executor = self.executor or HiphiRetargetExecutor.from_environment()
        if isinstance(executor, HiphiRetargetExecutor):
            from moveanyx.hoi.source import run_task_source
            result = run_task_source(pipeline_config, executor)
        else:
            # A caller-provided executor still owns its explicit source contract.
            result = executor.run(pipeline_config)
        if Path(result.contact_replay).resolve() != (cache / "contact").resolve():
            raise ValueError("HOI Nav solver returned a replay outside the current run")
        conversion = json.loads((cache / "conversion.json").read_text(encoding="utf-8"))
        if "fit_reused" in conversion or not conversion.get("conversion_passed"):
            raise ValueError("HOI Nav needs a successful conversion with a newly fitted source")
        from moveanyx.retarget.hiphi.hiphi_cache_identity import validate_cached_action
        validate_cached_action(conversion, pipeline_config)
        _validate_replay(result.contact_replay)
        return self._replay_with_phases(result.contact_replay)

    def _replay_with_phases(self, replay: Path) -> Path:
        """Resolve phases without mutating the fitted source replay."""
        if self.sample is None or self.start_seconds is not None:
            return replay
        plan = self._source_plan(_motion_directory(Path(self.sample)))
        manifest_path = replay / "g1_replay.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        replay_fps = float(manifest["fps"])
        origin = plan.start.start
        to_replay = lambda frame: int(round((frame - origin) * replay_fps / plan.start.fps))
        phases = {
            "cycle": int(plan.cycle),
            "lift": [0, to_replay(plan.start.end)],
            "carry": [to_replay(plan.loop.start), to_replay(plan.loop.end)],
            "place": [to_replay(plan.end.start), int(manifest["frames"])],
            "reference_speed_cm_s": float(plan.reference_speed_cm_per_second),
            "reference_distance_cm": float(plan.reference_distance_cm),
        }
        if getattr(plan.loop,'source_grasp_reference_frame',-1)>=0:
            phases['grasp_reference_frame']=to_replay(plan.loop.source_grasp_reference_frame)
            phases['source_endpoint_semantics']='observed static prop; may already be held, not fabricated pickup/place'
        metadata = json.loads((_motion_directory(Path(self.sample))/"metadata.json").read_text(encoding="utf-8"))
        interaction_type = {"Cause_motion-push":"push", "Cause_motion-pull":"pull", "Bringing-take":"take", "Cause_motion-drag":"drag", "Cause_motion-shove":"shove"}.get(metadata.get("frame_lu"), "carry")
        phases["interaction_type"] = interaction_type
        phases["phase_names"] = (["engage", "move", "settle"]
                                 if interaction_type in {"push", "pull", "drag", "shove"} else ["lift", "carry", "place"])
        if not (phases["lift"][1] == phases["carry"][0]
                and phases["carry"][1] == phases["place"][0]
                and 0 < phases["carry"][0] < phases["carry"][1] < manifest["frames"]):
            raise RuntimeError(f"invalid HoiNav replay phase mapping: {phases}")
        if manifest.get("hoi_nav_phases") == phases:
            return replay
        from moveanyx.retarget.hiphi.hiphi_cache_identity import replay_variant

        manifest["hoi_nav_phases"] = phases
        variant = replay_variant(replay, manifest)
        _validate_replay(variant)
        return variant


def _motion_directory(path: Path) -> Path:
    sample = path.expanduser().resolve()
    if sample.is_file() and sample.name.lower() == "motion_actor.bvh":
        sample = sample.parent
    for required in ("metadata.json", "motion_actor.bvh"):
        if not (sample / required).is_file():
            raise FileNotFoundError(sample / required)
    return sample


def _object_mesh(sample: Path, metadata: Mapping[str, Any]) -> Path:
    objects = metadata.get("objects", ())
    if len(objects) != 1:
        raise ValueError(
            f"automatic HiPHI retarget expects one interaction object; found {len(objects)}"
        )
    relative = Path(objects[0]["mesh_path"])
    for parent in (sample, *sample.parents):
        candidate = (parent / relative).resolve()
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"HiPHI object mesh {relative} was not found above {sample}"
    )


def _smplx_model(sample: Path) -> Path:
    candidates = []
    configured = os.environ.get("MOVEANYX_SMPLX_MODEL")
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        parent / "SMPLX_NEUTRAL_2020.npz" for parent in (sample, *sample.parents)
    )
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        "SMPLX_NEUTRAL_2020.npz was not found beside the HiPHI dataset; "
        "set MOVEANYX_SMPLX_MODEL"
    )


@dataclass(frozen=True)
class HoiNavObjectPhysics:
    """Domain-level physical execution settings for the manipulated object.

    ``kinematic`` preserves the historical exact replay. ``dynamic_pd`` makes
    the object a gravity-enabled PhysX rigid body and treats the HiPHI object
    track as a compliant pose reference. ``dynamic_contact`` removes that
    reference drive and lets gravity plus hand contact determine the result.
    ``dynamic_grasp`` additionally creates a finite-strength physical grasp
    joint, but only after bilateral hand contact has been observed.  No dynamic
    mode may teleport the object after its initial placement.
    """

    mode: str = "kinematic"
    mass_kg: float = 6.0
    position_stiffness_n_m: float = 900.0
    position_damping_n_s_m: float = 90.0
    rotation_stiffness_nm_rad: float = 120.0
    rotation_damping_nm_s_rad: float = 12.0
    max_force_n: float = 900.0
    max_torque_nm: float = 120.0
    max_tracking_error_cm: float = 35.0
    collide_with_humanoid: bool = False
    hand_collision_only: bool = True
    grasp_contact_tolerance_cm: float = 4.0
    grasp_min_bilateral_frames: int = 2
    grasp_break_force_n: float = 10000.0
    grasp_break_torque_nm: float = 2000.0
    grasp_secondary_hand_enabled: bool = True
    grasp_secondary_mode: str = "fixed"
    grasp_secondary_break_force_n: float = 1200.0
    grasp_secondary_break_torque_nm: float = 150.0
    grasp_secondary_linear_limit_cm: float = 4.0
    grasp_secondary_angular_limit_degrees: float = 25.0
    grasp_secondary_linear_stiffness_n_m: float = 2000.0
    grasp_secondary_linear_damping_n_s_m: float = 120.0
    grasp_secondary_angular_stiffness_nm_deg: float = 2.0
    grasp_secondary_angular_damping_nm_s_deg: float = 0.2
    grasp_secondary_max_force_n: float = 300.0
    grasp_secondary_max_torque_nm: float = 50.0

    def validate(self) -> None:
        if self.mode not in {
            "kinematic", "dynamic_pd", "dynamic_contact", "dynamic_grasp",
        }:
            raise ValueError(
                "object physics mode must be kinematic, dynamic_pd, "
                "dynamic_contact, or dynamic_grasp"
            )
        for label, value in (
            ("mass_kg", self.mass_kg),
            ("position_stiffness_n_m", self.position_stiffness_n_m),
            ("position_damping_n_s_m", self.position_damping_n_s_m),
            ("rotation_stiffness_nm_rad", self.rotation_stiffness_nm_rad),
            ("rotation_damping_nm_s_rad", self.rotation_damping_nm_s_rad),
            ("max_force_n", self.max_force_n),
            ("max_torque_nm", self.max_torque_nm),
            ("max_tracking_error_cm", self.max_tracking_error_cm),
            ("grasp_contact_tolerance_cm", self.grasp_contact_tolerance_cm),
            ("grasp_break_force_n", self.grasp_break_force_n),
            ("grasp_break_torque_nm", self.grasp_break_torque_nm),
            ("grasp_secondary_break_force_n", self.grasp_secondary_break_force_n),
            ("grasp_secondary_break_torque_nm", self.grasp_secondary_break_torque_nm),
            ("grasp_secondary_linear_limit_cm", self.grasp_secondary_linear_limit_cm),
            (
                "grasp_secondary_angular_limit_degrees",
                self.grasp_secondary_angular_limit_degrees,
            ),
            (
                "grasp_secondary_linear_stiffness_n_m",
                self.grasp_secondary_linear_stiffness_n_m,
            ),
            (
                "grasp_secondary_linear_damping_n_s_m",
                self.grasp_secondary_linear_damping_n_s_m,
            ),
            (
                "grasp_secondary_angular_stiffness_nm_deg",
                self.grasp_secondary_angular_stiffness_nm_deg,
            ),
            (
                "grasp_secondary_angular_damping_nm_s_deg",
                self.grasp_secondary_angular_damping_nm_s_deg,
            ),
            ("grasp_secondary_max_force_n", self.grasp_secondary_max_force_n),
            (
                "grasp_secondary_max_torque_nm",
                self.grasp_secondary_max_torque_nm,
            ),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} must be finite and positive")
        if self.grasp_min_bilateral_frames < 1:
            raise ValueError("grasp_min_bilateral_frames must be positive")
        if self.grasp_secondary_mode not in {"fixed", "compliant_d6"}:
            raise ValueError(
                "grasp_secondary_mode must be fixed or compliant_d6"
            )

    def to_payload(self) -> dict[str, float | str | bool]:
        self.validate()
        return {
            "mode": self.mode,
            "mass_kg": float(self.mass_kg),
            "position_stiffness_n_m": float(self.position_stiffness_n_m),
            "position_damping_n_s_m": float(self.position_damping_n_s_m),
            "rotation_stiffness_nm_rad": float(self.rotation_stiffness_nm_rad),
            "rotation_damping_nm_s_rad": float(self.rotation_damping_nm_s_rad),
            "max_force_n": float(self.max_force_n),
            "max_torque_nm": float(self.max_torque_nm),
            "max_tracking_error_cm": float(self.max_tracking_error_cm),
            "collide_with_humanoid": bool(self.collide_with_humanoid),
            "hand_collision_only": bool(self.hand_collision_only),
            "grasp_contact_tolerance_cm": float(self.grasp_contact_tolerance_cm),
            "grasp_min_bilateral_frames": int(self.grasp_min_bilateral_frames),
            "grasp_break_force_n": float(self.grasp_break_force_n),
            "grasp_break_torque_nm": float(self.grasp_break_torque_nm),
            "grasp_secondary_hand_enabled": bool(
                self.grasp_secondary_hand_enabled
            ),
            "grasp_secondary_mode": self.grasp_secondary_mode,
            "grasp_secondary_break_force_n": float(
                self.grasp_secondary_break_force_n
            ),
            "grasp_secondary_break_torque_nm": float(
                self.grasp_secondary_break_torque_nm
            ),
            "grasp_secondary_linear_limit_cm": float(
                self.grasp_secondary_linear_limit_cm
            ),
            "grasp_secondary_angular_limit_degrees": float(
                self.grasp_secondary_angular_limit_degrees
            ),
            "grasp_secondary_linear_stiffness_n_m": float(
                self.grasp_secondary_linear_stiffness_n_m
            ),
            "grasp_secondary_linear_damping_n_s_m": float(
                self.grasp_secondary_linear_damping_n_s_m
            ),
            "grasp_secondary_angular_stiffness_nm_deg": float(
                self.grasp_secondary_angular_stiffness_nm_deg
            ),
            "grasp_secondary_angular_damping_nm_s_deg": float(
                self.grasp_secondary_angular_damping_nm_s_deg
            ),
            "grasp_secondary_max_force_n": float(
                self.grasp_secondary_max_force_n
            ),
            "grasp_secondary_max_torque_nm": float(
                self.grasp_secondary_max_torque_nm
            ),
        }


@dataclass(frozen=True)
class HiphiHoiNavRequest:
    action: HiphiAction
    embodiment: HoiNavEmbodiment | str
    start_cm: Sequence[float]
    goal_cm: Sequence[float]
    output_dir: str | Path
    route_waypoints_cm: Sequence[Sequence[float]] = ()
    humanoid_route_waypoints_cm: Sequence[Sequence[float]] = ()
    camera_mounts: Sequence["HoiNavCameraMount"] = ()
    walking_speed_cm_s: float | None = None
    walking_time_seconds: float | None = None
    route_anchor: str = "root"
    carry_loop_frames: tuple[int, int] | None = None
    task_object_mesh: str | Path | None = None
    source_object_mesh: str | Path | None = None
    query_axis_for_source_axis: tuple[int, int, int] = (0, 1, 2)
    lower_body_locomotion_animation_asset: str = ""
    lower_body_locomotion_target_animation_asset: str = ""
    foot_grounding_enabled: bool = True
    foot_lock_enabled: bool = True
    # None uses requested route speed / the UE locomotion catalog's authored speed.
    lower_body_locomotion_play_rate: float | None = None
    lower_body_locomotion_blend_seconds: float = 0.2
    lower_body_locomotion_blend_weight: float = 1.0
    humanoid_config: HumanoidConfig = HumanoidConfig()
    object_physics: HoiNavObjectPhysics = HoiNavObjectPhysics()
    object_appearance: ObjectAppearance | None = None
    humanoid_appearance: HumanAppearance | None = None
    use_native_interaction_stances: bool = False
    interaction_source_substeps: tuple[int, ...] = ()
    interaction_type: str = "carry"
    # Explicit source-faithful route execution, with the native prop.
    native_authored_motion: bool = False
    # Reuse contact adaptation with the unchanged original prop geometry.
    preserve_native_object_geometry: bool = False
    # Opt-in for a continuously rendered source crossfade. Existing searched
    # requests retain their default seam-reset behavior.
    retain_foot_state_during_blends: bool = False
    ground_height_cm: float = 0.0
    task_hand_pose_policy: str | None = None
    contact_strategy: HoiContactStrategy | None = field(default=None, repr=False, compare=False)
    box_support_height_cm: float | None = None
    # Optional source-clock composition, bound to this conversion only.
    source_walk_dir: str | Path | None = None
    extra_hand: bool = False
    use_authored_straight_steps: bool = False
    continuous_search_carry: bool = False

    def prepared_for_playback(self) -> HiphiHoiNavRequest:
        """Resolve once for this execution, then pass only its output to consumers."""
        if self.action.sample is None:
            return self
        replay = self.action.resolve_replay()
        return replace(self, action=replace(self.action, replay=replay, sample=None, cache_dir=None))

    def for_source_track(self) -> HiphiHoiNavRequest:
        """Bind the native source sampler to the prepared action's declared source."""
        bound = self.prepared_for_playback()
        replay = bound.action.resolve_replay()
        manifest = json.loads((replay / "g1_replay.json").read_text(encoding="utf-8"))
        source, _ = paired_replay_embodiments(manifest)
        return replace(bound, embodiment=source)

    def plan_final_poses(self, packet, manifest, *, local_centre_cm, tolerance_cm,
                         support_model=None, soles=None, source=None,
                         object_vertices_cm=None, route_report=None,
                         keep_aligned_preview=False):
        """Plan directly on this run's final poses without invoking the live solver.

        The manifest and packet must refer to the same fresh action, in the
        same frame order. Start and goal specify the mesh centre on the floor
        plane. The original clip supplies heights, gait, timing and stance.
        Provide either its retarget calibration or matching world sole samples.
        """
        from moveanyx.hoi.planning.cycle import (
            plan_straight_replay,
            plan_adaptive_straight_replay,
            plan_straight_transport,
            warp_travel_distance,
            repair_travel_support,
            stabilize_travel_translation,
        )

        # Final poses have already gone through retarget and contact fitting.
        # The same authored playback contract applies to every interaction.
        replace(self, native_authored_motion=True).validate()
        if (self.route_anchor != "object"
                or len(self.humanoid_route_waypoints_cm) or self.start_cm[2] != self.goal_cm[2]
                or self.walking_speed_cm_s is not None or self.walking_time_seconds is not None):
            raise ValueError("Final poses require a flat object route at the native pace")
        count, fps = int(manifest["frames"]), float(manifest["fps"])
        if (len(packet["world"]) != count or not np.isclose(float(packet.get("fps", fps)), fps)
                or not np.array_equal(packet["source_frames"], np.arange(count))):
            raise ValueError("Final poses must be on the unmodified source replay clock")
        # SetReplaySample(t) always reports (t, t, 0), even when a different
        # second frame would have had zero influence on the displayed pose.
        if "blend_frames" in packet or "blend_alpha" in packet:
            blend = np.asarray(packet.get("blend_frames"))
            alpha = np.asarray(packet.get("blend_alpha"))
            if (not np.array_equal(blend, packet["source_frames"])
                    or alpha.shape != (count,) or not np.all(alpha == 0.)):
                raise ValueError("Expected the original poses before navigation blends")
        native = dict(packet, fps=fps)
        travel = self.carry_loop_frames or manifest["hoi_nav_phases"]["carry"]
        route=self.route_waypoints_cm
        if len(route)>2:
            from moveanyx.hoi.planning.turn import choose_corner_motion

            vertices=np.asarray(route,float)
            if support_model is None or soles is not None or not np.allclose(vertices[:,2],vertices[0,2]):
                raise ValueError("Turned object routes require a level floor and retarget support geometry")
            stance = native
            if source is not None and self.ground_height_cm==0.:
                native,_=repair_travel_support(native,source,support_model,travel,
                                              object_vertices_cm=object_vertices_cm)
            plan,stride,report=choose_corner_motion(native,source,support_model,travel,vertices[:,:2],
                local_centre_cm=local_centre_cm,tolerance_cm=tolerance_cm,floor_cm=self.ground_height_cm,
                object_vertices_cm=object_vertices_cm,stance_packet=stance,
                keep_aligned_preview=keep_aligned_preview)
            if route_report is not None:
                route_report.update(report)
            return plan,stride
        parameters = dict(support_model=support_model, soles=soles,
            start_xy_cm=self.start_cm[:2], goal_xy_cm=self.goal_cm[:2],
            local_centre_cm=local_centre_cm, tolerance_cm=tolerance_cm, floor_cm=self.ground_height_cm)
        if support_model is None or soles is not None:
            return plan_straight_replay(native,travel=travel,**parameters)
        parameters.pop("soles")
        parameters["object_vertices_cm"]=object_vertices_cm
        if source is not None and self.ground_height_cm==0.:
            native,_=repair_travel_support(native,source,support_model,travel,
                                          object_vertices_cm=object_vertices_cm)
        else:
            native,_=stabilize_travel_translation(native,support_model,travel,
                floor_cm=self.ground_height_cm,object_vertices_cm=object_vertices_cm)
        try:
            plan,stride,_,_=plan_straight_transport(native,travel=travel,**parameters)
            return plan,stride
        except ValueError as original:
            if source is None or self.ground_height_cm != 0.:
                raise original
            distance = np.linalg.norm(np.asarray(self.goal_cm[:2])-self.start_cm[:2])
            warped = warp_travel_distance(native,travel,local_centre_cm,distance,support_model=support_model)
            fitted,support = repair_travel_support(warped,source,support_model,travel,
                                                  object_vertices_cm=object_vertices_cm)
            if support["unsupported_intervals"]:
                raise ValueError("The adapted stride loses calibrated foot support")
            return plan_adaptive_straight_replay(fitted,travel=travel,**parameters)

    def validate(self) -> None:
        if self.box_support_height_cm is not None and (
            not math.isfinite(self.box_support_height_cm) or self.interaction_type != "shove"
            or self.task_hand_pose_policy != "object_relative_pose_v2" or self.task_object_mesh is None
        ):
            raise ValueError("Box support height requires an explicit object-relative shove")
        if self.contact_strategy is not None and self.task_hand_pose_policy != 'object_relative_pose_v2':
            raise ValueError('A contact strategy requires object_relative_pose_v2')
        if self.object_appearance is not None:
            self.object_appearance.validate()
        if self.humanoid_appearance is not None:
            self.humanoid_appearance.validate()
        if self.interaction_type not in {"carry", "push", "pull", "take", "drag", "shove"}:
            raise ValueError("unsupported HoiNav interaction_type")
        if self.task_hand_pose_policy not in {None,"authored_animation_v1","ground_contact_position_v1","object_relative_pose_v2"}:
            raise ValueError("unsupported task_hand_pose_policy")
        if self.preserve_native_object_geometry:
            if (self.task_object_mesh is None or self.source_object_mesh is None
                    or Path(self.task_object_mesh).expanduser().resolve() != Path(self.source_object_mesh).expanduser().resolve()
                    or tuple(self.query_axis_for_source_axis) != (0, 1, 2)):
                raise ValueError("Native object geometry requires the identical source OBJ and identity axes")
        if self.native_authored_motion and (self.task_object_mesh is not None
                or self.task_hand_pose_policy is not None or self.use_native_interaction_stances
                or self.lower_body_locomotion_animation_asset
                or self.lower_body_locomotion_target_animation_asset):
            raise ValueError('native_authored_motion preserves source prop, pose and gait; task adapters are incompatible')
        if (not self.native_authored_motion and self.interaction_type in {'take','drag','shove'}
                and self.task_hand_pose_policy != 'object_relative_pose_v2'):
            raise ValueError('New categories require explicit object_relative_pose_v2; no fallback')
        if (self.task_hand_pose_policy is not None and self.interaction_type not in {"push","pull","take","drag","shove"}
                and not ((self.preserve_native_object_geometry or
                          getattr(self.contact_strategy,"loaded_walk_geometry",False))
                         and self.task_hand_pose_policy == "object_relative_pose_v2")):
            raise ValueError("task_hand_pose_policy overrides apply only to explicit push/pull/take")
        normalize_replay_embodiment(self.embodiment)
        for label, point in (("start_cm", self.start_cm), ("goal_cm", self.goal_cm)):
            value = np.asarray(point, dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"{label} must contain three finite coordinates")
        if np.linalg.norm(
            np.asarray(self.goal_cm, dtype=float)[:2]
            - np.asarray(self.start_cm, dtype=float)[:2]
        ) < 1e-6:
            raise ValueError("HoiNav start and goal must differ in XY")
        if len(self.route_waypoints_cm):
            route = _validated_route_points(self.route_waypoints_cm)
            if not np.allclose(route[0], self.start_cm, atol=1e-6):
                raise ValueError("route_waypoints_cm must begin at start_cm")
            if not np.allclose(route[-1], self.goal_cm, atol=1e-6):
                raise ValueError("route_waypoints_cm must end at goal_cm")
        if len(self.humanoid_route_waypoints_cm):
            if self.route_anchor != "object":
                raise ValueError(
                    "humanoid_route_waypoints_cm requires route_anchor='object'"
                )
            _validated_route_points(self.humanoid_route_waypoints_cm)
        for mount in self.camera_mounts:
            mount.validate()
        if self.walking_speed_cm_s is not None and self.walking_time_seconds is not None:
            raise ValueError("specify walking_speed_cm_s or walking_time_seconds, not both")
        if self.route_anchor not in {"root", "object"}:
            raise ValueError("route_anchor must be root or object")
        if self.carry_loop_frames is not None:
            loop_start, loop_end = self.carry_loop_frames
            if loop_start < 0 or loop_end <= loop_start:
                raise ValueError("carry_loop_frames must be an increasing non-negative pair")
        if self.task_object_mesh is not None:
            task_mesh = Path(self.task_object_mesh).expanduser().resolve()
            source_mesh = (
                Path(self.source_object_mesh).expanduser().resolve()
                if self.source_object_mesh is not None else None
            )
            if not task_mesh.is_file():
                raise FileNotFoundError(task_mesh)
            if source_mesh is None or not source_mesh.is_file():
                raise FileNotFoundError(source_mesh or "source_object_mesh")
            if sorted(self.query_axis_for_source_axis) != [0, 1, 2]:
                raise ValueError("query_axis_for_source_axis must be an XYZ permutation")
        for label, value in (
            ("walking_speed_cm_s", self.walking_speed_cm_s),
            ("walking_time_seconds", self.walking_time_seconds),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{label} must be finite and positive")
        if (self.lower_body_locomotion_play_rate is not None
                and (not math.isfinite(self.lower_body_locomotion_play_rate)
                     or self.lower_body_locomotion_play_rate <= 0.0)):
            raise ValueError(
                "lower_body_locomotion_play_rate must be None or finite and positive"
            )
        if (not math.isfinite(self.lower_body_locomotion_blend_seconds)
                or self.lower_body_locomotion_blend_seconds < 0.0):
            raise ValueError("lower_body_locomotion_blend_seconds must be finite and non-negative")
        if (not math.isfinite(self.lower_body_locomotion_blend_weight)
                or not 0.0 <= self.lower_body_locomotion_blend_weight <= 1.0):
            raise ValueError("lower_body_locomotion_blend_weight must be in [0, 1]")
        self.humanoid_config.validate()
        self.object_physics.validate()


@dataclass(frozen=True)
class HoiNavCameraMount:
    """Attach a replay sensor to a per-frame humanoid bone anchor."""

    sensor: Any
    view: str
    pose: SensorPose = SensorPose()

    def validate(self) -> None:
        if self.view not in {"first_person", "third_person"}:
            raise ValueError("HoiNav camera view must be first_person or third_person")


@dataclass(frozen=True)
class HiphiHoiNavResult:
    replay: Path
    report: Path
    frames: int
    max_runtime_error_cm: float
    final_position_error_cm: float
    verification: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)


def _validate_replay(root: Path) -> None:
    manifest_path = root / "g1_replay.json"
    for name in ("g1_replay.json", "readback_expected.npz", "conversion.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracks = (PairedSkeletalTracks.from_manifest(manifest)
              if manifest.get("replay_representation") == "skeletal_mesh" else None)
    object_file = tracks.object_transforms_file if tracks else "g1_transforms.bin"
    if not (root / object_file).is_file():
        raise FileNotFoundError(root / object_file)
    if tracks:
        mount_names = list(manifest.get("camera_mounts", ()))
        mount_file = manifest.get("camera_mounts_file")
        for mount in (tracks.source_pelvis_mount, tracks.target_pelvis_mount):
            if mount is not None and mount not in mount_names:
                raise ValueError(f"skeletal replay is missing pelvis reference track {mount!r}: {root}")
        if not isinstance(mount_file, str) or not mount_file or not mount_names:
            raise ValueError(f"skeletal replay requires camera mount tracks: {root}")
        expected_bytes = int(manifest["frames"]) * len(mount_names) * 7 * 4
        mount_path = root / mount_file
        if not mount_path.is_file() or mount_path.stat().st_size != expected_bytes:
            raise ValueError(f"skeletal replay camera mount binary is invalid: {mount_path}")
    elif not (root / "source_vertices.bin").is_file():
        raise FileNotFoundError(root / "source_vertices.bin")
    conversion = json.loads((root / "conversion.json").read_text(encoding="utf-8"))
    if not conversion.get("conversion_passed"):
        raise ValueError(f"replay conversion did not pass: {root}")


def _spawn_hoi_nav_actor(world: Any, replay: Path, embodiment: str, **options):
    """Keep calibration exceptions outside SPEAR's critical frame."""
    def spawn_safely():
        try:
            return world.backend.spawn_hoi_nav_replay(replay, embodiment, **options), None
        except Exception as error:
            return None, error
    actor, error = world._call(spawn_safely)
    if error is not None:
        raise error
    return actor


def _named_articulation_inputs(replay: Path, paired_manifest):
    replay = replay.resolve()
    descriptors = set(paired_articulation_manifests(replay, paired_manifest).values())
    standalone = replay / "articulated_replay.json"
    if standalone.is_file():
        descriptors.add(standalone)
    manifests, files = {}, set()
    for sidecar in sorted(descriptors):
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        manifests[sidecar.relative_to(replay)] = data
        packet_names = [data["joint_trajectory_file"]]
        packet_names.extend(data[key] for key in ("object_transforms_file", "camera_mounts_file", "ground_contact_rig_file") if data.get(key))
        if "articulation_contact" in data:
            binding = data["articulation_contact"]
            if not isinstance(binding, dict) or not isinstance(binding.get("kinematics_file"), str):
                raise ValueError(f"Articulation contact requires a kinematics_file: {sidecar}")
            packet_names.append(binding["kinematics_file"])
        for name in packet_names:
            dependency = (sidecar.parent / name).resolve()
            if Path(name).anchor or not dependency.is_relative_to(sidecar.parent):
                raise ValueError(f"Articulation track escapes its package: {name}")
            if dependency.suffix.lower() == ".json":
                raise ValueError(f"Expected binary articulation track, got {name}")
            if not dependency.is_file():
                raise FileNotFoundError(dependency)
            files.add(dependency.relative_to(replay))
    return manifests, files


def _link_replay_input(replay: Path, view: Path, name: str):
    relative = Path(name)
    source, target = replay / relative, view / relative
    if (relative.anchor or ".." in relative.parts
            or not source.resolve().is_relative_to(replay.resolve())
            or not target.resolve().is_relative_to(view.resolve())):
        raise ValueError(f"Track escapes replay directory: {name}")
    if target.exists():
        from moveanyx.contact.object_relative_prepare import _sha
        if target.is_file() and (target.samefile(source) or _sha(target) == _sha(source)):
            return
        raise ValueError(f"Replay view contains different existing input: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _native_motion_replay(replay: Path, output: Path) -> Path:
    """Enable native continuous grounding without editing the source cache."""
    view = output / "native_replay"
    view.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((replay / "g1_replay.json").read_text(encoding="utf-8"))
    named_manifests, named_files = _named_articulation_inputs(replay, manifest)
    files = {Path(source.name) for source in replay.iterdir() if source.is_file() and source.name != "g1_replay.json"}
    files.update(_paired_model_inputs(manifest))
    for name in files.union(named_files).difference(named_manifests):
        _link_replay_input(replay, view, name)
    for relative_path, named in named_manifests.items():
        target = view / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        named["task_hand_pose_policy"] = "authored_animation_v1"
        target.write_text(json.dumps(named), encoding="utf-8")
    manifest["native_motion_grounding_v1"] = True
    manifest["task_hand_pose_policy"] = "authored_animation_v1"
    manifest["native_motion_source_replay"] = str(replay.resolve())
    (view / "g1_replay.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    return view


def _paired_model_inputs(manifest):
    slots = manifest.get("skeletal_replay") or {}
    return {slots[role]["kinematics_file"] for role in ("source", "target")
            if isinstance(slots.get(role), dict) and slots[role].get("kinematics_file")}


def _set_task_object_geometry(manifest, source_vertices, aligned, task_faces, *, preserve_native):
    """Write the physical task mesh in replay centimetres, keeping authored bounds for contact."""
    from moveanyx.retarget.hiphi.hiphi_replay import ue_faces, ue_points

    roles = {}
    for index in replay_object_indices(manifest):
        part = manifest["target_meshes"][index]
        role = part.get("role")
        if role in {"source_object", "target_object"}:
            if role in roles:
                raise ValueError(f"Duplicate replay object role: {role}")
            roles[role] = part
    if len(roles) != 2:
        raise ValueError("replay has no replaceable source/target object meshes")
    original_bounds = {}
    for role, part in roles.items():
        vertices = np.asarray(part["vertices"], dtype=float)
        original_bounds[role] = [vertices.min(0).tolist(), vertices.max(0).tolist()]
    faces = ue_faces(task_faces)
    if preserve_native:
        source = roles["source_object"]
        expected = ue_points(source_vertices)
        if (np.shape(source["vertices"]) != expected.shape
                or not np.allclose(source["vertices"], expected, atol=1.e-4, rtol=0.)
                or not np.array_equal(np.asarray(source["triangles"]).reshape(-1, 3), faces)):
            raise ValueError("Requested original OBJ does not match the native source replay geometry")
        manifest["native_object_geometry_preserved"] = True
    else:
        # The original fit already baked its target scale into the native vertices.
        # An explicitly replaced prop has the dimensions of the caller's OBJ.
        vertices = ue_points(aligned).tolist()
        triangles = faces.ravel().tolist()
        for part in roles.values():
            part["vertices"] = vertices
            part["triangles"] = triangles
        manifest["object_scale"] = 1.0
        manifest.pop("native_object_geometry_preserved", None)
    return roles, original_bounds


def _task_object_replay(replay: Path, output: Path, request: HiphiHoiNavRequest) -> Path:
    """Create a replay view that displays the task OBJ without mutating cache."""
    if request.contact_strategy is not None:
        return request.contact_strategy.prepare_replay(replay, output, request)
    if request.task_object_mesh is None:
        return replay
    from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh

    task_vertices, task_faces = read_object_mesh(
        Path(request.task_object_mesh).expanduser().resolve()
    )
    source_vertices, _ = read_object_mesh(
        Path(request.source_object_mesh).expanduser().resolve()
    )
    assignment = np.asarray(request.query_axis_for_source_axis, dtype=int)
    aligned = task_vertices[:, assignment]
    aligned += (
        0.5 * (source_vertices.min(axis=0) + source_vertices.max(axis=0))
        - 0.5 * (aligned.min(axis=0) + aligned.max(axis=0))
    )
    source_span = np.ptp(source_vertices, axis=0)
    task_span = np.ptp(aligned, axis=0)
    if np.any(source_span <= 1e-8) or np.any(task_span <= 1e-8):
        raise ValueError("task/source object mesh must have non-zero XYZ extent")
    task_scale_from_source = task_span / source_span

    task_replay = output / "task_replay"
    if task_replay.resolve() == replay.resolve():
        raise ValueError("Task replay output must not overwrite its source")
    task_replay.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((replay / "g1_replay.json").read_text(encoding="utf-8"))
    prepared_raw_box = manifest.get("object_relative_box_contract") == "raw_observed_surface_box_v2"
    original_manifest = json.loads(json.dumps(manifest)) if prepared_raw_box else None
    runtime_files = {
        "g1_transforms.bin", "readback_expected.npz", "conversion.json",
        "camera_mounts.bin", "source_vertices.bin", "g1_trajectory.npz",
        "g1_contact_qpos.npz", "g1_gmr.npz",
        "g1_original_reference_roots.npz",
    }
    if manifest.get("skeletal_replay"):
        runtime_files.add(PairedSkeletalTracks.from_manifest(manifest).object_transforms_file)
    for key in ("camera_mounts_file", "source_vertices_file", "object_transforms_file"):
        if manifest.get(key):
            runtime_files.add(manifest[key])
    if prepared_raw_box:
        rig_name = manifest.get("ground_contact_rig_file")
        if rig_name != "ground_contact_rig.npz" or not (replay / rig_name).is_file():
            raise ValueError("Prepared raw box source is missing its frozen original rig")
        runtime_files.add(rig_name)
    named_manifests, named_files = _named_articulation_inputs(replay, manifest)
    for name in _paired_model_inputs(manifest):
        _link_replay_input(replay, task_replay, name)
    for name in runtime_files.union(named_files):
        if Path(name).suffix.lower() == ".json" and name != "conversion.json":
            raise ValueError(f"Expected binary replay track, got {name}")
        if (replay / name).is_file():
            _link_replay_input(replay, task_replay, name)

    roles, manifest_bounds = _set_task_object_geometry(
        manifest, source_vertices, aligned, task_faces,
        preserve_native=request.preserve_native_object_geometry)
    manifest["task_object_mesh"] = str(
        Path(request.task_object_mesh).expanduser().resolve()
    )
    manifest["hoi_nav_interaction_type"] = request.interaction_type
    if not prepared_raw_box:
        manifest["ground_contact_original_bounds_cm"] = manifest_bounds
    if manifest.get("task_hand_pose_policy") == "interaction_grasp_v2" and request.task_hand_pose_policy is None:
        from moveanyx.retarget.interaction_grasp import validate_profile
        validate_profile(manifest)
    else:
        manifest["task_hand_pose_policy"] = (request.task_hand_pose_policy or
            ("carry_grasp_v1" if request.interaction_type == "carry" else "ground_contact_position_v1"))
    manifest["source_object_mesh"] = str(
        Path(request.source_object_mesh).expanduser().resolve()
    )
    manifest["task_object_axis_assignment"] = assignment.tolist()
    manifest["task_object_scale_from_source"] = [
        float(value) for value in task_scale_from_source
    ]
    if manifest.get("task_hand_pose_policy") in {"ground_contact_position_v1","object_relative_pose_v2"}:
        if not prepared_raw_box:
            manifest["ground_contact_source_replay"] = str(replay)
        if request.action.smplx_model is not None:
            manifest["ground_contact_model"] = str(request.action.smplx_model)
    if prepared_raw_box:
        from moveanyx.contact.object_relative_prepare import validate_prepared_box_task
        validate_prepared_box_task(original_manifest, manifest)
    if request.source_walk_dir is not None and manifest.get("skeletal_replay"):
        from moveanyx.hoi.planning.walk import prepare_rest_intervals
        prepare_rest_intervals(request.source_walk_dir, task_replay, manifest)
    (task_replay / "g1_replay.json").write_text(
        json.dumps(manifest, separators=(",", ":")), encoding="utf-8",
    )
    if manifest.get("task_hand_pose_policy") == "object_relative_pose_v2":
        if (request.preserve_native_object_geometry and request.interaction_type not in {"push", "pull"}
                or request.interaction_type in {'take','drag','shove'}):
            manifest['object_relative_surface_kind']='triangle_material_v1'
            (task_replay/'g1_replay.json').write_text(json.dumps(manifest,separators=(',',':')),encoding='utf-8')
        from moveanyx.contact.object_relative_prepare import prepare_object_relative_contract
        model=request.action.smplx_model or _smplx_model(Path(request.source_object_mesh).parent)
        manifest = prepare_object_relative_contract(replay,task_replay,model)
    for relative_path, named in named_manifests.items():
        # Keep the named joint/pose tracks in their own order. Only replace
        # the surfaces for corresponding object roles in the task view.
        binding = named.get("articulation_contact", {})
        contact_role = binding.get("object_role", "target_object")
        for index in replay_object_indices(named):
            part = named["target_meshes"][index]
            role = part["role"]
            replacement = roles.get(role)
            if role == contact_role and binding:
                replacement = roles["target_object"]
            if replacement is None:
                continue
            if binding and role == contact_role:
                bounds = named.setdefault("ground_contact_original_bounds_cm", {})
                if role not in bounds:
                    vertices = np.asarray(part["vertices"], dtype=float)
                    bounds[role] = [vertices.min(0).tolist(), vertices.max(0).tolist()]
            if not request.preserve_native_object_geometry:
                for key in ("vertices", "triangles"):
                    part[key] = replacement[key]
                if "object_scale" in named:
                    named["object_scale"] = manifest["object_scale"]
        for key in ("task_hand_pose_policy", "task_object_mesh", "hoi_nav_interaction_type"):
            named[key] = manifest[key]
        if binding and named["task_hand_pose_policy"] == "ground_contact_position_v1" and "hoi_nav_phases" in manifest:
            phases = named.setdefault("hoi_nav_phases", manifest["hoi_nav_phases"])
            if phases.get("carry") != manifest["hoi_nav_phases"].get("carry"):
                raise ValueError(f"Articulation contact phase disagrees with paired motion: {relative_path}")
        target_manifest = task_replay / relative_path
        target_manifest.parent.mkdir(parents=True, exist_ok=True)
        if binding and named["task_hand_pose_policy"] == "object_relative_pose_v2":
            from moveanyx.contact.object_relative_prepare import bind_named_object_relative_contract
            bind_named_object_relative_contract(named, manifest, contact_role)
            if named.get("ground_contact_rig_file"):
                _link_replay_input(task_replay, target_manifest.parent, named["ground_contact_rig_file"])
        target_manifest.write_text(json.dumps(named), encoding="utf-8")
    return task_replay


def _final_place_locomotion_scale(
    source_blend_frame: float, source_blend_alpha: float, place_start: float | None,
) -> float:
    """Fade the optional gait layer with the final carry-to-place pose blend."""
    if place_start is None or abs(float(source_blend_frame) - place_start) > 1.0e-6:
        return 1.0
    return 1.0 - float(np.clip(source_blend_alpha, 0.0, 1.0))


def _locomotion_transition_sample(
    frame: int, movement_start: int, movement_end: int,
    blend_frames: int, fps: float, play_rate: float,
) -> tuple[float, float]:
    """Return gait time/weight with transitions outside root translation.

    The matched first gait pose is held while blending in before navigation
    starts.  Full locomotion owns the legs for every translating frame.  Once
    navigation stops, the last gait pose is held while blending into the place
    suffix.  This prevents pickup/place leg motion from being mixed with root
    translation and gives both embodiments an identical transition contract.
    """
    if movement_start < 0 or movement_end < movement_start:
        return 0.0, 0.0
    if blend_frames <= 0:
        if movement_start <= frame <= movement_end:
            return ((frame - movement_start) / fps * play_rate, 1.0)
        return 0.0, 0.0
    transition_start = max(0, movement_start - blend_frames)
    transition_end = movement_end + blend_frames
    if frame < transition_start or frame >= transition_end:
        return 0.0, 0.0
    gait_frame = min(max(frame, movement_start), movement_end)
    time_seconds = (gait_frame - movement_start) / fps * play_rate
    if frame < movement_start:
        alpha = (frame - transition_start + 1) / max(
            movement_start - transition_start, 1,
        )
    elif frame <= movement_end:
        alpha = 1.0
    else:
        alpha = (transition_end - frame) / max(
            transition_end - movement_end, 1,
        )
    alpha = float(np.clip(alpha, 0.0, 1.0))
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    return float(time_seconds), float(alpha)


def _motion_destination_span(
    locations_cm: np.ndarray, *, tolerance_cm: float = 1.0e-4,
) -> tuple[int, int]:
    """Return first/last destination frames reached by actual actor motion.

    Progress reaches one on the arrival frame, but that frame still contains
    the final route step from the previous sample. Deriving the locomotion
    interval from ``0 < progress < 1`` therefore starts the stop blend one
    frame early. Use the actor transform actually sent to the backend so every
    translating destination frame remains under full gait control.
    """
    locations = np.asarray(locations_cm, dtype=float)
    if locations.ndim != 2 or locations.shape[1] != 3:
        raise ValueError("actor locations must have shape (T, 3)")
    if len(locations) < 2:
        return -1, -1
    steps = np.linalg.norm(np.diff(locations, axis=0), axis=1)
    destinations = np.flatnonzero(steps > float(tolerance_cm)) + 1
    if not len(destinations):
        return -1, -1
    return int(destinations[0]), int(destinations[-1])


def _load_replay_pelvis_centres_cm(
    replay: Path, manifest: Mapping[str, Any], role: str = "source",
) -> np.ndarray | None:
    """Load the authoritative fitted pelvis positions from camera_mounts.bin."""
    poses = pelvis_reference_poses(replay, manifest, role)
    return None if poses is None else poses[:, :3]


def _reference_motion_state(state):
    """Pass the reference motion to a rig that solves its own support."""
    raw = state.get("uncorrected_source_pelvis")
    if raw is None:
        return state
    return dict(state, grounded_source_pelvis=state.get("source_pelvis"), source_pelvis=raw)


def _pelvis_position_error_cm(world_pose, expected_position):
    pose = np.asarray(world_pose, dtype=float)
    reference = np.asarray(expected_position, dtype=float)
    if (pose.shape not in ((3,), (7,)) or reference.shape != (3,)
            or not np.isfinite(pose[:3]).all() or not np.isfinite(reference).all()):
        return float("inf")
    return float(np.linalg.norm(pose[:3] - reference))


def run_hiphi_hoi_nav(world: Any, request: HiphiHoiNavRequest, *,
                      frame_observer=None, render_step: bool = True) -> HiphiHoiNavResult:
    """Compatibility convenience runner over the incremental execution driver."""
    from moveanyx.execution.hoi_nav import run_legacy
    return run_legacy(world,request,frame_observer=frame_observer,render_step=render_step)


def iter_hiphi_hoi_nav(world: Any, request: HiphiHoiNavRequest, *,
                       frame_observer=None, retain_actor=False, on_spawn=None,
                       raise_on_verification_failure=True, source_geometry_only=False):
    """Prepare and emit frames without owning a simulation loop."""
    from moveanyx.execution.hoi_nav import HoiNavPreparation, HoiNavFrame
    from moveanyx.execution.hoi_nav_report import write_hoi_nav_report
    request.validate()
    if request.interaction_type in {"push", "pull", "drag", "shove"} and not getattr(
            world.backend, "hoi_nav_supports_ground_push_pull", False):
        raise NotImplementedError("this backend has no validated grounded push/pull contact mode")
    contact_strategy = request.contact_strategy
    if contact_strategy is not None and not getattr(
            world.backend, 'hoi_nav_supports_contact_strategy', False):
        raise NotImplementedError('This backend cannot execute the selected HoiNav contact strategy')
    relative_policy=request.task_hand_pose_policy=="object_relative_pose_v2"
    level_grounded_box = request.box_support_height_cm is not None
    if level_grounded_box and not getattr(world.backend, "hoi_nav_supports_level_grounded_box", False):
        raise NotImplementedError("Level box support is available on the SPEAR backend")
    if relative_policy and not getattr(world.backend,"hoi_nav_supports_object_relative_pose",False):
        raise NotImplementedError("Backend has not implemented object_relative_pose_v2; refusing a fallback")
    if relative_policy:request=replace(request,use_native_interaction_stances=False)
    source_replay = request.action.resolve_replay()
    original_source_replay = source_replay
    if (request.source_walk_dir is not None
            and Path(request.source_walk_dir).expanduser().resolve() != source_replay.parent):
        raise ValueError("The walk and replay must come from the same source conversion")
    grounded_interaction = (not request.native_authored_motion
                            and request.interaction_type in {"push", "pull", "drag", "shove"})
    profiled_interaction = json.loads((source_replay/"g1_replay.json").read_text()).get("task_hand_pose_policy")=="interaction_grasp_v2"
    profiled_interaction = profiled_interaction and request.task_hand_pose_policy is None
    if profiled_interaction:
        request=replace(request,use_native_interaction_stances=True)
    prepare_geometry_before_plan = (
        request.task_object_mesh is not None or grounded_interaction or profiled_interaction or relative_policy)
    if prepare_geometry_before_plan:
        task_output = Path(request.output_dir).expanduser().resolve()
        task_output.mkdir(parents=True, exist_ok=True)
        # Plan, native stance sampling and validation must see the same physical
        # task mesh as the eventual runtime, including the unscaled robot prop.
        source_replay = _task_object_replay(source_replay, task_output, request)
    manifest = json.loads(
        (source_replay / "g1_replay.json").read_text(encoding="utf-8")
    )
    if request.native_authored_motion:
        phase_type = manifest.get("hoi_nav_phases", {}).get("interaction_type", "carry")
        if phase_type != request.interaction_type:
            raise ValueError("Requested native interaction does not match the source phases")
        if (manifest.get("task_object_mesh") or manifest.get("task_hand_pose_policy")
                or manifest.get("hoi_nav_interaction_type")):
            raise ValueError("native_authored_motion requires an unadapted source replay")
    if request.native_authored_motion:
        source_replay = _native_motion_replay(source_replay, Path(request.output_dir).expanduser().resolve())
        manifest = json.loads((source_replay / "g1_replay.json").read_text(encoding="utf-8"))
    expected = np.load(source_replay / "readback_expected.npz")
    actor = None
    actor_handed_off = False
    try:
        embodiment = normalize_replay_embodiment(request.embodiment)
        track_role = paired_replay_track(manifest, embodiment)
        calibration_centres = _load_replay_pelvis_centres_cm(source_replay, manifest, track_role)
        roots = np.asarray(manifest["root_centres"], dtype=float)
        root_key = f"{track_role}_root_poses"
        legacy_track = paired_track_uses_legacy_adapter(manifest, track_role)
        articulation_reader = getattr(world.backend, "get_hoi_nav_articulated_replay", None)
        articulation = articulation_reader(source_replay, embodiment) if articulation_reader else None
        root_reader = getattr(world.backend, "get_hoi_nav_replay_root_poses", None)
        if articulation_reader:
            execution_root_poses = articulation.root_poses_ue_cm() if articulation is not None else None
        else:
            execution_root_poses = root_reader(source_replay, embodiment) if root_reader else None
        named_track = articulation is not None and articulation.named_articulation
        object_manifest = articulation.manifest if named_track else manifest
        object_transforms = articulation.transforms if named_track else expected["target_poses"]
        if not named_track and manifest.get("hoi_nav_rest_intervals"):
            packed = source_replay / manifest["object_transforms_file"]
            object_transforms = np.fromfile(packed, "<f4").reshape(object_transforms.shape)
        task_role = (object_manifest.get("articulation_contact", {}).get("object_role", "target_object")
                     if named_track else f"{track_role}_object")
        if named_track and (len(roots) != articulation.frames or not np.isclose(manifest["fps"], articulation.fps)):
            raise ValueError("Articulation and paired action must have the same frame count and playback rate")
        if not legacy_track:
            if manifest.get("task_hand_pose_policy") not in {
                "authored_animation_v1", "ground_contact_position_v1", "object_relative_pose_v2",
                "interaction_grasp_v2", "carry_grasp_v1",
            } and not request.native_authored_motion:
                raise ValueError("Paired track needs a supported task hand policy")
            mechanical_model = manifest["skeletal_replay"][track_role].get("kinematics_file")
            if (execution_root_poses is None and not mechanical_model
                    and not getattr(world.backend, "hoi_nav_supports_articulated_soles", False)
                    and (request.foot_lock_enabled or request.foot_grounding_enabled)):
                raise ValueError("Authored skeletal tracks require both legacy foot correction options to be disabled")
            if execution_root_poses is None and root_key not in expected:
                raise ValueError(f"Named {track_role} track needs {root_key} in the readback reference")
        if execution_root_poses is not None:
            replay_root_poses = np.asarray(execution_root_poses, dtype=float)
        else:
            replay_root_poses = np.asarray(
                expected[root_key] if root_key in expected else expected["target_poses"][:, 0],
                dtype=float,
            )
        if (replay_root_poses.shape != (len(roots), 7) or not np.isfinite(replay_root_poses).all()
                or np.any(np.linalg.norm(replay_root_poses[:, 3:], axis=1) < 1.e-8)):
            raise ValueError(f"Replay {track_role} root track must have finite XYZ and rotation per frame")
        authored_root_offset = np.asarray(manifest.get(f"{track_role}_offset_cm", (0., 0., 0.)), dtype=float)
        if not legacy_track:
            slot = manifest["skeletal_replay"][track_role]
            authored_root_offset = authored_root_offset + slot.get("alignment_cm", (0., 0., 0.))
            if calibration_centres is not None:
                authored_root_offset = calibration_centres[0] - replay_root_poses[0, :3]
            replay_pelvis_centres = replay_root_poses[:, :3] + authored_root_offset
        elif track_role == "target":
            # target_poses[:, 0] is the G1 pelvis in replay actor space. Include
            # the comparison-layout target offset so the same world-space pelvis
            # stabilization used for SMPL-X can cancel authored carry loops while
            # preserving G1's local joint articulation.
            replay_pelvis_centres = (
                replay_root_poses[:, :3] + np.asarray(manifest["target_offset_cm"], dtype=float)
            )
        elif calibration_centres is not None:
            # The camera mount is already the displayed SMPL-X pelvis in actor-local
            # coordinates, including source_offset_cm.  Using only its residual from
            # root_centres loses the coordinate bridge and misplaces the whole body.
            replay_pelvis_centres = calibration_centres
        else:
            replay_pelvis_centres = None
        if execution_root_poses is not None:
            if named_track:
                authored_root_offset = np.asarray(object_manifest.get("target_offset_cm", (0., 0., 0.)))
            replay_pelvis_centres = replay_root_poses[:, :3] + authored_root_offset
        route_anchor_centres = None
        if request.route_anchor == "object":
            role = task_role
            object_centres = _object_geometry_centres_cm(
                object_manifest, object_transforms, role,
            )
            # ``_object_geometry_centres_cm`` already returns the exact actor-local
            # centre displayed by G1ReplayActor: packed object pose, rotated mesh
            # centre, and the matching SourceOffset/TargetOffset.  Subtracting the
            # animated pelvis/root here makes the route actor compensate for root
            # motion that UE still plays inside the actor, adding that motion back
            # once in world space and producing large loops on otherwise straight
            # routes.
            route_anchor_centres = object_centres
        native_stance_report = {"applied": False}
        if request.use_native_interaction_stances:
            if route_anchor_centres is None or replay_pelvis_centres is None:
                raise ValueError("native interaction stance requires object and pelvis tracks")
            parts = manifest["target_meshes"]
            stance_objects = {parts[i].get("role"): i for i in replay_object_indices(manifest)}
            phases = manifest.get("hoi_nav_phases", {})
            carry = request.carry_loop_frames or phases.get("carry")
            if carry is None:
                raise ValueError("native interaction stance requires carry phase boundaries")
            original_route = np.asarray(request.humanoid_route_waypoints_cm, dtype=float)
            endpoint_offsets = np.zeros((2, 3))
            comfort_report = {"applied": False}
            geometry_reader = getattr(world.backend, "sample_hoi_nav_native_arm_geometry", None)
            if profiled_interaction:
                from moveanyx.retarget.material_stance import solve_material_standoff
                from moveanyx.hoi.planning.material_motion import flexion_samples
                reader=getattr(world.backend,'sample_hoi_nav_interaction_geometry',None)
                if reader is None:raise NotImplementedError('Backend has no actual material-contact stance sampling')
                if not world.running:world.start()
                windows=(np.arange(0,int(carry[0])+1),np.arange(int(carry[1]),len(roots)))
                frames=np.unique(np.r_[windows[0],windows[1]])
                native_geometry=world._call(lambda:reader(source_replay,frames,embodiment))
                preflight=Path(request.output_dir);preflight.mkdir(parents=True,exist_ok=True)
                (preflight/'material_stance_samples.json').write_text(json.dumps(dict(
                    replay=str(source_replay),embodiment=embodiment,native_geometry=native_geometry,
                    windows=[window.tolist() for window in windows],object_centres_cm=route_anchor_centres.tolist(),
                    start_cm=list(request.start_cm),goal_cm=list(request.goal_cm)),indent=2))
                replay_pelvis_centres=np.asarray(native_geometry['pelvis_poses'],dtype=float)[:,:3]
                object_index = stance_objects[role]
                object_rotations=expected['target_poses'][:,object_index,3:7]
                reports=[]
                knee_flexion_cm=np.zeros(len(roots))
                for i,(window,height,endpoint) in enumerate(zip(windows,(request.start_cm[2],request.goal_cm[2]),(0,-1))):
                    dz=height-route_anchor_centres[endpoint,2]-(request.ground_height_cm if request.preserve_native_object_geometry else 0.)
                    samples,depth=flexion_samples(native_geometry['samples'],manifest,
                        route_anchor_centres,object_rotations,window,dz,embodiment)
                    knee_flexion_cm=np.maximum(knee_flexion_cm,depth)
                    endpoint_offsets[i],report=solve_material_standoff(samples,manifest,
                        route_anchor_centres,object_rotations,window,dz,
                        embodiment=embodiment)
                    reports.append(report)
                comfort_report=dict(applied=True,endpoints=reports,offsets_native_cm=endpoint_offsets.tolist(),
                    source='actual_material_grasps_and_authored_wrist',native_geometry=native_geometry)
            elif geometry_reader is not None:

                # Read the executed skeleton before IK, not geometry mesh origins.
                # Each endpoint is solved independently, before path length/timing.
                reference_track = PairedSkeletalTracks.from_manifest(manifest).grasp_reference_track
                source_index = stance_objects[f"{reference_track}_object"]
                grasp_start, grasp_stop=authored_object_motion_window(object_transforms[:,source_index])
                windows = (np.unique(np.linspace(min(grasp_start,int(carry[0])),int(carry[0]),19).astype(int)),
                           np.unique(np.linspace(int(carry[1]),max(grasp_stop,int(carry[1])),19).astype(int)))
                if grounded_interaction:
                    # A grounded prop cannot move toward short arms during travel.
                    # Check the full authored motion at both planned stances, using
                    # the same contact acquisition sample as the runtime actor.
                    grasp_start, grasp_stop = map(int, carry)
                    envelope = np.unique(np.linspace(grasp_start, grasp_stop, 33).astype(int))
                    windows = (envelope, envelope)
                if not world.running:
                    world.start()
                frames = np.unique(np.r_[windows[0],windows[1]])
                if manifest.get("task_hand_pose_policy") == "ground_contact_position_v1":
                    geometry_reader = getattr(world.backend, "sample_hoi_nav_interaction_geometry", geometry_reader)
                native_geometry = world._call(lambda: geometry_reader(source_replay, frames, embodiment))
                native_samples = native_geometry["samples"]
                if grounded_interaction:
                    # Use the shoulder used by runtime IK on the active skeleton.
                    native_samples = [{**sample, **{
                        f"{track_role}_{side}_shoulder": sample[f"{track_role}_{side}_ik_shoulder"]
                        for side in ("left", "right")}} for sample in native_samples]
                # Exported target_poses are geometry transforms, not skeletal roots.
                # Use the actual evaluated UE pelvis to cancel capture-space motion.
                replay_pelvis_centres = np.asarray(native_geometry["pelvis_poses"],dtype=float)[:,:3]
                if replay_pelvis_centres.shape != roots.shape or not np.isfinite(replay_pelvis_centres).all():
                    raise ValueError("backend native pelvis track does not match replay")
                size_kwargs = {}
                if request.task_object_mesh is not None:
                    active_object = f"{track_role}_object"
                    target_index = stance_objects[active_object]
                    task_vertices = np.asarray(manifest["target_meshes"][target_index]["vertices"])
                    original_bounds = manifest.get("ground_contact_original_bounds_cm", {}).get(active_object)
                    size_kwargs = {"native_half_extent":np.ptp(original_bounds if original_bounds is not None else task_vertices,axis=0)*.5,
                        "task_half_extent":np.ptp(task_vertices,axis=0)*.5,
                        "object_rotations":expected["target_poses"][:,target_index,3:7],
                        "source_object_rotations":expected["target_poses"][:,source_index,3:7],
                        "grasp_reference":next(sample for sample in native_samples if sample["frame"]==grasp_start)}
                reports=[]
                for i, (window, height, endpoint) in enumerate(zip(
                        windows, (request.start_cm[2],request.goal_cm[2]), (0,-1))):
                    selected_samples=[sample for sample in native_samples if sample["frame"] in window]
                    endpoint_offsets[i], report = solve_arm_standoff(selected_samples,
                        route_anchor_centres, height-route_anchor_centres[endpoint,2],
                        active_track=track_role, reference_track=reference_track, **size_kwargs)
                    reports.append(report)
                comfort_report={"applied":True, "endpoints":reports,
                                "offsets_native_cm":endpoint_offsets.tolist(),
                                "native_samples":native_samples, "hand_orientation_mode":"source_semantic_per_frame"}
            corrected_route = native_interaction_route(
                manifest["root_centres"], replay_pelvis_centres, route_anchor_centres,
                carry, request.start_cm, request.goal_cm, original_route,
                endpoint_offsets_cm=endpoint_offsets)
            route_validation=(world._call(lambda:world.backend.validate_hoi_nav_material_route(corrected_route))
                              if profiled_interaction else None)
            if profiled_interaction:
                (Path(request.output_dir)/'material_stance_navigation.json').write_text(json.dumps(route_validation,indent=2))
                if not route_validation.get('passed'):
                    raise ValueError('Material stance navigation rejected: '+json.dumps(route_validation))
            native_stance_report = {
                "navigation_validation": route_validation,
                "applied": True, "source": "native_replay_pelvis_minus_object_geometry_centre",
                "arm_comfort": comfort_report,
                "searched_route_cm": original_route.tolist(),
                "resolved_route_cm": corrected_route.tolist(),
                "endpoint_correction_cm": np.linalg.norm(
                    corrected_route[[0, -1], :2]-original_route[[0, -1], :2], axis=1).tolist(),
            }
            request = replace(request, humanoid_route_waypoints_cm=corrected_route)
        # A moving object constrains the travel of the body at an offset.
        # Determine the gait clock from the measured path for all interactions.
        carry_phase_follows_distance = (
            route_anchor_centres is not None and not request.native_authored_motion
        )
        density = None
        geometry_reader = getattr(world.backend, "sample_hoi_nav_native_arm_geometry", None)
        # Paired skeletal animation exposes measured joint frames before IK.
        # Existing material stance plans supply their own subdivision contract.
        phases = manifest.get("hoi_nav_phases") or {}
        if (request.source_walk_dir is None and geometry_reader is not None and not request.native_authored_motion
                and not profiled_interaction and not named_track and route_anchor_centres is not None
                and manifest.get("skeletal_replay") and phases.get("carry") is not None
                and getattr(request.humanoid_config, "execution_mode", "kinematic_replay") == "kinematic_replay"):
            from moveanyx.hoi.planning.interaction_time import interaction_density
            first, last = map(int, phases["carry"])
            endpoints = np.r_[0:first+1, last:int(manifest["frames"])]
            if not world.running:
                world.start()
            measured = world._call(lambda: geometry_reader(source_replay, endpoints, embodiment))
            object_index = next(i for i in replay_object_indices(manifest)
                                if manifest["target_meshes"][i].get("role")==task_role)
            grasp_track = PairedSkeletalTracks.from_manifest(manifest).grasp_reference_track
            ref_index = next(i for i in replay_object_indices(manifest)
                             if manifest["target_meshes"][i].get("role")==f"{grasp_track}_object")
            reference_load = object_transforms[:,ref_index]
            window = None
            if manifest.get("task_hand_pose_policy") == "carry_grasp_v1":
                window = authored_object_motion_window(reference_load)
            density = interaction_density(
                measured["samples"], object_transforms[:,object_index,3:7], phases["carry"],
                float(manifest["fps"]), reference_track=grasp_track,
                reference_object_xyzw=reference_load[:,3:7], motion_window=window)
            native_stance_report["interaction_timing"] = dict(
                applied=bool((density>1).any()), added_samples=int((density-1).sum()),
                subdivisions=density.tolist(), source="measured arm and object rotation")
        source_walk = None
        if request.source_walk_dir is not None:
            from moveanyx.hoi.planning.walk import Walk
            source_walk = Walk.from_source(request.source_walk_dir, manifest)
        plan = plan_hiphi_hoi_nav(
            manifest, embodiment=request.embodiment,
            endpoint_density=density,
            start_cm=request.start_cm, goal_cm=request.goal_cm,
            route_waypoints_cm=request.route_waypoints_cm,
            humanoid_route_waypoints_cm=request.humanoid_route_waypoints_cm,
            walking_speed_cm_s=request.walking_speed_cm_s,
            walking_time_seconds=request.walking_time_seconds,
            transition_seconds=request.humanoid_config.anim_transition,
            route_anchor_centres_cm=route_anchor_centres,
            replay_root_poses=replay_root_poses,
            replay_pelvis_centres_cm=replay_pelvis_centres,
            carry_loop_frames=request.carry_loop_frames,
            source_walk=source_walk,
            carry_phase_follows_distance=carry_phase_follows_distance,
            continuous_search_carry=request.continuous_search_carry,
        )
        actor_locations = plan.actor_locations_cm
        task_object_offsets = np.zeros_like(actor_locations)
        if route_anchor_centres is not None and request.task_object_mesh is not None:
            route = (
                _validated_route_points(request.route_waypoints_cm)
                if len(request.route_waypoints_cm)
                else np.stack((request.start_cm, request.goal_cm)).astype(float)
            )
            segment_lengths = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
            cumulative = np.r_[0.0, np.cumsum(segment_lengths)]
            reference_route = route.copy()
            reference_route[:, 2] = (
                float(route_anchor_centres[0, 2])
                + (float(route_anchor_centres[-1, 2])
                   - float(route_anchor_centres[0, 2]))
                * cumulative / cumulative[-1]
            )
            ground_plan = plan_hiphi_hoi_nav(
                manifest, embodiment=request.embodiment,
                endpoint_density=density,
                start_cm=reference_route[0], goal_cm=reference_route[-1],
                route_waypoints_cm=reference_route,
                humanoid_route_waypoints_cm=request.humanoid_route_waypoints_cm,
                walking_speed_cm_s=request.walking_speed_cm_s,
                walking_time_seconds=request.walking_time_seconds,
                transition_seconds=request.humanoid_config.anim_transition,
                route_anchor_centres_cm=route_anchor_centres,
                replay_root_poses=replay_root_poses,
                replay_pelvis_centres_cm=replay_pelvis_centres,
                carry_loop_frames=request.carry_loop_frames,
                source_walk=source_walk,
                carry_phase_follows_distance=carry_phase_follows_distance,
                continuous_search_carry=request.continuous_search_carry,
            )
            if not (
                np.allclose(ground_plan.source_frames, plan.source_frames)
                and np.allclose(ground_plan.actor_yaw_degrees, plan.actor_yaw_degrees)
            ):
                raise RuntimeError("task-height reference plan changed horizontal timing")
            actor_locations = ground_plan.actor_locations_cm
            sampled_object_centres = _blend_frames(
                route_anchor_centres, plan.source_frames,
                plan.source_blend_frames, plan.source_blend_alpha,
            )
            yaw_radians = np.radians(plan.actor_yaw_degrees)
            object_centres_without_offset = (
                actor_locations
                + _rotate_xy_frames(sampled_object_centres, yaw_radians)
            )
            object_offset_world = (
                plan.desired_centres_cm - object_centres_without_offset
            )
            task_object_offsets = _rotate_xy_frames(
                object_offset_world, -yaw_radians,
            )
        task_plan_adapter = getattr(world.backend, "prepare_hoi_nav_task_plan", None)
        if (request.task_object_mesh is not None and task_plan_adapter is not None
                and getattr(request.humanoid_config, "execution_mode", "kinematic_replay") == "kinematic_replay"):
            plan, task_object_offsets = task_plan_adapter(
                plan, task_object_offsets, fps=float(manifest["fps"]), replay=source_replay)
        if relative_policy:
            from moveanyx.contact.object_relative_contact import coupled_object_warp
            offsets=coupled_object_warp(plan.mesh_root_offsets_actor_cm,task_object_offsets)
            plan=replace(plan,mesh_root_offsets_actor_cm=offsets)
            native_stance_report.update(applied=True,source="shared_horizontal_object_frame",
                scope="Keep original human/prop relationship; per-frame posture correction is source bounded")
        if profiled_interaction and request.use_native_interaction_stances:
            body_height=(1.-plan.source_progress)*endpoint_offsets[0,2]+plan.source_progress*endpoint_offsets[1,2]
            body_height-=_blend_frames(knee_flexion_cm[:,None],plan.source_frames,
                plan.source_blend_frames,plan.source_blend_alpha)[:,0]
            native_stance_report['contact_flexion_cm']=knee_flexion_cm.tolist()
            root_offsets=plan.mesh_root_offsets_actor_cm.copy();root_offsets[:,2]+=body_height
            plan=replace(plan,mesh_root_offsets_actor_cm=root_offsets)
            native_stance_report['planned_body_height_cm']=dict(begin=float(endpoint_offsets[0,2]),end=float(endpoint_offsets[1,2]),
                minimum=float(body_height.min()),maximum=float(body_height.max()),source='material reach planning; floor route unchanged')
            from moveanyx.retarget.material_stance import retime_material_interactions
            plan,task_object_offsets,timing_report=retime_material_interactions(plan,task_object_offsets,
                native_stance_report['arm_comfort']['endpoints'],carry,request.interaction_source_substeps)
            actor_locations=plan.actor_locations_cm
            native_stance_report['interaction_timing']=timing_report
        # Register the authored body to the route floor before asking the feet
        # to correct pose errors. A persistent vertical offset is placement,
        # and solving it by folding each leg during every step distorts gait.
        turns = np.ptp(np.unwrap(np.deg2rad(plan.actor_yaw_degrees))) > 1.e-6
        changes_level = np.ptp(plan.humanoid_ground_route_cm[:, 2]) > 1.e-4
        retain_authored_steps = (
            request.use_authored_straight_steps and request.interaction_type == "carry"
            and request.route_anchor == "object" and not request.native_authored_motion
            and not relative_policy and not profiled_interaction and not turns and not changes_level
        )
        measure_floor = getattr(world.backend, "measure_hoi_nav_authored_floor", None)
        foot_lock_enabled = request.foot_lock_enabled
        preserve_authored_grounding = False
        if (retain_authored_steps and request.foot_grounding_enabled
                and manifest.get("skeletal_replay") and measure_floor is not None):
            if not world.running:
                world.start()
            frames = np.unique(np.linspace(0, len(plan.source_frames) - 1, 15, dtype=int))
            gaps = world._call(lambda: measure_floor(original_source_replay, plan, actor_locations, frames))
            floor_observed = len(gaps) == len(frames) and all(np.isfinite(gap) for _, gap in gaps)
            bias_cm = (max(0.0, -float(np.quantile([gap for _, gap in gaps], .75)))
                       if floor_observed else 0.0)
            root_offsets = plan.mesh_root_offsets_actor_cm.copy()
            root_offsets[:, 2] += bias_cm
            plan = replace(plan, mesh_root_offsets_actor_cm=root_offsets)
            native_stance_report["floor_registration"] = {"body_raise_cm": bias_cm,
                                                           "lower_sole_gaps_cm": gaps}
            slot = manifest["skeletal_replay"].get(plan.track_role, {})
            preserve_authored_grounding = floor_observed and not slot.get("kinematics_file")
            if preserve_authored_grounding:
                # The calibrated authored gait already owns the leg trajectory.
                # Applying the full-body world-anchor solver again can snap back
                # and forth when a previous anchor leaves reach along the route.
                foot_lock_enabled = False
        requested_controller = str(getattr(
            request.humanoid_config, "navigation_controller", "reference_replay",
        ))
        requested_execution_mode = str(getattr(
            request.humanoid_config, "execution_mode", "kinematic_replay",
        ))
        arrival_hold_frames = 0
        arrival_hold_index = -1
        if requested_controller == "twist2_reference":
            hold_seconds = float(getattr(
                request.humanoid_config, "twist2_hoi_arrival_hold_seconds", 0.0,
            ))
            if hold_seconds > 0.0:
                replay_fps = float(manifest["fps"])
                arrival_hold_frames = int(round(hold_seconds * replay_fps))
                remaining = np.linalg.norm(
                    plan.ground_route_cm[:, :2]
                    - np.asarray(request.goal_cm, dtype=float)[:2],
                    axis=1,
                )
                threshold_cm = max(5.0, 0.02 * plan.route_distance_cm)
                candidates = np.flatnonzero(remaining <= threshold_cm)
                if arrival_hold_frames > 0 and len(candidates):
                    arrival_hold_index = int(candidates[0])

                    def insert_hold(values: np.ndarray) -> np.ndarray:
                        return np.concatenate((
                            values[:arrival_hold_index + 1],
                            np.repeat(
                                values[arrival_hold_index:arrival_hold_index + 1],
                                arrival_hold_frames, axis=0,
                            ),
                            values[arrival_hold_index + 1:],
                        ), axis=0)

                    plan = replace(
                        plan,
                        ground_route_cm=insert_hold(plan.ground_route_cm),
                        humanoid_ground_route_cm=insert_hold(
                            plan.humanoid_ground_route_cm
                        ),
                        actor_navigation_route_cm=insert_hold(
                            plan.actor_navigation_route_cm
                        ),
                        mesh_root_offsets_actor_cm=insert_hold(
                            plan.mesh_root_offsets_actor_cm
                        ),
                        desired_centres_cm=insert_hold(plan.desired_centres_cm),
                        actor_locations_cm=insert_hold(plan.actor_locations_cm),
                        actor_yaw_degrees=insert_hold(plan.actor_yaw_degrees),
                        world_root_yaw_degrees=insert_hold(
                            plan.world_root_yaw_degrees
                        ),
                        source_progress=insert_hold(plan.source_progress),
                        source_frames=insert_hold(plan.source_frames),
                        source_blend_frames=insert_hold(plan.source_blend_frames),
                        source_blend_alpha=insert_hold(plan.source_blend_alpha),
                        walking_time_seconds=(
                            plan.walking_time_seconds + hold_seconds
                        ),
                    )
                    actor_locations = insert_hold(actor_locations)
                    task_object_offsets = insert_hold(task_object_offsets)
        output = Path(request.output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        replay = (source_replay if prepare_geometry_before_plan
                  else _task_object_replay(source_replay, output, request))
        task_manifest = (manifest if replay == source_replay else
            json.loads((replay / "g1_replay.json").read_text(encoding="utf-8")))
        task_hand_pose_policy = task_manifest.get("task_hand_pose_policy", "native_or_backend_policy")
        if task_hand_pose_policy == "interaction_grasp_v2" and not (
            request.lower_body_locomotion_animation_asset or request.lower_body_locomotion_target_animation_asset
        ):
            gait = task_manifest.get("interaction_locomotion")
            if task_manifest.get('interaction_lower_body_strategy')=='authored':
                if gait:raise ValueError('Authored lower body cannot also declare replacement locomotion')
            else:
                if not gait:
                    raise ValueError("interaction_grasp_v2 requires an explicit source-directed locomotion profile")
                from moveanyx.retarget.interaction_grasp import profiled_gait_assets
                source_gait, target_gait = profiled_gait_assets(gait, plan.track_role, request.humanoid_config)
                request = replace(request, lower_body_locomotion_animation_asset=source_gait,
                    lower_body_locomotion_target_animation_asset=target_gait,
                    lower_body_locomotion_blend_seconds=float(gait["blend_seconds"]))

        if not world.running:
            world.start()
        backend = world.backend
        sample_approach = getattr(backend, 'sample_hoi_nav_approach_geometry', None)
        if (sample_approach and manifest.get("replay_representation") == "skeletal_mesh"
                and (not relative_policy or getattr(contact_strategy,"loaded_walk_geometry",False))
                and route_anchor_centres is not None and not request.native_authored_motion
                and request.foot_lock_enabled and request.foot_grounding_enabled
                and manifest.get('hoi_nav_phases', {}).get('carry') and not named_track
                and task_hand_pose_policy != 'authored_animation_v1'):
            from moveanyx.hoi.planning.approach import plan_approach
            plan, approach_report = plan_approach(
                plan, manifest, object_transforms, route_anchor_centres, task_object_offsets, actor_locations,
                lambda f: world._call(lambda: sample_approach(replay, embodiment, f, contact_strategy)),
                PairedSkeletalTracks.from_manifest(manifest).grasp_reference_track, source_geometry_only,
                scalar_reader=True, persistent_stance=source_walk is not None)
            native_stance_report['approach'] = approach_report
        np.savez_compressed(
            output / "route_plan.npz",
            selected_stride=np.asarray(() if source_walk is None or source_walk.cycle is None
                                       else source_walk.cycle, dtype=int),
            desired_centres_cm=plan.desired_centres_cm,
            ground_route_cm=plan.ground_route_cm,
            humanoid_ground_route_cm=plan.humanoid_ground_route_cm,
            actor_navigation_route_cm=plan.actor_navigation_route_cm,
            mesh_root_offsets_actor_cm=plan.mesh_root_offsets_actor_cm,
            native_pelvis_centres_cm=(replay_pelvis_centres if replay_pelvis_centres is not None
                                     else np.empty((0,3))),
            actor_locations_cm=plan.actor_locations_cm,
            grounded_actor_locations_cm=actor_locations,
            task_object_offsets_cm=task_object_offsets,
            actor_yaw_degrees=plan.actor_yaw_degrees,
            world_root_yaw_degrees=plan.world_root_yaw_degrees,
            source_progress=plan.source_progress,
            source_frames=plan.source_frames,
            source_blend_frames=plan.source_blend_frames,
            source_blend_alpha=plan.source_blend_alpha,
            source_playback_rate=np.asarray(plan.playback_rate),
            source_authored_speed_cm_s=np.asarray(
                plan.walking_speed_cm_s / plan.playback_rate
            ),
        )
        yield HoiNavPreparation(plan,replay,request)
        strategy_options = {} if contact_strategy is None else {'contact_strategy': contact_strategy}
        if preserve_authored_grounding:
            strategy_options["pickup_foot_plant_enabled"] = request.foot_lock_enabled
        if source_geometry_only and relative_policy:
            # The mechanical target fits the shared task's material anchors.
            # The source SMPL-X body supplies placement and phase timing.
            strategy_options['apply_object_relative_pose'] = False
        actor = _spawn_hoi_nav_actor(
            world, replay, plan.embodiment_name,
            object_physics=request.object_physics.to_payload(),
            humanoid_config=request.humanoid_config,
            lower_body_locomotion_animation_asset=request.lower_body_locomotion_animation_asset,
            lower_body_locomotion_target_animation_asset=request.lower_body_locomotion_target_animation_asset,
            foot_grounding_enabled=request.foot_grounding_enabled,
            foot_lock_enabled=foot_lock_enabled,
            **strategy_options,
        )
        if on_spawn is not None:
            on_spawn(actor,plan,request)
        actor_handed_off = bool(retain_actor)
        locomotion_reference_speed_cm_s = 0.0
        locomotion_forward_yaw_degrees = 0.0
        target_locomotion_forward_yaw_degrees = 0.0
        locomotion_play_rate = request.lower_body_locomotion_play_rate
        has_gait = bool(request.lower_body_locomotion_animation_asset or request.lower_body_locomotion_target_animation_asset)
        if has_gait:
            calibration = world._call(
                lambda: backend.get_hoi_nav_lower_body_locomotion_calibration(actor)
            )
            active_prefix = "target_" if plan.track_role == "target" else ""
            locomotion_reference_speed_cm_s = float(calibration[active_prefix + "reference_speed_cm_s"])
            locomotion_forward_yaw_degrees = float(
                calibration["forward_yaw_degrees"]
            )
            target_locomotion_forward_yaw_degrees = float(
                calibration.get("target_forward_yaw_degrees", 0.0)
            )
            if locomotion_reference_speed_cm_s <= 0.0:
                raise RuntimeError("lower-body locomotion has no authored speed calibration")
            if locomotion_play_rate is None and task_hand_pose_policy == "interaction_grasp_v2":
                locomotion_play_rate = plan.walking_speed_cm_s / locomotion_reference_speed_cm_s
                if not 0.05 <= locomotion_play_rate <= 4.0:
                    raise ValueError("Task speed needs a different calibrated gait; refusing silent speed clipping")
            if locomotion_play_rate is None:
                locomotion_play_rate = float(np.clip(
                    plan.walking_speed_cm_s / locomotion_reference_speed_cm_s,
                    float(calibration[active_prefix + "min_play_rate"]),
                    float(calibration[active_prefix + "max_play_rate"]),
                ))
        if locomotion_play_rate is None:
            locomotion_play_rate = 1.0
        for mount in request.camera_mounts:
            sensor = getattr(mount.sensor, "value", mount.sensor)
            world._call(lambda mount=mount, sensor=sensor:
                backend.attach_hoi_nav_replay_sensor(
                    actor, sensor, embodiment=plan.embodiment_name,
                    view=mount.view, pose=mount.pose,
                ))
        if named_track and replay != source_replay:
            # A custom-object task may create the execution view after planning.
            articulation = articulation_reader(replay, embodiment)
            object_manifest, object_transforms = articulation.manifest, articulation.transforms
        target_offset = np.asarray(object_manifest.get("target_offset_cm", (0., 0., 0.)), dtype=float)
        roles = [str(item.get("role", "g1")) for item in object_manifest.get("target_meshes", ())]
        object_indices = replay_object_indices(object_manifest)
        object_manifest_index = {roles[index]: index for index in object_indices}
        target_visible = [index for index, role in enumerate(roles) if role != "source_object"]
        object_pose_index = {roles[index]: output_index for output_index, index in enumerate(object_indices)}
        if level_grounded_box:
            task_vertices = np.asarray(manifest["target_meshes"][object_manifest_index[task_role]]["vertices"])
            task_box_centre = (task_vertices.min(axis=0)+task_vertices.max(axis=0))*.5
        representation_for = getattr(backend, "get_hoi_nav_replay_representation", None)
        runtime_representation = (
            representation_for(actor) if representation_for is not None
            else getattr(backend, "hoi_nav_replay_representation",
                         manifest.get("replay_representation", "procedural_mesh"))
        )
        articulated_readback = runtime_representation in (
            "g1_qpos_with_object_transforms", "named_articulation_with_object_transforms",
        )
        skeletal = (
            PairedSkeletalTracks.from_manifest(manifest)
            if runtime_representation == "skeletal_mesh" and manifest.get("skeletal_replay") else None
        )
        authored_track = bool(skeletal and not legacy_track)
        active_slot = (manifest.get("skeletal_replay") or {}).get(track_role, {})
        measure_foot_material = foot_lock_enabled and bool(
            profiled_interaction or request.native_authored_motion
            or (skeletal and active_slot.get("kinematics_file")))
        legacy_target_adapter = bool(skeletal and paired_track_uses_legacy_adapter(manifest, "target"))
        max_authored_pelvis_error = 0.0
        if level_grounded_box and not skeletal:
            raise NotImplementedError("Level box support requires a native skeletal replay")
        authoritative_mounts = None
        source_pelvis_mount = None
        if skeletal:
            mount_names = list(manifest["camera_mounts"])
            camera_owners = {"smplx": 0, "g1": 1, "source": 0, "target": 1,
                             skeletal.source_embodiment: 0, skeletal.target_embodiment: 1}
            authoritative_mounts = np.fromfile(
                replay / manifest["camera_mounts_file"], dtype=np.float32,
            ).reshape(int(manifest["frames"]), len(mount_names), 7)
            if skeletal.source_pelvis_mount is not None:
                source_pelvis_mount = mount_names.index(skeletal.source_pelvis_mount)
            elif legacy_track and track_role == "source":
                raise ValueError("The legacy source adapter needs a pelvis calibration mount")
        max_error = 0.0
        max_native_source_root_error = 0.0
        max_skeletal_object_error = 0.0
        ground_initial_reference_object = None
        max_smplx_pelvis_error = 0.0
        max_smplx_object_pelvis_error = 0.0
        max_camera_mount_position_error = 0.0
        max_camera_mount_quaternion_error = 0.0
        camera_mount_position_errors_by_name: dict[str, float] = {}
        camera_mount_position_error_frames_by_name: dict[str, int] = {}
        max_hand_contact_error_cm = 0.0
        max_hand_contact_error_frame = -1
        max_hand_contact_error_key = ""
        max_hand_contact_state: dict[str, Any] = {}
        hand_contact_error_available = False
        hand_driven_object = request.task_object_mesh is not None
        authored_custom_pose = bool(hand_driven_object
            and task_hand_pose_policy == "authored_animation_v1")
        max_object_hand_drive_error_cm = 0.0
        max_bilateral_object_hand_drive_error_cm = 0.0
        bilateral_object_hand_drive_frames = 0
        max_bilateral_object_hand_drive_frame = -1
        max_bilateral_object_hand_drive_state: dict[str, Any] = {}
        max_object_hand_drive_frame = -1
        max_object_hand_drive_state: dict[str, Any] = {}
        object_hand_drive_error_available = False
        hand_driven_object_alignment_passed = False
        minimum_elbow_flexion_degrees = float("inf")
        minimum_elbow_outward_dot = float("inf")
        minimum_elbow_pole_alignment = float("inf")
        minimum_elbow_flexion_frame = -1
        minimum_elbow_outward_frame = -1
        minimum_elbow_flexion_key = ""
        minimum_elbow_outward_key = ""
        minimum_elbow_pole_alignment_frame = -1
        minimum_elbow_pole_alignment_key = ""
        minimum_elbow_state: dict[str, Any] = {}
        elbow_constraint_available = False
        elbow_motion_trace: list[dict[str, Any]] = []
        previous_elbow_flexion_degrees: dict[str, float] = {}
        max_elbow_flexion_step_degrees = 0.0
        max_elbow_flexion_step_frame = -1
        max_elbow_flexion_step_key = ""
        minimum_visible_ankle_z_cm = float("inf")
        support_ankle_z_cm: list[float] = []
        maximum_support_ground_error_cm = 0.0
        max_foot_lock_error_cm = 0.0
        max_foot_lock_error_frame = -1
        max_foot_lock_error_state: dict[str, Any] = {}
        foot_lock_available = False
        foot_lock_active_frames = 0
        foot_lock_side_active_frames = {"left": 0, "right": 0}
        foot_lock_side_capture_counts = {"left": 0, "right": 0}
        foot_lock_side_max_error_cm = {"left": 0.0, "right": 0.0}
        foot_lock_side_locomotion_active_frames = {"left": 0, "right": 0}
        foot_lock_side_locomotion_capture_counts = {"left": 0, "right": 0}
        foot_lock_side_locomotion_constrained_frames = {"left": 0, "right": 0}
        foot_lock_side_locomotion_contact_counts = {"left": 0, "right": 0}
        foot_lock_side_locomotion_max_contact_error_cm = {"left": 0.0, "right": 0.0}
        previous_locomotion_contact = {"left": False, "right": False}
        foot_lock_locomotion_trace: list[dict[str, Any]] = []
        grounded_support_trace: list[dict[str, Any]] = []
        foot_grounding_available = False
        foot_grounding_evaluated_frames = 0
        foot_grounding_accepted_frames = 0
        minimum_grounded_gap_cm = float("inf")
        maximum_grounded_gap_cm = -float("inf")
        foot_grounding_samples: list[dict[str, Any]] = []
        support_contact_frames = 0
        support_unlocked_contact_frames = 0
        max_support_anchor_step_cm = 0.0
        last_locked_anchors: dict[str, np.ndarray] = {}
        dynamic_object_samples = 0
        dynamic_object_force_samples = 0
        dynamic_object_teleport_count = 0
        dynamic_object_filtered_humanoid_colliders = 0
        dynamic_object_active_hand_colliders = 0
        dynamic_object_left_contact_frames = 0
        dynamic_object_right_contact_frames = 0
        dynamic_object_bilateral_contact_frames = 0
        dynamic_object_grasp_acquired_count = 0
        dynamic_object_grasp_released_count = 0
        dynamic_object_grasp_broken_count = 0
        dynamic_object_secondary_grasp_acquired_count = 0
        dynamic_object_secondary_grasp_released_count = 0
        dynamic_object_max_lift_height_cm = 0.0
        dynamic_object_grasp_acquisition_kind = ""
        max_dynamic_object_tracking_error_cm = 0.0
        max_dynamic_object_force_n = 0.0
        max_dynamic_object_torque_nm = 0.0
        dynamic_object_actual_positions_m: list[list[float]] = []
        dynamic_object_reference_positions_m: list[list[float]] = []
        dynamic_object_tracking_errors_cm: list[float] = []
        dynamic_object_forces_n: list[list[float]] = []
        dynamic_object_left_contacts: list[bool] = []
        dynamic_object_right_contacts: list[bool] = []
        dynamic_object_raw_left_contacts: list[bool] = []
        dynamic_object_raw_right_contacts: list[bool] = []
        dynamic_object_grasp_active: list[bool] = []
        dynamic_object_secondary_grasp_active: list[bool] = []
        dynamic_object_lift_heights_cm: list[float] = []
        dynamic_object_contact_forces_n: list[float] = []
        dynamic_object_left_surface_distances_cm: list[float] = []
        dynamic_object_right_surface_distances_cm: list[float] = []
        g1_controllers: set[str] = set()
        g1_execution_modes: set[str] = set()
        g1_twist2_hoi_output_modes: set[str] = set()
        g1_twist2_samples = 0
        g1_dynamic_samples = 0
        g1_kinematic_samples = 0
        g1_policy_solver_used_frames = 0
        g1_direct_root_drive_enabled_frames = 0
        max_g1_direct_root_drive_samples = 0
        max_g1_direct_root_drive_force_n = 0.0
        max_g1_direct_root_drive_torque_nm = 0.0
        max_g1_joint_target_rms_error_rad = 0.0
        max_g1_joint_target_max_error_rad = 0.0
        max_g1_joint_target_commands = 0
        max_g1_twist2_hoi_upper_body_blend = 0.0
        max_g1_twist2_action_rms = 0.0
        max_g1_twist2_locomotion_blend = 0.0
        max_g1_root_tracking_error_cm = 0.0
        minimum_g1_root_height_cm = float("inf")
        g1_fallen_frames = 0
        max_g1_root_writes_during_replay = 0
        g1_actual_root_positions_m: list[list[float]] = []
        g1_reference_root_positions_m: list[list[float]] = []
        g1_actual_root_velocities_m_s: list[list[float]] = []
        g1_reference_root_velocities_m_s: list[list[float]] = []
        g1_actual_root_yaw_degrees: list[float] = []
        g1_reference_root_yaw_degrees: list[float] = []
        g1_joint_target_rms_errors_rad: list[float] = []
        g1_joint_target_max_errors_rad: list[float] = []
        g1_joint_target_command_counts: list[int] = []
        g1_direct_root_drive_forces_n: list[list[float]] = []
        g1_direct_root_drive_torques_nm: list[list[float]] = []
        camera_mount_sources: dict[str, str] = {}
        camera_mounts_passed = True
        visibility_passed = True
        skeletal_state_passed = True
        skeletal_samples: list[dict[str, Any]] = []
        object_contact_trace: list[dict[str, Any]] = []
        skeletal_extra = None
        skeletal_extra_error = None
        if request.extra_hand and skeletal and task_hand_pose_policy == "carry_grasp_v1":
            from moveanyx.hoi.skeletal_extra import SkeletalExtraCapture
            try:
                skeletal_extra = world._call(lambda: SkeletalExtraCapture(actor, track_role,
                                                                          output / "skeletal_extra"))
            except (AttributeError, ValueError, RuntimeError, OSError) as error:
                skeletal_extra_error = str(error)
        diagnostic_frames = {0, len(actor_locations) // 2, len(actor_locations) - 1}
        carry_indices = np.flatnonzero(
            (plan.source_progress > 0.0) & (plan.source_progress < 1.0)
        )
        # For object transport the actor transform cancels the clip's own
        # translation. It can stay still for an entire walking sequence.
        motion_path = plan.humanoid_ground_route_cm if carry_phase_follows_distance else actor_locations
        locomotion_start, locomotion_end = _motion_destination_span(motion_path)
        make_ground_support = getattr(backend, "make_hoi_nav_ground_support", None)
        # On a level straight carry, the native sole lock can use the authored
        # swing directly. Synthesizing recovery steps there can chase a stale
        # landing and drag both feet behind the translating pelvis.
        transport_travel = grounded_interaction or (profiled_interaction and not request.native_authored_motion) or (
            request.interaction_type == "carry" and request.route_anchor == "object"
            and not request.native_authored_motion and not retain_authored_steps)
        if (locomotion_start >= 0 and make_ground_support is not None
                and transport_travel
                and (not relative_policy or request.interaction_type == "carry")
                and not source_geometry_only and request.foot_grounding_enabled and foot_lock_enabled):
            ground_support = world._call(lambda: make_ground_support(
                actor, carry_transport=transport_travel, allow_short_recovery=transport_travel))
        else:
            ground_support = None
        ground_support_options = {} if ground_support is None else {"ground_support": ground_support}
        locomotion_blend_frames = int(round(
            request.lower_body_locomotion_blend_seconds
            * float(manifest.get("fps", 30.0))
        ))
        previous_source_blend_alpha = 0.0
        object_appearance_report = None
        humanoid_appearance_report = None
        try:
            native_calibration=getattr(backend,'get_hoi_nav_object_relative_calibration',None)
            if relative_policy and native_calibration is not None:
                calibration=world._call(lambda:native_calibration(actor))
                if calibration:task_manifest['object_relative_native_contacts']=calibration
            if request.humanoid_appearance is not None:
                humanoid_appearance_report = world._call(lambda: backend.set_hoi_nav_humanoid_appearance(
                    actor, request.humanoid_appearance))
            if request.object_appearance is not None:
                object_appearance_report = world._call(lambda: backend.set_hoi_nav_object_appearance(
                    actor, request.object_appearance,
                    role=task_role))
            for frame, (source_frame, blend_frame, blend_alpha, location,
                        route_location, object_offset, mesh_root_offset,
                        yaw_degrees) in enumerate(zip(
                plan.source_frames, plan.source_blend_frames,
                plan.source_blend_alpha, actor_locations, plan.ground_route_cm,
                task_object_offsets,
                plan.mesh_root_offsets_actor_cm,
                plan.actor_yaw_degrees,
                strict=True,
            )):
                # The prop can stop before the carrier has finished the step.
                # Keep the same support history through pickup and set-down.
                if (not ((profiled_interaction or ground_support is not None
                        or request.retain_foot_state_during_blends) and foot_lock_enabled)
                        and frame > 0 and previous_source_blend_alpha > 1.0e-6
                        and float(blend_alpha) <= 1.0e-6
                        and hasattr(backend, "reset_hoi_nav_replay_foot_lock_state")):
                    world._call(lambda:
                        backend.reset_hoi_nav_replay_foot_lock_state(actor))
                previous_source_blend_alpha = float(blend_alpha)
                if hasattr(backend, "set_hoi_nav_replay_task_offset"):
                    world._call(lambda object_offset=object_offset:
                        backend.set_hoi_nav_replay_task_offset(
                            actor, tuple(object_offset),
                        ))
                elif not np.allclose(object_offset, 0.0, atol=1e-6):
                    raise NotImplementedError(
                        "backend cannot apply independent HoiNav task-object height"
                    )
                if hasattr(backend, "set_hoi_nav_replay_root_offset"):
                    world._call(lambda mesh_root_offset=mesh_root_offset:
                        backend.set_hoi_nav_replay_root_offset(
                            actor, plan.embodiment_name,
                            tuple(mesh_root_offset),
                        ))
                elif not np.allclose(mesh_root_offset, 0.0, atol=1e-6):
                    raise NotImplementedError(
                        "backend cannot compensate HoiNav structural-root motion"
                    )
                locomotion_time_seconds = 0.0
                locomotion_alpha = 0.0
                if has_gait:
                    locomotion_time_seconds, locomotion_alpha = (
                        _locomotion_transition_sample(
                            frame, locomotion_start, locomotion_end,
                            locomotion_blend_frames,
                            float(manifest.get("fps", 30.0)),
                            locomotion_play_rate,
                        )
                    )
                effective_locomotion_blend_alpha = (
                    locomotion_alpha * request.lower_body_locomotion_blend_weight
                )
                # The load and the hips travel different arcs around a corner.
                # Keep the prescribed object route in the object trace.
                step_location = plan.humanoid_ground_route_cm[frame] if ground_support is not None else route_location
                state = world._call(lambda source_frame=source_frame, blend_frame=blend_frame, blend_alpha=blend_alpha, location=location, route_location=step_location, yaw_degrees=yaw_degrees, locomotion_time_seconds=locomotion_time_seconds, effective_locomotion_blend_alpha=effective_locomotion_blend_alpha:
                    backend.set_hoi_nav_replay_blend(
                        actor, float(source_frame), float(blend_frame),
                        float(blend_alpha), location_cm=tuple(location),
                        yaw_degrees=float(yaw_degrees),
                        route_location_cm=tuple(route_location),
                        lower_body_locomotion_time_seconds=locomotion_time_seconds,
                        lower_body_locomotion_blend_alpha=effective_locomotion_blend_alpha,
                        embodiment=plan.embodiment_name,
                        delta_seconds=1.0 / float(manifest.get("fps", 30.0)),
                        foot_grounding_enabled=request.foot_grounding_enabled,
                        **ground_support_options,
                        **({"level_grounded_box": True} if level_grounded_box else {}),
                    ))
                if ground_support is not None and locomotion_start - 1 <= frame <= locomotion_end:
                    observer = getattr(getattr(ground_support, "support", None), "observe_pose", None)
                    if observer is not None:
                        observer(state, ground_support.pose_prefix)
                if state.get('object_relative_error'):
                    raise ValueError('Native object-relative contact failed: '+state['object_relative_error'])
                trace_role = task_role
                trace_prefix = "target" if articulated_readback else plan.track_role
                trace_index = object_pose_index.get(trace_role, -1)
                public_trace_poses = _public_object_poses_from_state(
                    state, object_pose_index=object_pose_index,
                    location_cm=location, yaw_degrees=yaw_degrees,
                )
                trace_pose = None
                if (public_trace_poses.ndim == 2 and public_trace_poses.shape[1] == 7
                        and 0 <= trace_index < len(public_trace_poses)
                        and np.isfinite(public_trace_poses[trace_index]).all()):
                    trace_pose = public_trace_poses[trace_index].tolist()
                task_object_latches = state.get("task_object_latches", ())
                selected_latch = next((
                    latch for latch in task_object_latches
                    if isinstance(latch, Mapping)
                    and str(latch.get("role", "")).lower() == trace_role
                ), {})
                object_contact_trace.append({
                    "third_person_mount_frame": state.get("third_person_mount_frame"),
                    "camera_mount_relative_poses": state.get("camera_mount_relative_poses"),
                    "camera_mount_bindings": state.get("camera_mount_bindings"),
                    "ground_palm_contact_mode": state.get("ground_palm_contact_mode"),
                    "task_hand_pose_policy": state.get("task_hand_pose_policy"),
                    "task_object_hand_driven": state.get("task_object_hand_driven"),
                    "hinge_limits": {
                        key: value for key, value in state.items()
                        if "_elbow_" in key or "_knee_" in key
                        if key.endswith(("_signed_flexion_degrees", "_limit_excess_degrees", "_flexion_step_degrees"))
                    },
                    "authored_upper_body_audit": state.get(f"{trace_prefix}_authored_upper_body_audit"),
                    "authored_pose_fidelity": state.get("authored_pose_fidelity"),
                    "ground_contact_pose_audit": state.get("ground_contact_pose_audit"),
                    "object_relative_base_pelvis_actor_cm":state.get('object_relative_base_pelvis_actor_cm'),
                    "object_relative_expected_pelvis_actor_cm":state.get('object_relative_expected_pelvis_actor_cm'),
                    "object_relative_input_root_actor_cm":state.get('object_relative_input_root_actor_cm'),
                    "uncorrected_source_pelvis":state.get('uncorrected_source_pelvis'),
                    "uncorrected_target_pelvis":state.get('uncorrected_target_pelvis'),
                    "uncorrected_carry_ankles_cm": state.get("uncorrected_carry_ankles_cm"),
                    "object_relative_surface_measurement":state.get('object_relative_surface_measurement'),
                    "ground_contact_readback": state.get("ground_contact_readback"),
                    "object_relative_native_contacts": state.get("object_relative_native_contacts"),
                    "anatomical_offset_change_cm": state.get(f"{trace_prefix}_anatomical_offset_change_cm"),
                    "anatomical_offset_worst_bone": state.get(f"{trace_prefix}_anatomical_offset_worst_bone"),
                    "anatomical_scale_change": state.get(f"{trace_prefix}_anatomical_scale_change"),
                    "source_palm_torso_correction_degrees": state.get("source_palm_torso_correction_degrees"),
                    "source_palm_torso_step_degrees": state.get("source_palm_torso_step_degrees"),
                    "authored_hand_pose_audit": {key: value for key,value in state.items()
                        if key.startswith((f"{trace_prefix}_left_authored_hand_", f"{trace_prefix}_right_authored_hand_"))},
                    "palm_contact_audit": {key: value for key,value in state.items()
                        if key.startswith((f"{trace_prefix}_left_palm_patch_", f"{trace_prefix}_right_palm_patch_"))},
                    "hand_surface_audit": {
                        key: value for key, value in state.items()
                        if key.startswith((f"{trace_prefix}_left_hand_surface_",
                                           f"{trace_prefix}_right_hand_surface_"))
                    },
                    "grounded_object_interaction": state.get("grounded_object_interaction"),
                    "frame": frame,
                    "source_frame": float(source_frame),
                    "lower_body_locomotion_blend_alpha": float(state.get(
                        "lower_body_locomotion_blend_alpha",
                        effective_locomotion_blend_alpha,
                    )),
                    "source_locomotion_phase_offset_seconds": float(state.get(
                        "source_locomotion_phase_offset_seconds", 0.0)),
                    "target_locomotion_phase_offset_seconds": float(state.get(
                        "target_locomotion_phase_offset_seconds", 0.0)),
                    "source_locomotion_phase_match_cost": float(state.get(
                        "source_locomotion_phase_match_cost", 0.0)),
                    "target_locomotion_phase_match_cost": float(state.get(
                        "target_locomotion_phase_match_cost", 0.0)),
                    "blend_frame": float(blend_frame),
                    "blend_alpha": float(blend_alpha),
                    "actor_location_cm": list(map(float, location)),
                    "route_location_cm": list(map(float, route_location)),
                    "actor_yaw_degrees": float(yaw_degrees),
                    "source_pelvis": state.get("source_pelvis"),
                    "target_pelvis": state.get("target_pelvis"),
                    "source_root_reach_offset_actor": state.get(
                        "source_root_reach_offset_actor"),
                    "target_root_reach_offset_actor": state.get(
                        "target_root_reach_offset_actor"),
                    "source_navigation_root_offset_actor": state.get(
                        "source_navigation_root_offset_actor"),
                    "target_navigation_root_offset_actor": state.get(
                        "target_navigation_root_offset_actor"),
                    "target_torso_reach_deviation_degrees": float(state.get(
                        "target_torso_reach_deviation_degrees", 0.0)),
                    "target_torso_object_clearance_cm": float(state.get(
                        "target_torso_object_clearance_cm", 0.0)),
                    "source_head": state.get("source_head"),
                    "source_spine1": state.get("source_spine1"),
                    "source_neck": state.get("source_neck"),
                    "source_left_hip": state.get("source_left_hip"),
                    "source_right_hip": state.get("source_right_hip"),
                    "source_left_knee": state.get("source_left_knee"),
                    "source_right_knee": state.get("source_right_knee"),
                    "source_left_ankle": state.get("source_left_ankle"),
                    "source_right_ankle": state.get("source_right_ankle"),
                    **{f"{track}_pickup_{field}": state.get(f"{track}_pickup_{field}", default)
                       for track in ("source", "target")
                       for field, default in (
                           ("foot_plant_captured", False), ("foot_plant_released", False),
                           ("foot_plant_active", False), ("foot_plant_release_alpha", 0.0),
                           ("left_ankle_anchor_world", None), ("right_ankle_anchor_world", None),
                           ("left_foot_plant_error_cm", 0.0), ("right_foot_plant_error_cm", 0.0),
                           ("left_stationary", False), ("right_stationary", False),
                       )},
                    "source_anatomical_translation_change_cm": state.get("source_anatomical_translation_change_cm"),
                    "target_anatomical_translation_change_cm": state.get("target_anatomical_translation_change_cm"),
                    "source_left_shoulder": state.get("source_left_shoulder"),
                    "source_right_shoulder": state.get("source_right_shoulder"),
                    "source_left_elbow": state.get("source_left_elbow"),
                    "source_right_elbow": state.get("source_right_elbow"),
                    "source_left_wrist": state.get("source_left_wrist"),
                    "source_right_wrist": state.get("source_right_wrist"),
                    **{key: state.get(key) for key in (
                        "target_head", "target_torso", "target_torso_correction_step_degrees",
                        "target_left_wrist_extra_bend_degrees", "target_right_wrist_extra_bend_degrees")},
                    **{f"{track}_{key}": state.get(f"{track}_{key}") for track in ("source", "target") for key in (
                        "left_palm_frame", "right_palm_frame", "hand_orientation_mode",
                        "left_source_grip_frame", "right_source_grip_frame")},
                    "target_left_shoulder": state.get("target_left_shoulder"),
                    "target_right_shoulder": state.get("target_right_shoulder"),
                    "target_left_solver_shoulder": state.get("target_left_solver_shoulder"),
                    "target_right_solver_shoulder": state.get("target_right_solver_shoulder"),
                    "target_left_elbow": state.get("target_left_elbow"),
                    "target_right_elbow": state.get("target_right_elbow"),
                    "target_left_hip": state.get("target_left_hip"),
                    "target_right_hip": state.get("target_right_hip"),
                    "target_left_knee": state.get("target_left_knee"),
                    "target_right_knee": state.get("target_right_knee"),
                    "target_left_ankle": state.get("target_left_ankle"),
                    "target_right_ankle": state.get("target_right_ankle"),
                    "target_left_wrist": state.get("target_left_wrist"),
                    "target_right_wrist": state.get("target_right_wrist"),
                    "object_pose_cm_quat_xyzw": trace_pose,
                    **{f"{side}_grasp_closure_{field}": state.get(
                        f"{trace_prefix}_{side}_grasp_closure_{field}")
                       for side in ("left", "right")
                       for field in ("active", "error_cm", "contact_world", "anchor_world", "measurement")},
                    "left_hand_contact_alpha": float(state.get(
                        f"{trace_prefix}_left_hand_contact_alpha", 0.0)),
                    "right_hand_contact_alpha": float(state.get(
                        f"{trace_prefix}_right_hand_contact_alpha", 0.0)),
                    "left_hand_contact_error_cm": float(state.get(
                        f"{trace_prefix}_left_hand_contact_error_cm", 0.0)),
                    "right_hand_contact_error_cm": float(state.get(
                        f"{trace_prefix}_right_hand_contact_error_cm", 0.0)),
                    "left_hand_contact_error_actor": state.get(
                        f"{trace_prefix}_left_hand_contact_error_actor"),
                    "right_hand_contact_error_actor": state.get(
                        f"{trace_prefix}_right_hand_contact_error_actor"),
                    "left_hand_surface_distance_cm": float(state.get(
                        f"{trace_prefix}_left_hand_surface_distance_cm", 0.0)),
                    "right_hand_surface_distance_cm": float(state.get(
                        f"{trace_prefix}_right_hand_surface_distance_cm", 0.0)),
                    "object_hand_drive_alpha": float(state.get(
                        f"{trace_prefix}_object_hand_drive_alpha", 0.0)),
                    "object_hand_drive_error_cm": float(state.get(
                        f"{trace_prefix}_object_hand_drive_error_cm", 0.0)),
                    "source_grip_contact_started": bool(state.get(
                        "source_grip_contact_started", False)),
                    "source_grip_contact_sample": float(state.get(
                        "source_grip_contact_sample", -1.0)),
                    "authored_object_motion_active": bool(selected_latch.get(
                        "authored_object_motion_active", False)),
                    "authored_motion_start_sample": float(selected_latch.get(
                        "authored_motion_start_sample", -1.0)),
                    "authored_motion_stop_sample": float(selected_latch.get(
                        "authored_motion_stop_sample", -1.0)),
                    "temporal_grip_alpha": float(selected_latch.get(
                        "temporal_grip_alpha", 0.0)),
                    "authored_displacement_cm": float(selected_latch.get(
                        "authored_displacement_cm", 0.0)),
                    "authored_turn_degrees": float(selected_latch.get(
                        "authored_turn_degrees", 0.0)),
                    "hand_drive_acquired": bool(selected_latch.get(
                        "hand_drive_acquired", False)),
                    "task_object_latches": task_object_latches,
                    "source_left_object_anchor_local": state.get(
                        "source_left_object_anchor_local"),
                    "source_right_object_anchor_local": state.get(
                        "source_right_object_anchor_local"),
                    "target_left_object_anchor_local": state.get(
                        "target_left_object_anchor_local"),
                    "target_right_object_anchor_local": state.get(
                        "target_right_object_anchor_local"),
                    "all_object_poses_cm_quat_xyzw": public_trace_poses.tolist(),
                    "source_left_hand_contact_alpha": float(state.get(
                        "source_left_hand_contact_alpha", 0.0)),
                    "source_right_hand_contact_alpha": float(state.get(
                        "source_right_hand_contact_alpha", 0.0)),
                    "target_left_hand_contact_alpha": float(state.get(
                        "target_left_hand_contact_alpha", 0.0)),
                    "target_right_hand_contact_alpha": float(state.get(
                        "target_right_hand_contact_alpha", 0.0)),
                    "source_left_hand_surface_distance_cm": float(state.get(
                        "source_left_hand_surface_distance_cm", 0.0)),
                    "source_right_hand_surface_distance_cm": float(state.get(
                        "source_right_hand_surface_distance_cm", 0.0)),
                    "target_left_hand_surface_distance_cm": float(state.get(
                        "target_left_hand_surface_distance_cm", 0.0)),
                    "target_right_hand_surface_distance_cm": float(state.get(
                        "target_right_hand_surface_distance_cm", 0.0)),
                    "source_object_hand_drive_alpha": float(state.get(
                        "source_object_hand_drive_alpha", 0.0)),
                    "target_object_hand_drive_alpha": float(state.get(
                        "target_object_hand_drive_alpha", 0.0)),
                })
                grounding = state.get("foot_grounding", {})
                if ground_support is not None:
                    planned = grounding.get("planned_support") or "left"
                    foot_states = {foot["side"]: foot for foot in grounding.get("feet", ())}
                    available = [planned, "right" if planned == "left" else "left"]
                    support, error, settling = planned, None, False
                    for side in available:
                        foot = foot_states.get(side, {})
                        plant = foot.get("plant", {})
                        landing = foot.get("landing", {})
                        if plant.get("locked"):
                            support, error, settling = side, plant.get("position_error_cm"), False
                            break
                        if not settling and landing.get("active") and "actual_contact_error_xy_cm" in landing:
                            support, error, settling = side, landing["actual_contact_error_xy_cm"], True
                    gaps = []
                    for side in ("left", "right"):
                        foot = foot_states.get(side, {})
                        hit = foot.get("after_ground_hit", foot.get("ground_hit", False))
                        gaps.append(foot.get("after_gap_cm", float("nan")) if hit else float("nan"))
                    material = foot_states.get(support, {}).get("landing", {})
                    grounded_support_trace.append(dict(
                        frame=frame, foot=support, preferred_foot=planned, settling=settling,
                        anchor_error_cm=error, sole_step_cm=ground_support.measure_step(state),
                        # Match the profiled motion's sole-length-scaled continuity limit.
                        sole_step_limit_cm=130. * .06 * ground_support.sole_length_cm / float(manifest["fps"]),
                        pelvis_correction_cm=ground_support.pelvis_correction_cm,
                        pelvis_shift_cm=grounding.get("transport_pelvis_shift_cm"),
                        stance_reach_demand_cm=grounding.get("transport_reach_demand_cm"),
                        material_vertex=material.get("vertex"),
                        material_anchor_world_cm=material.get("contact_world"),
                        material_point_world_cm=material.get("actual_contact_world"),
                        material_xy_drift_cm=material.get("actual_contact_error_xy_cm"),
                        sole_gap_cm=gaps,
                        swing_settling=bool(grounding.get("transport_swing_settling")),
                        swing_target_cm=grounding.get("carry_swing_target_cm"),
                        landing_reach=grounding.get("landing_reach"),
                        swing_redirected=grounding.get("carry_swing_redirected"),
                        heel_gap_cm=[foot_states.get(side, {}).get("heel_gap_cm") for side in ("left", "right")],
                        toe_gap_cm=[foot_states.get(side, {}).get("toe_gap_cm") for side in ("left", "right")],
                    ))
                if measure_foot_material and object_contact_trace:
                    # Preserve final displayed contact geometry for the same public
                    # validation used by captured replays. Active flags alone cannot
                    # prove a grounded, stationary foot or rolling material point.
                    object_contact_trace[-1]["foot_grounding"] = grounding
                if isinstance(grounding, dict) and grounding.get("correction_supported"):
                    in_locomotion = locomotion_start <= frame <= locomotion_end
                    foot_grounding_available = True
                    foot_grounding_evaluated_frames += 1
                    if grounding.get("foot_lock_accepted", True):
                        foot_grounding_accepted_frames += 1
                    for foot in grounding.get("feet", ()):
                        if not isinstance(foot, dict):
                            continue
                        gap = float(foot.get("after_gap_cm", float("nan")))
                        if math.isfinite(gap):
                            minimum_grounded_gap_cm = min(minimum_grounded_gap_cm, gap)
                            maximum_grounded_gap_cm = max(maximum_grounded_gap_cm, gap)
                        plant = foot.get("plant", {})
                        if not isinstance(plant, dict):
                            continue
                        locked = bool(plant.get("locked", False))
                        full_lock = bool(plant.get("full_lock_applied", False))
                        side = str(foot.get("side", "")).lower()
                        landing = foot.get("landing", {})
                        landing_active = bool(
                            isinstance(landing, dict) and landing.get("active", False)
                        )
                        accepted = bool(grounding.get("foot_lock_accepted", True))
                        constrained = bool(accepted and (full_lock or landing_active))
                        if in_locomotion and side in previous_locomotion_contact:
                            if constrained:
                                foot_lock_side_locomotion_constrained_frames[side] += 1
                                if not previous_locomotion_contact[side]:
                                    foot_lock_side_locomotion_contact_counts[side] += 1
                                if isinstance(landing, dict):
                                    contact_error = float(landing.get(
                                        "candidate_contact_error_xy_cm", 0.0,
                                    ))
                                    if math.isfinite(contact_error):
                                        foot_lock_side_locomotion_max_contact_error_cm[side] = max(
                                            foot_lock_side_locomotion_max_contact_error_cm[side],
                                            contact_error,
                                        )
                            previous_locomotion_contact[side] = constrained
                        if side in foot_lock_side_capture_counts and bool(
                            plant.get("captured_this_update", False)
                        ):
                            foot_lock_side_capture_counts[side] += 1
                            if in_locomotion:
                                foot_lock_side_locomotion_capture_counts[side] += 1
                        if locked:
                            support_contact_frames += 1
                            if not full_lock:
                                support_unlocked_contact_frames += 1
                        if full_lock:
                            foot_lock_available = True
                            foot_lock_active_frames += 1
                            if side in foot_lock_side_active_frames:
                                foot_lock_side_active_frames[side] += 1
                                if in_locomotion:
                                    foot_lock_side_locomotion_active_frames[side] += 1
                            if math.isfinite(gap):
                                support_ankle_z_cm.append(gap)
                                maximum_support_ground_error_cm = max(
                                    maximum_support_ground_error_cm, abs(gap),
                                )
                            foot_error = float(plant.get(
                                "position_error_cm", float("inf")
                            ))
                            if side in foot_lock_side_max_error_cm:
                                foot_lock_side_max_error_cm[side] = max(
                                    foot_lock_side_max_error_cm[side], foot_error,
                                )
                            if foot_error > max_foot_lock_error_cm:
                                max_foot_lock_error_cm = foot_error
                                max_foot_lock_error_frame = frame
                                max_foot_lock_error_state = dict(grounding)
                            anchor = np.asarray(
                                plant.get("anchor_position_world", ()), dtype=float,
                            )
                            previous_anchor = last_locked_anchors.get(side)
                            if anchor.shape == (3,) and previous_anchor is not None:
                                max_support_anchor_step_cm = max(
                                    max_support_anchor_step_cm,
                                    float(np.linalg.norm(anchor - previous_anchor)),
                                )
                            if anchor.shape == (3,):
                                last_locked_anchors[side] = anchor
                        else:
                            last_locked_anchors.pop(str(foot.get("side", "")), None)
                    # Keep a compact, frame-aligned trace even when horizontal
                    # foot lock is disabled and therefore no plant object exists.
                    # This distinguishes a locomotion seam from a vertical
                    # grounding failure without inflating result.json with the
                    # complete solver state on every frame.
                    if object_contact_trace:
                        object_contact_trace[-1]["foot_grounding_trace"] = {
                            str(foot.get("side", "")).lower(): {
                                "before_gap_cm": float(foot.get(
                                    "before_gap_cm", float("nan"))),
                                "after_gap_cm": float(foot.get(
                                    "after_gap_cm", float("nan"))),
                                "applied_offset_cm": float(foot.get(
                                    "applied_offset_cm", 0.0)),
                                "heel_gap_cm": foot.get("heel_gap_cm"),
                                "forefoot_gap_cm": foot.get("forefoot_gap_cm"),
                                "heel_world": foot.get("heel_world"),
                                "forefoot_world": foot.get("forefoot_world"),
                            }
                            for foot in grounding.get("feet", ())
                            if isinstance(foot, dict)
                            and str(foot.get("side", "")).lower()
                            in ("left", "right")
                        }
                    if frame in diagnostic_frames:
                        foot_grounding_samples.append({
                            "frame": frame, "state": grounding,
                        })
                    if in_locomotion:
                        compact_feet: dict[str, Any] = {}
                        for foot in grounding.get("feet", ()):
                            if not isinstance(foot, dict):
                                continue
                            side = str(foot.get("side", "")).lower()
                            plant = foot.get("plant", {})
                            landing = foot.get("landing", {})
                            if side not in ("left", "right") or not isinstance(plant, dict):
                                continue
                            compact_feet[side] = {
                                "locked": bool(plant.get("locked", False)),
                                "full_lock_applied": bool(plant.get("full_lock_applied", False)),
                                "captured": bool(plant.get("captured_this_update", False)),
                                "releasing": bool(plant.get("releasing", False)),
                                "reason": str(plant.get("reason", "")),
                                "raw_gap_velocity_cm_s": float(plant.get(
                                    "raw_gap_velocity_cm_s", float("nan"),
                                )),
                                "raw_toe_down_velocity_degrees_s": float(plant.get(
                                    "raw_toe_down_velocity_degrees_s", float("nan"),
                                )),
                                "heel_lift_signal": bool(plant.get("heel_lift_signal", False)),
                                "raw_gap_cm": float(foot.get("before_gap_cm", float("nan"))),
                                "grounded_gap_cm": float(foot.get("after_gap_cm", float("nan"))),
                                "raw_horizontal_speed_cm_s": float(plant.get(
                                    "raw_actor_local_horizontal_speed_cm_s", float("nan"),
                                )),
                                "landing": {
                                    "active": bool(landing.get("active", False)),
                                    "ready": bool(landing.get("ready_for_full_plant", False)),
                                    "started": bool(landing.get("started_this_update", False)),
                                    "cancelled": bool(landing.get("cancelled_this_update", False)),
                                    "cancel_reason": str(landing.get("cancel_reason", "")),
                                    "seconds": float(landing.get("seconds", 0.0)),
                                    "stable_seconds": float(landing.get("stable_seconds", 0.0)),
                                    "contact_error_xy_cm": float(landing.get(
                                        "candidate_contact_error_xy_cm", float("nan"),
                                    )),
                                    "ankle_vertical_speed_cm_s": float(landing.get(
                                        "raw_world_ankle_height_velocity_cm_s", float("nan"),
                                    )),
                                } if isinstance(landing, dict) else {},
                            }
                        foot_lock_locomotion_trace.append({
                            "frame": frame,
                            "source_frame": float(source_frame),
                            "source_blend_frame": float(blend_frame),
                            "source_blend_alpha": float(blend_alpha),
                            "lower_body_locomotion_blend_alpha": effective_locomotion_blend_alpha,
                            "route_progress": float(plan.source_progress[frame]),
                            "rollback_reason": str(grounding.get("rollback_reason", "")),
                            "foot_lock_accepted": bool(grounding.get("foot_lock_accepted", True)),
                            "full_body": grounding.get("full_body", {}),
                            "planned_support": grounding.get("planned_support"),
                            "feet": compact_feet,
                        })
                controller = str(state.get("g1_controller", ""))
                if controller:
                    g1_controllers.add(controller)
                execution_mode = str(state.get("g1_execution_mode", ""))
                if execution_mode:
                    g1_execution_modes.add(execution_mode)
                g1_policy_solver_used_frames += int(bool(
                    state.get("g1_policy_solver_used", False)
                ))
                if execution_mode == "kinematic_replay":
                    g1_kinematic_samples += 1
                if execution_mode in {"kinematic_replay", "position_target"}:
                    max_g1_root_tracking_error_cm = max(
                        max_g1_root_tracking_error_cm,
                        100.0 * float(state.get("g1_root_tracking_error_m", 0.0)),
                    )
                    minimum_g1_root_height_cm = min(
                        minimum_g1_root_height_cm,
                        100.0 * float(state.get("g1_root_height_m", 0.0)),
                    )
                    if bool(state.get(
                        "g1_fall_check_applicable",
                        execution_mode == "position_target",
                    )):
                        g1_fallen_frames += int(bool(state.get("g1_fallen", False)))
                    max_g1_root_writes_during_replay = max(
                        max_g1_root_writes_during_replay,
                        int(state.get("g1_root_writes_during_replay", 0)),
                    )
                    max_g1_joint_target_commands = max(
                        max_g1_joint_target_commands,
                        int(state.get("g1_joint_target_commands", 0)),
                    )
                    rms_error = state.get("g1_joint_target_rms_error_rad")
                    if rms_error is not None:
                        g1_joint_target_rms_errors_rad.append(float(rms_error))
                        max_g1_joint_target_rms_error_rad = max(
                            max_g1_joint_target_rms_error_rad, float(rms_error),
                        )
                    max_error_rad = state.get("g1_joint_target_max_error_rad")
                    if max_error_rad is not None:
                        g1_joint_target_max_errors_rad.append(float(max_error_rad))
                        max_g1_joint_target_max_error_rad = max(
                            max_g1_joint_target_max_error_rad, float(max_error_rad),
                        )
                    g1_joint_target_command_counts.append(int(
                        state.get("g1_joint_target_commands", 0)
                    ))
                    for key, target in (
                        ("g1_actual_root_position_m", g1_actual_root_positions_m),
                        ("g1_reference_root_position_m", g1_reference_root_positions_m),
                        ("g1_actual_root_velocity_m_s", g1_actual_root_velocities_m_s),
                        ("g1_reference_root_velocity_m_s", g1_reference_root_velocities_m_s),
                    ):
                        value = np.asarray(state.get(key, ()), dtype=float)
                        if value.shape == (3,):
                            target.append(value.tolist())
                    g1_actual_root_yaw_degrees.append(float(
                        state.get("g1_actual_root_yaw_degrees", 0.0)
                    ))
                    g1_reference_root_yaw_degrees.append(float(
                        state.get("g1_reference_root_yaw_degrees", 0.0)
                    ))
                if execution_mode == "position_target":
                    g1_dynamic_samples += 1
                    g1_direct_root_drive_enabled_frames += int(bool(
                        state.get("g1_direct_root_drive_enabled", False)
                    ))
                    max_g1_direct_root_drive_samples = max(
                        max_g1_direct_root_drive_samples,
                        int(state.get("g1_direct_root_drive_samples", 0)),
                    )
                    root_force = np.asarray(
                        state.get("g1_direct_root_drive_force_n", ()), dtype=float,
                    )
                    if root_force.shape == (3,):
                        g1_direct_root_drive_forces_n.append(root_force.tolist())
                        max_g1_direct_root_drive_force_n = max(
                            max_g1_direct_root_drive_force_n,
                            float(np.linalg.norm(root_force)),
                        )
                    root_torque = np.asarray(
                        state.get("g1_direct_root_drive_torque_nm", ()), dtype=float,
                    )
                    if root_torque.shape == (3,):
                        g1_direct_root_drive_torques_nm.append(root_torque.tolist())
                        max_g1_direct_root_drive_torque_nm = max(
                            max_g1_direct_root_drive_torque_nm,
                            float(np.linalg.norm(root_torque)),
                        )
                if controller == "twist2_reference":
                    g1_twist2_samples += 1
                    output_mode = str(state.get(
                        "g1_twist2_hoi_output_mode", "full_body_policy",
                    ))
                    if output_mode:
                        g1_twist2_hoi_output_modes.add(output_mode)
                    max_g1_twist2_hoi_upper_body_blend = max(
                        max_g1_twist2_hoi_upper_body_blend,
                        float(state.get(
                            "g1_twist2_hoi_upper_body_blend", 0.0,
                        )),
                    )
                    max_g1_twist2_action_rms = max(
                        max_g1_twist2_action_rms,
                        float(state.get("g1_twist2_action_rms", 0.0)),
                    )
                    max_g1_twist2_locomotion_blend = max(
                        max_g1_twist2_locomotion_blend,
                        float(state.get("g1_twist2_locomotion_blend", 0.0)),
                    )
                for object_state in state.get("object_poses", ()):
                    if not isinstance(object_state, Mapping):
                        continue
                    if not bool(object_state.get("dynamic_rigid_body", False)):
                        continue
                    dynamic_object_samples += 1
                    tracking_error_cm = 100.0 * float(
                        object_state.get("tracking_error_m", 0.0)
                    )
                    actual_position = np.asarray(
                        object_state.get("position_m", ()), dtype=float,
                    )
                    reference_position = np.asarray(
                        object_state.get("reference_position_m", ()), dtype=float,
                    )
                    if actual_position.shape == (3,) and reference_position.shape == (3,):
                        dynamic_object_actual_positions_m.append(actual_position.tolist())
                        dynamic_object_reference_positions_m.append(reference_position.tolist())
                        dynamic_object_tracking_errors_cm.append(tracking_error_cm)
                    max_dynamic_object_tracking_error_cm = max(
                        max_dynamic_object_tracking_error_cm, tracking_error_cm,
                    )
                    force = np.asarray(object_state.get("force_n", ()), dtype=float)
                    torque = np.asarray(object_state.get("torque_nm", ()), dtype=float)
                    if force.shape == (3,):
                        dynamic_object_forces_n.append(force.tolist())
                        max_dynamic_object_force_n = max(
                            max_dynamic_object_force_n, float(np.linalg.norm(force)),
                        )
                    if torque.shape == (3,):
                        max_dynamic_object_torque_nm = max(
                            max_dynamic_object_torque_nm, float(np.linalg.norm(torque)),
                        )
                    dynamic_object_left_contacts.append(bool(
                        object_state.get("left_hand_contact", False)
                    ))
                    dynamic_object_right_contacts.append(bool(
                        object_state.get("right_hand_contact", False)
                    ))
                    dynamic_object_raw_left_contacts.append(bool(
                        object_state.get("left_hand_raw_contact", False)
                    ))
                    dynamic_object_raw_right_contacts.append(bool(
                        object_state.get("right_hand_raw_contact", False)
                    ))
                    dynamic_object_grasp_active.append(bool(
                        object_state.get("grasp_active", False)
                    ))
                    dynamic_object_secondary_grasp_active.append(bool(
                        object_state.get("grasp_secondary_active", False)
                    ))
                    dynamic_object_lift_heights_cm.append(float(
                        object_state.get("grasp_lift_height_cm", 0.0)
                    ))
                    dynamic_object_contact_forces_n.append(float(
                        object_state.get("contact_force_n", 0.0)
                    ))
                    left_distance_cm = float(object_state.get(
                        "left_hand_surface_distance_cm", float("inf")
                    ))
                    right_distance_cm = float(object_state.get(
                        "right_hand_surface_distance_cm", float("inf")
                    ))
                    dynamic_object_left_surface_distances_cm.append(left_distance_cm)
                    dynamic_object_right_surface_distances_cm.append(right_distance_cm)
                for summary in state.get("object_physics_summary", {}).values():
                    if not isinstance(summary, Mapping) or not bool(
                        summary.get("dynamic_rigid_body", False)
                    ):
                        continue
                    dynamic_object_force_samples = max(
                        dynamic_object_force_samples,
                        int(summary.get("applied_force_samples", 0)),
                    )
                    dynamic_object_teleport_count = max(
                        dynamic_object_teleport_count,
                        int(summary.get("teleport_count", 0)),
                    )
                    dynamic_object_filtered_humanoid_colliders = max(
                        dynamic_object_filtered_humanoid_colliders,
                        int(summary.get("filtered_humanoid_colliders", 0)),
                    )
                    dynamic_object_active_hand_colliders = max(
                        dynamic_object_active_hand_colliders,
                        int(summary.get("active_hand_colliders", 0)),
                    )
                    dynamic_object_left_contact_frames = max(
                        dynamic_object_left_contact_frames,
                        int(summary.get("left_contact_frames", 0)),
                    )
                    dynamic_object_right_contact_frames = max(
                        dynamic_object_right_contact_frames,
                        int(summary.get("right_contact_frames", 0)),
                    )
                    dynamic_object_bilateral_contact_frames = max(
                        dynamic_object_bilateral_contact_frames,
                        int(summary.get("bilateral_contact_frames", 0)),
                    )
                    dynamic_object_grasp_acquired_count = max(
                        dynamic_object_grasp_acquired_count,
                        int(summary.get("grasp_acquired_count", 0)),
                    )
                    dynamic_object_grasp_released_count = max(
                        dynamic_object_grasp_released_count,
                        int(summary.get("grasp_released_count", 0)),
                    )
                    dynamic_object_grasp_broken_count = max(
                        dynamic_object_grasp_broken_count,
                        int(summary.get("grasp_broken_count", 0)),
                    )
                    dynamic_object_secondary_grasp_acquired_count = max(
                        dynamic_object_secondary_grasp_acquired_count,
                        int(summary.get("grasp_secondary_acquired_count", 0)),
                    )
                    dynamic_object_secondary_grasp_released_count = max(
                        dynamic_object_secondary_grasp_released_count,
                        int(summary.get("grasp_secondary_released_count", 0)),
                    )
                    dynamic_object_max_lift_height_cm = max(
                        dynamic_object_max_lift_height_cm,
                        float(summary.get("grasp_lift_height_cm", 0.0)),
                    )
                    if summary.get("grasp_acquisition_kind"):
                        dynamic_object_grasp_acquisition_kind = str(
                            summary["grasp_acquisition_kind"]
                        )
                yaw = math.radians(float(yaw_degrees))
                runtime_mount_sources = state.get("camera_mount_sources", {})
                if runtime_mount_sources:
                    camera_mount_sources.update({
                        str(key): str(value)
                        for key, value in runtime_mount_sources.items()
                    })
                    requested_views = {mount.view for mount in request.camera_mounts}
                    camera_mounts_passed &= requested_views.issubset(camera_mount_sources)
                    camera_mounts_passed &= all(
                        camera_mount_sources.get(view) in {
                            "authoritative_replay", "replay_mount_on_tracked_root", "g1_root_fallback",
                        }
                        for view in requested_views
                    )
                if skeletal:
                    skeletal_state_passed &= (
                        state.get("representation") == "skeletal_mesh"
                        and state.get("source_mesh") == skeletal.source_mesh
                        and state.get("target_mesh") == skeletal.target_mesh
                        and int(state.get("source_bones", 0)) > 0
                        and int(state.get("target_bones", 0)) > 0
                        and abs(float(state.get("source_sample_a", -1.0)) - source_frame) < 1e-4
                        and abs(float(state.get("source_sample_b", -1.0)) - blend_frame) < 1e-4
                        and abs(float(state.get("blend_alpha", -1.0)) - blend_alpha) < 1e-4
                    )
                    hand_contact_fields = (
                        (("source_left_hand_contact_error_cm",
                          "source_left_hand_contact_alpha"),
                         ("source_right_hand_contact_error_cm",
                          "source_right_hand_contact_alpha"))
                        if plan.track_role == "source"
                        else (("target_left_hand_contact_error_cm",
                               "target_left_hand_contact_alpha"),
                              ("target_right_hand_contact_error_cm",
                               "target_right_hand_contact_alpha"))
                    )
                    if hand_driven_object and state.get("task_object_hand_driven") is True:
                        drive_key = ("source_object_hand_drive_error_cm"
                                     if plan.track_role == "source"
                                     else "target_object_hand_drive_error_cm")
                        if drive_key in state:
                            object_hand_drive_error_available = True
                            drive_error = float(state[drive_key])
                            if drive_error > max_object_hand_drive_error_cm:
                                max_object_hand_drive_error_cm = drive_error
                                max_object_hand_drive_frame = frame
                                max_object_hand_drive_state = dict(state)
                            side_prefix = plan.track_role
                            left_alpha = float(state.get(
                                f"{side_prefix}_left_hand_contact_alpha", 0.0))
                            right_alpha = float(state.get(
                                f"{side_prefix}_right_hand_contact_alpha", 0.0))
                            if left_alpha >= 0.5 and right_alpha >= 0.5:
                                bilateral_object_hand_drive_frames += 1
                                if drive_error > max_bilateral_object_hand_drive_error_cm:
                                    max_bilateral_object_hand_drive_error_cm = drive_error
                                    max_bilateral_object_hand_drive_frame = frame
                                    max_bilateral_object_hand_drive_state = dict(state)
                    if all(error_key in state and alpha_key in state
                           for error_key, alpha_key in hand_contact_fields):
                        for hand_error_key, hand_alpha_key in hand_contact_fields:
                            # A partially weighted but active grip still needs to
                            # be measured. Filtering at 0.99 hid G1 contacts whose
                            # IK alpha was 0.90-0.98 despite sub-centimetre error.
                            if float(state[hand_alpha_key]) < 0.5:
                                continue
                            hand_contact_error_available = True
                            hand_error = float(state[hand_error_key])
                            if hand_error > max_hand_contact_error_cm:
                                max_hand_contact_error_cm = hand_error
                                max_hand_contact_error_frame = frame
                                max_hand_contact_error_key = hand_error_key
                                max_hand_contact_state = dict(state)
                    elbow_prefix = (
                        "source" if plan.track_role == "source"
                        else "target"
                    )
                    elbow_frame: dict[str, Any] = {
                        "frame": frame,
                        "source_frame": float(source_frame),
                        "source_blend_frame": float(blend_frame),
                        "source_blend_alpha": float(blend_alpha),
                        "actor_yaw_degrees": float(yaw_degrees),
                        "world_root_yaw_degrees": float(
                            plan.world_root_yaw_degrees[frame]
                        ),
                        "source_arm_comfort_offset_actor": state.get(
                            "source_arm_comfort_offset_actor"
                        ),
                        "source_left_arm_comfort_deficit_cm": float(state.get(
                            "source_left_arm_comfort_deficit_cm", 0.0
                        )),
                        "source_right_arm_comfort_deficit_cm": float(state.get(
                            "source_right_arm_comfort_deficit_cm", 0.0
                        )),
                    }
                    for side in ("left", "right"):
                        alpha_key = f"{elbow_prefix}_{side}_hand_contact_alpha"
                        flexion_key = f"{elbow_prefix}_{side}_elbow_flexion_degrees"
                        outward_key = f"{elbow_prefix}_{side}_elbow_outward_dot"
                        pole_alignment_key = (
                            f"{elbow_prefix}_{side}_elbow_pole_alignment"
                        )
                        if (alpha_key not in state or flexion_key not in state
                                or outward_key not in state
                                or pole_alignment_key not in state):
                            continue
                        if float(state[alpha_key]) < 0.05:
                            previous_elbow_flexion_degrees.pop(side, None)
                            continue
                        elbow_constraint_available = True
                        flexion = float(state[flexion_key])
                        outward_dot = float(state[outward_key])
                        pole_alignment = float(state[pole_alignment_key])
                        elbow_frame[side] = {
                            "contact_alpha": float(state[alpha_key]),
                            "flexion_degrees": flexion,
                            "outward_dot": outward_dot,
                            "pole_alignment": pole_alignment,
                            "desired_contact_actor_cm": state.get(
                                f"{elbow_prefix}_{side}_hand_desired_contact_actor"
                            ),
                            "contact_error_actor_cm": state.get(
                                f"{elbow_prefix}_{side}_hand_contact_error_actor"
                            ),
                            "wrist_to_contact_actor_cm": state.get(
                                f"{elbow_prefix}_{side}_wrist_to_contact_actor"
                            ),
                        }
                        previous_flexion = previous_elbow_flexion_degrees.get(side)
                        if previous_flexion is not None:
                            step = abs(flexion - previous_flexion)
                            elbow_frame[side]["flexion_step_degrees"] = step
                            if step > max_elbow_flexion_step_degrees:
                                max_elbow_flexion_step_degrees = step
                                max_elbow_flexion_step_frame = frame
                                max_elbow_flexion_step_key = flexion_key
                        previous_elbow_flexion_degrees[side] = flexion
                        if flexion < minimum_elbow_flexion_degrees:
                            minimum_elbow_flexion_degrees = flexion
                            minimum_elbow_flexion_frame = frame
                            minimum_elbow_flexion_key = flexion_key
                            minimum_elbow_state = dict(state)
                        if outward_dot < minimum_elbow_outward_dot:
                            minimum_elbow_outward_dot = outward_dot
                            minimum_elbow_outward_frame = frame
                            minimum_elbow_outward_key = outward_key
                            minimum_elbow_state = dict(state)
                        if pole_alignment < minimum_elbow_pole_alignment:
                            minimum_elbow_pole_alignment = pole_alignment
                            minimum_elbow_pole_alignment_frame = frame
                            minimum_elbow_pole_alignment_key = pole_alignment_key
                            minimum_elbow_state = dict(state)
                    if "left" in elbow_frame or "right" in elbow_frame:
                        elbow_motion_trace.append(elbow_frame)
                    ankle_keys = (
                        ("source_left_ankle", "source_right_ankle")
                        if plan.track_role == "source"
                        else ("target_left_ankle", "target_right_ankle")
                    )
                    ankle_poses = [
                        np.asarray(state.get(key, ()), dtype=float)
                        for key in ankle_keys
                    ]
                    if all(pose.shape == (7,) for pose in ankle_poses):
                        minimum_visible_ankle_z_cm = min(
                            minimum_visible_ankle_z_cm,
                            *(float(pose[2]) for pose in ankle_poses),
                        )
                    actual_mounts = np.asarray(
                        state.get("camera_mount_relative_poses", ()), dtype=float,
                    )
                    reference_sample = _skeletal_reference_sample(
                        state, source_frame, blend_frame, blend_alpha)
                    reference_sampler = getattr(backend, "sample_hoi_nav_reference_poses", _blend_pose_sample)
                    expected_mounts = reference_sampler(authoritative_mounts, *reference_sample)
                    source_root_offset = np.asarray(
                        state.get("source_root_reach_offset_actor", (0.0, 0.0, 0.0)),
                        dtype=float,
                    )
                    target_root_offset = np.asarray(
                        state.get("target_root_reach_offset_actor", (0.0, 0.0, 0.0)),
                        dtype=float,
                    )
                    if state.get("camera_binding_version") == 2:
                        for i, (name, binding) in enumerate(zip(mount_names, state["camera_mount_bindings"], strict=True)):
                            owner, _, view = name.casefold().rpartition(":")
                            side = camera_owners.get(owner)
                            if (name.casefold() != binding["track"] or
                                    (side is not None and binding.get("embodiment") != (skeletal.source_embodiment, skeletal.target_embodiment)[side])):
                                raise ValueError(f"Camera {name} is bound to the wrong native track")
                            if side is not None:
                                expected_mounts[i, :3] += (source_root_offset, target_root_offset)[side]
                            if i == source_pelvis_mount:
                                reference_pelvis_mount_position = expected_mounts[i, :3].copy()
                            expected_mounts[i] = calibrated_camera_pose(
                                expected_mounts[i], authoritative_mounts[0, i], binding, view)
                    else:
                        for mount_index, mount_name in enumerate(mount_names):
                            if mount_name.startswith("smplx:"):
                                expected_mounts[mount_index, :3] += source_root_offset
                            elif mount_name.startswith("g1:"):
                                expected_mounts[mount_index, :3] += target_root_offset
                        target_d435_actor = np.asarray(
                            state.get("camera_reference_d435_actor", state.get("target_d435_actor", ())), dtype=float,
                        )[:3]
                        if (legacy_target_adapter and target_d435_actor.shape == (3,)
                                and "g1:first_person" in mount_names):
                            expected_mounts[mount_names.index("g1:first_person"), :3] = target_d435_actor
                        # Keep fitted pelvis validation independent of the corrected
                        # camera, which now follows the final evaluated body bone.
                        if source_pelvis_mount is not None:
                            reference_pelvis_mount_position = expected_mounts[source_pelvis_mount, :3].copy()
                        if state.get("third_person_mount_frame") == "bone_bound_body_v1":
                            for rig, bone_key in (("smplx", "source_pelvis"), ("g1", "target_torso")):
                                mount_name = rig + ":third_person"
                                if mount_name in mount_names:
                                    expected_mounts[mount_names.index(mount_name)] = body_follow_mount_pose(
                                        state[bone_key], location, yaw_degrees, embodiment=rig)
                    if actual_mounts.shape != expected_mounts.shape:
                        mount_position_error = float("inf")
                        mount_position_errors = np.full(len(mount_names), float("inf"))
                        mount_quaternion_error = float("inf")
                    else:
                        mount_position_errors = np.linalg.norm(
                            actual_mounts[:, :3] - expected_mounts[:, :3], axis=1,
                        )
                        mount_position_error = float(mount_position_errors.max())
                        # q and -q encode the same rotation.
                        direct = np.linalg.norm(
                            actual_mounts[:, 3:] - expected_mounts[:, 3:], axis=1,
                        )
                        negated = np.linalg.norm(
                            actual_mounts[:, 3:] + expected_mounts[:, 3:], axis=1,
                        )
                        mount_quaternion_error = float(np.minimum(direct, negated).max())
                    for mount_name, error_cm in zip(mount_names, mount_position_errors):
                        name = str(mount_name)
                        error_cm = float(error_cm)
                        if error_cm > camera_mount_position_errors_by_name.get(name, -1.0):
                            camera_mount_position_errors_by_name[name] = error_cm
                            camera_mount_position_error_frames_by_name[name] = frame
                    max_camera_mount_position_error = max(
                        max_camera_mount_position_error, mount_position_error,
                    )
                    max_camera_mount_quaternion_error = max(
                        max_camera_mount_quaternion_error, mount_quaternion_error,
                    )
                    skeletal_state_passed &= (
                        mount_position_error < 1e-3
                        # UE and NumPy take slightly different normalized-slerp
                        # paths across a blended quaternion pair. 0.005 in unit
                        # quaternion distance is still below one visual degree.
                        and mount_quaternion_error < 5e-3
                    )
                    object_poses = _public_object_poses_from_state(
                        state, object_pose_index=object_pose_index,
                        location_cm=location, yaw_degrees=yaw_degrees,
                    )
                    role = "source_object" if plan.track_role == "source" else "target_object"
                    manifest_index = object_manifest_index[role]
                    raw_pose = reference_sampler(expected["target_poses"], *reference_sample)[manifest_index]
                    raw_object = raw_pose[:3] + target_offset
                    # SetTaskObjectOffset is actor-local in the replay actor.
                    # Rotating only raw_object compared two different frames and
                    # produced metre-scale diagnostic errors on rotated routes.
                    wanted_object = _rotate_xy(raw_object + object_offset, yaw) + location
                    if grounded_interaction and not authored_custom_pose and not relative_policy:
                        if ground_initial_reference_object is None:
                            ground_initial_reference_object = wanted_object.copy()
                        motion_start = float(manifest["hoi_nav_phases"]["carry"][0])
                        sample_a, sample_b, sample_alpha = reference_sample
                        sample = sample_a*(1.-sample_alpha) + sample_b*sample_alpha
                        if sample + 1.e-4 < motion_start:
                            # Before authored prop motion onset the runtime holds
                            # its initial support pose, including source noise.
                            wanted_object = ground_initial_reference_object

                    if object_poses.shape != (len(object_indices), 7):
                        object_error = float("inf")
                        actual_object = np.full(3, np.nan)
                    else:
                        actual_pose = object_poses[object_pose_index[role]]
                        actual_object = actual_pose[:3]
                        if level_grounded_box:
                            # The support projection keeps the geometric centre fixed.
                            # The origin of an off-centre scanned box can move when it rotates.
                            wanted_object += _rotate_xy(Rotation.from_quat(raw_pose[3:]).apply(task_box_centre), yaw)
                            actual_object = actual_object + Rotation.from_quat(actual_pose[3:]).apply(task_box_centre)
                        object_error = float(np.linalg.norm(actual_object - wanted_object))
                    max_skeletal_object_error = max(max_skeletal_object_error, object_error)
                    error = object_error
                    if authored_track:
                        reference_root = reference_sampler(replay_root_poses, *reference_sample)
                        wanted_root = _rotate_xy(
                            reference_root[:3] + authored_root_offset + mesh_root_offset, yaw,
                        ) + location
                        pose_key = f"{track_role}_pelvis"
                        animation_pelvis = state.get(pose_key)
                        if state.get("object_relative_native_applied"):
                            # Contact IK may translate the rendered pelvis. Validate the
                            # imported animation and final solved pose independently.
                            raw_key = f"uncorrected_{pose_key}"
                            animation_pelvis = state.get(f"authored_animation_{raw_key}", state.get(raw_key))
                        pelvis_error = _pelvis_position_error_cm(animation_pelvis, wanted_root)
                        max_authored_pelvis_error = max(max_authored_pelvis_error, pelvis_error)
                        if state.get("object_relative_native_applied"):
                            max_native_source_root_error = max(max_native_source_root_error, pelvis_error)
                        else:
                            error = max(error, pelvis_error)
                    elif plan.track_role == "source":
                        if profiled_interaction:
                            native_poses=np.asarray(native_geometry['pelvis_poses'],dtype=float)
                            pa,pb=_sample_poses(native_poses,reference_sample[0]),_sample_poses(native_poses,reference_sample[1])
                            reference_pelvis_mount_position=pa[:3]*(1.-reference_sample[2])+pb[:3]*reference_sample[2]+mesh_root_offset
                        if state.get('object_relative_native_applied'):
                            # Validate the uncorrected clip against its own route.
                            # The post-grounding/body placement is checked separately
                            # against the independent requested incremental pose.
                            reference_pelvis_mount_position=reference_sampler(authoritative_mounts,*reference_sample)[source_pelvis_mount,:3]+mesh_root_offset
                        wanted_pelvis = _rotate_xy(
                            reference_pelvis_mount_position, yaw,
                        ) + location
                        # Replay alignment validates route placement before the
                        # remote grounding layer intentionally moves the pelvis.
                        actual_pelvis = np.asarray(state.get(
                            "uncorrected_source_pelvis", state.get("source_pelvis", ()),
                        ))[:3]
                        pelvis_error = (
                            float(np.linalg.norm(actual_pelvis - wanted_pelvis))
                            if actual_pelvis.shape == (3,) else float("inf")
                        )
                        max_smplx_pelvis_error = max(max_smplx_pelvis_error, pelvis_error)
                        relative_error = (
                            float(np.linalg.norm(
                                (actual_object - actual_pelvis)
                                - (wanted_object - wanted_pelvis)
                            ))
                            if np.isfinite(actual_object).all() and actual_pelvis.shape == (3,)
                            else float("inf")
                        )
                        max_smplx_object_pelvis_error = max(
                            max_smplx_object_pelvis_error, relative_error,
                        )
                        if not state.get('object_relative_native_applied'):error = max(error, pelvis_error)
                    visible_roles = list(state.get("visible_part_roles", ()))
                    if frame in diagnostic_frames:
                        skeletal_samples.append({
                            "frame": frame,
                            "source_sample_a": float(source_frame),
                            "source_sample_b": float(blend_frame),
                            "blend_alpha": float(blend_alpha),
                            "actor_location_cm": list(map(float, location)),
                            "task_object_offset_cm": list(map(float, object_offset)),
                            "source_root_reach_offset_actor_cm": state.get(
                                "source_root_reach_offset_actor"
                            ),
                            "actor_yaw_degrees": float(yaw_degrees),
                            "source_pelvis": state.get("source_pelvis"),
                            "source_head": state.get("source_head"),
                            "source_left_ankle": state.get("source_left_ankle"),
                            "source_right_ankle": state.get("source_right_ankle"),
                            "source_left_wrist": state.get("source_left_wrist"),
                            "source_right_wrist": state.get("source_right_wrist"),
                            "source_left_hand_contact_error_cm": state.get(
                                "source_left_hand_contact_error_cm"),
                            "source_right_hand_contact_error_cm": state.get(
                                "source_right_hand_contact_error_cm"),
                            "source_left_hand_contact_alpha": state.get(
                                "source_left_hand_contact_alpha"),
                            "source_right_hand_contact_alpha": state.get(
                                "source_right_hand_contact_alpha"),
                            "target_pelvis": state.get("target_pelvis"),
                            "target_torso": state.get("target_torso"),
                            "target_d435": state.get("target_d435"),
                            "target_left_ankle": state.get("target_left_ankle"),
                            "target_right_ankle": state.get("target_right_ankle"),
                            "target_left_wrist": state.get("target_left_wrist"),
                            "target_right_wrist": state.get("target_right_wrist"),
                            "target_left_hand_contact_error_cm": state.get(
                                "target_left_hand_contact_error_cm"),
                            "target_right_hand_contact_error_cm": state.get(
                                "target_right_hand_contact_error_cm"),
                            "target_left_hand_contact_alpha": state.get(
                                "target_left_hand_contact_alpha"),
                            "target_right_hand_contact_alpha": state.get(
                                "target_right_hand_contact_alpha"),
                            "object_poses": state.get("object_poses"),
                        })
                    if plan.track_role == "source":
                        visibility_passed &= (
                            bool(state.get("source_visible"))
                            and not bool(state.get("target_visible"))
                            and visible_roles == ["source_object"]
                        )
                    else:
                        visibility_passed &= (
                            not bool(state.get("source_visible"))
                            and bool(state.get("target_visible"))
                            and visible_roles == ["target_object"]
                        )
                elif plan.track_role == "source" and not articulated_readback:
                    raw = _blend_frames(
                        expected["source_probes"], np.asarray([source_frame]),
                        np.asarray([blend_frame]), np.asarray([blend_alpha]),
                    )[0]
                    wanted = _placed_replay_reference(raw, yaw, location, plan.mesh_root_offsets_actor_cm[frame])
                    if task_hand_pose_policy in {"ground_contact_position_v1","object_relative_pose_v2"}:
                        wanted = np.asarray(state["contact_expected_probes_world_cm"],dtype=float)
                    actual = np.asarray(state["source_probes"], dtype=float)
                    error = float(np.linalg.norm(actual - wanted, axis=1).max())
                    raw_object = (
                        _blend_pose_sample(
                            expected["target_poses"], source_frame,
                            blend_frame, blend_alpha,
                        )[object_manifest_index["source_object"], :3]
                        + target_offset
                    )
                    wanted_object = _placed_replay_reference(raw_object, yaw, location, object_offset)
                    actual_object = np.asarray(state["target_poses"][object_manifest_index["source_object"]][:3], dtype=float)
                    error = max(error, float(np.linalg.norm(actual_object - wanted_object)))
                    visibility_passed &= (
                        bool(state.get("source_visible"))
                        and list(state.get("visible_part_roles", ())) == ["source_object"]
                    )
                elif (articulated_readback
                      and state.get("g1_execution_mode") == "kinematic_replay"):
                    check = backend.validate_hoi_nav_replay_sample(
                        state, (_blend_pose_sample(object_transforms, source_frame, blend_frame, blend_alpha)
                                if len(object_indices) else None),
                        object_indices=object_indices, roles=roles,
                        target_offset_cm=target_offset, task_offset_cm=object_offset,
                        location_cm=location, yaw_degrees=yaw_degrees,
                    )
                    error = float(check["max_error_cm"])
                    for side, metric in check["hands"].items():
                        if float(metric["alpha"]) >= .99:
                            hand_contact_error_available = True
                            hand_error = float(metric["live_surface_gap_cm"])
                            if hand_error > max_hand_contact_error_cm:
                                max_hand_contact_error_cm = hand_error
                                max_hand_contact_error_frame = frame
                                max_hand_contact_error_key = side + "_isaac_live_surface_gap_cm"
                    visible_roles = list(state.get("visible_part_roles", ()))
                    if named_track:
                        visibility_passed &= (bool(state.get("target_visible")) and
                            (not object_indices or task_role in visible_roles) and
                            (not object_manifest.get("embodiment") or
                             str(state.get("rendered_body_embodiment", "")).strip().casefold() == embodiment))
                    else:
                        visibility_passed &= (not bool(state.get("source_visible"))
                            and "source_object" not in visible_roles
                            and "target_object" in visible_roles and "g1" in visible_roles)
                else:
                    raw = _blend_pose_sample(
                        expected["target_poses"], source_frame,
                        blend_frame, blend_alpha,
                    )[:, :3] + target_offset
                    wanted = _rotate_xy(raw, yaw) + location
                    actual = np.asarray(state["target_poses"], dtype=float)[:, :3]
                    error = float(np.linalg.norm(
                        actual[target_visible] - wanted[target_visible], axis=1,
                    ).max())
                    visible_roles = list(state.get("visible_part_roles", ()))
                    visibility_passed &= (
                        not bool(state.get("source_visible"))
                        and "source_object" not in visible_roles
                        and "target_object" in visible_roles
                        and "g1" in visible_roles
                    )
                if state.get('object_relative_native_applied'):
                    expected_pelvis=_rotate_xy(np.asarray(state['object_relative_expected_pelvis_actor_cm']),yaw)+location
                    error = max(error, _pelvis_position_error_cm(state.get(f'{track_role}_pelvis'), expected_pelvis))
                    raw = state.get('object_relative_input_root_actor_cm')
                    if raw is not None or (legacy_track and track_role == "target"):
                        # Older qpos solvers expose an additional pre-contact root.
                        # New skeletal tracks have already checked their bound reference.
                        if raw is None:
                            if execution_root_poses is None and root_key not in expected:
                                raise ValueError("Target contact requires an independent source root track")
                            pose = _blend_pose_sample(replay_root_poses, float(source_frame),
                                                      float(blend_frame), float(blend_alpha))
                            raw = pose[:3] + authored_root_offset + mesh_root_offset
                        raw_expected = _rotate_xy(np.asarray(raw), yaw) + location
                        raw_error = _pelvis_position_error_cm(state.get(f'uncorrected_{track_role}_pelvis'), raw_expected)
                        max_native_source_root_error = max(max_native_source_root_error, raw_error)
                visibility_passed &= not bool(state.get("ground_visible"))
                max_error = max(max_error, error)
                if skeletal_extra is not None:
                    world._call(skeletal_extra.observe)
                if frame_observer is not None:
                    frame_observer({"frame": frame, "frames_total": len(plan.source_frames),
                                    "actor": actor, "state": state,
                                    "source_frame": float(source_frame),
                                    "source_blend_frame": float(blend_frame),
                                    "source_blend_alpha": float(blend_alpha)})
                phase = "pickup" if float(plan.source_progress[frame]) <= 0 else (
                    "place" if float(plan.source_progress[frame]) >= 1 else "travel")
                # Keep the measured pose in the replay report. Its ground
                # correction belongs to the reference skeleton alone.
                inputs = _reference_motion_state(state) if source_geometry_only else state
                yield HoiNavFrame(frame, len(plan.source_frames), float(source_frame), phase, inputs)
        finally:
            pass  # Resource lifetime is owned by the outer generator scope.

        planned_final_error = float(np.linalg.norm(plan.ground_route_cm[-1] - np.asarray(request.goal_cm)))
        final_error = planned_final_error
        root_route_metrics = {"available": False, "required": False}
        if request.route_anchor == "root" and articulated_readback:
            root_route_metrics = _root_route_metrics(
                np.asarray(g1_actual_root_positions_m, dtype=float) * np.array((100.0, -100.0, 100.0)),
                plan.ground_route_cm, plan.source_progress,
            )
            root_route_metrics["required"] = True
            final_error = root_route_metrics["final_xy_error_cm"]
        if authored_custom_pose:
            # No hand fit was executed. A default zero IK error is not contact evidence.
            hand_contact_error_available = False
            object_hand_drive_error_available = False
        grasp_closure = _grasp_closure_metrics(object_contact_trace)
        skeletal_grasp = bool(skeletal and hand_driven_object)
        carry_grasp_required = bool(skeletal and hand_driven_object and not grounded_interaction and not authored_custom_pose)
        rigid_carry = {"required": carry_grasp_required}
        if skeletal_grasp:
            rigid_carry.update(rigid_carry_metrics(object_contact_trace, plan.source_progress, prefix=trace_prefix,
                preserve_wrist_articulation=authored_custom_pose))
        full_grasp = {"required": carry_grasp_required}
        if skeletal_grasp:
            grasp_manifest = object_manifest if named_track else task_manifest
            grasp_object_part = next(
                (part for part in grasp_manifest["target_meshes"]
                 if part.get("role") == task_role and len(part.get("triangles", ()))),
                None,
            )
            full_grasp.update(full_grasp_metrics(
                object_contact_trace, prefix=trace_prefix, object_part=grasp_object_part,
            ))
        interaction_motion_quality = {"required": False, "passed": True}
        if task_hand_pose_policy == "interaction_grasp_v2":
            from moveanyx.retarget.interaction_grasp import contact_metrics, motion_metrics
            material = contact_metrics(object_contact_trace, task_manifest, prefix=trace_prefix)
            full_grasp = {"required": carry_grasp_required, **material}
            rigid_carry = {"required": carry_grasp_required, "criterion": "observed_source_material_grasp", **material}
            interaction_motion_quality = {"required": True, **motion_metrics(object_contact_trace, prefix=trace_prefix)}
        # Original-animation fidelity is authoritative for custom objects. Geometry
        # remains a diagnostic; it cannot trigger a new hand or torso pose.
        ground_hand_surface = {"required": bool(grounded_interaction and not authored_custom_pose and (skeletal or task_hand_pose_policy == "ground_contact_position_v1")),
            "role": "contact geometry diagnostic" if authored_custom_pose else "required contact geometry"}
        ground_hand_orientation = {"required": bool(skeletal and (grounded_interaction or authored_custom_pose)),
            "role": "original sampled upper body, arms, wrists and fingers"}
        ground_palm_contact = {"required": False, "role": "palm geometry diagnostic"}
        palm_modes = {row.get("ground_palm_contact_mode") for row in object_contact_trace}
        palmar_solver = bool(palm_modes & {"task_surface_patch_v1","task_surface_patch_v2"})
        if (skeletal or task_hand_pose_policy == "ground_contact_position_v1") and grounded_interaction:
            diagnostic_trace = object_contact_trace
            if authored_custom_pose:
                phase_start, phase_end = manifest["hoi_nav_phases"]["carry"]
                diagnostic_trace = [dict(row, **{
                    side+"_hand_contact_alpha": float(phase_start <= row["source_frame"] <= phase_end)
                    for side in ("left", "right")}) for row in object_contact_trace]
                ground_hand_surface["contact_interval_source"] = "original movement annotation; not a solved grasp"
            ground_hand_surface.update(grounded_hand_surface_metrics(diagnostic_trace, prefix=trace_prefix))
            if not named_track:
                ground_palm_contact.update(grounded_palm_patch_metrics(
                    diagnostic_trace, manifest, prefix=trace_prefix, interaction=request.interaction_type,
                    require_load_geometry=not palmar_solver))
            if authored_custom_pose:
                # Geometry helpers default to a hard contact gate. Keep their raw
                # measurements, but the original-animation task owns this policy.
                ground_hand_surface["required"] = False
                ground_palm_contact["required"] = False
        if not skeletal and task_hand_pose_policy == "ground_contact_position_v1":
            from moveanyx.contact.ground_contact import contact_pose_metrics
            ground_hand_orientation = contact_pose_metrics(object_contact_trace)
        if skeletal and ground_hand_orientation["required"]:
            ground_hand_orientation.update(authored_hand_pose_metrics(
                object_contact_trace, prefix=trace_prefix, verify_wrist=not palmar_solver,
                finger_tolerance_degrees=48.001 if "task_surface_patch_v2" in palm_modes else None))
        if authored_custom_pose and skeletal:
            ground_hand_orientation["upper_body"] = authored_upper_body_metrics(
                object_contact_trace, prefix=trace_prefix)
            ground_hand_orientation["passed"] = bool(ground_hand_orientation.get("passed", False)
                and ground_hand_orientation["upper_body"].get("passed", False))
        elif authored_custom_pose:
            ground_hand_orientation = backend_authored_pose_metrics(object_contact_trace)
        if skeletal_grasp and grounded_interaction and task_hand_pose_policy == "ground_contact_position_v1":
            ground_hand_orientation["source_semantic_mapping"] = source_hand_pose_metrics(object_contact_trace, prefix=trace_prefix)
            if not palmar_solver:
                ground_hand_orientation["passed"] = bool(ground_hand_orientation.get("passed", False)
                    and ground_hand_orientation["source_semantic_mapping"].get("passed", False))
        qpos_readback = bool(articulated_readback
                             and requested_execution_mode == "kinematic_replay")
        object_endpoints = {"required": bool((skeletal or qpos_readback or runtime_representation == "smplx_vertex_mesh") and hand_driven_object
                                             and request.route_anchor == "object")}
        if object_endpoints["required"]:
            object_endpoints.update(object_endpoint_metrics(
                object_contact_trace, object_manifest if named_track else task_manifest,
                task_role, request.start_cm, request.goal_cm))
            final_error = object_endpoints.get("final_error_cm", float("inf"))
        relative_placement=None
        if relative_policy:
            from moveanyx.contact.object_relative_quality import replay_placement_metrics
            measure_placement = (replay_placement_metrics if contact_strategy is None
                                 else contact_strategy.measure_placement)
            relative_placement=measure_placement(object_error_cm=max_skeletal_object_error if skeletal else max_error,
                applied_error_cm=max_error,source_pelvis_error_cm=max_smplx_pelvis_error,
                source_object_pelvis_error_cm=max_smplx_object_pelvis_error,source_g1_root_error_cm=max_native_source_root_error)
            runtime_alignment_passed=relative_placement['passed']
        elif authored_custom_pose:
            # Check playback fidelity and the task trajectory, not a solved grasp.
            hand_driven_object_alignment_passed = bool(ground_hand_orientation.get("passed", False))
            runtime_alignment_passed = bool(hand_driven_object_alignment_passed
                and max_skeletal_object_error < 1.e-3
                and (bool(skeletal) or max_error < 1.e-3)
                and (plan.track_role != "source" or max_smplx_pelvis_error < 1.0))
        elif (skeletal or task_hand_pose_policy == "ground_contact_position_v1") and grounded_interaction:
            hand_driven_object_alignment_passed = bool(
                ground_hand_surface.get("passed", False)
                and ground_hand_orientation.get("passed", False))
            runtime_alignment_passed = bool(
                hand_driven_object_alignment_passed and max_skeletal_object_error < 1.e-3
                and (bool(skeletal) or max_error < 1.e-3)
                and (plan.track_role != "source" or max_smplx_pelvis_error < 1.0))
        elif task_hand_pose_policy=='interaction_grasp_v2':
            hand_driven_object_alignment_passed=bool(full_grasp.get('available') and full_grasp.get('passed')
                and object_endpoints.get('available') and object_endpoints.get('passed'))
            runtime_alignment_passed=bool(hand_driven_object_alignment_passed
                and (plan.track_role != "source" or max_smplx_pelvis_error<1.0))
        elif skeletal and hand_driven_object:
            # A fitted custom object is intentionally allowed to differ from the
            # source object's trajectory: the target hands determine its pose.
            # The fit residual is measured BEFORE arm IK against the authored pose;
            # a replacement object's width can intentionally require a pose change.
            # When supported, validate the actual FINAL material-point closure.
            # Older backends retain the previous conservative fit-residual gate.
            hand_driven_object_alignment_passed = bool(
                object_hand_drive_error_available
                and hand_contact_error_available
                # Full-grasp geometry is authoritative for G1. During approach/
                # release the hand is intentionally separated from the box; the
                # blended IK residual remains diagnostic, not a contact failure.
                and (full_grasp["required"] or max_hand_contact_error_cm <= 2.0)
                and (not rigid_carry["required"] or rigid_carry["passed"])
                and (not full_grasp["required"] or full_grasp["passed"])
                and (grasp_closure["passed"] if grasp_closure["available"] else (
                    bilateral_object_hand_drive_frames == 0
                    or max_bilateral_object_hand_drive_error_cm <= 2.0))
            )
            runtime_alignment_passed = bool(
                hand_driven_object_alignment_passed
                and (
                    plan.track_role != "source"
                    or max_smplx_pelvis_error < 1.0
                )
            )
        elif skeletal:
            runtime_alignment_passed = bool(
                max_skeletal_object_error < 1e-3
                and (
                    plan.track_role != "source"
                    or (
                        max_smplx_pelvis_error < 1.0
                        and max_smplx_object_pelvis_error < 1.0
                    )
                )
            )
        else:
            runtime_alignment_passed = bool(max_error < 1e-3)
        if relative_policy:
            runtime_alignment_passed &= max_native_source_root_error < 1.0
        support_ankle_range_cm = (
            float(max(support_ankle_z_cm) - min(support_ankle_z_cm))
            if support_ankle_z_cm else float("inf")
        )
        ground_contact_available = bool(
            foot_grounding_available and foot_grounding_evaluated_frames > 0
        )
        ground_contact_passed = bool(
            ground_contact_available
            and minimum_visible_ankle_z_cm >= -1.0
            and minimum_grounded_gap_cm >= -0.5
            and (
                not foot_lock_enabled
                or (
                    support_ankle_range_cm <= 3.0
                    and maximum_support_ground_error_cm <= 1.0
                )
            )
        )
        walking_ground_support = {"required": profiled_interaction}
        if profiled_interaction:
            begin,end=task_manifest['hoi_nav_phases']['carry']
            walking_support_gaps=[]
            for sample in object_contact_trace:
                if begin<=sample['source_frame']<=end:
                    feet=sample.get('foot_grounding_trace',{})
                    gaps=[feet.get(side,{}).get('after_gap_cm') for side in ('left','right')]
                    walking_support_gaps.append(min(gaps) if all(v is not None for v in gaps) else float('inf'))
            walking_ground_support.update(frames=len(walking_support_gaps),
                maximum_lower_sole_gap_cm=max(walking_support_gaps) if walking_support_gaps else None,
                tolerance_cm=3.,passed=bool(walking_support_gaps and max(walking_support_gaps)<=3.))
            ground_contact_passed=bool(ground_contact_passed and walking_ground_support['passed'])
        locomotion_frame_count = int(len(carry_indices))
        foot_lock_bilateral_full_plant_locomotion_passed = bool(
            locomotion_frame_count == 0
            or all(
                foot_lock_side_locomotion_active_frames[side] >= 5
                and foot_lock_side_locomotion_capture_counts[side] >= 2
                for side in ("left", "right")
            )
        )
        foot_lock_bilateral_locomotion_passed = bool(
            locomotion_frame_count == 0
            or all(
                foot_lock_side_locomotion_constrained_frames[side] >= 5
                and foot_lock_side_locomotion_contact_counts[side] >= 2
                and foot_lock_side_locomotion_max_contact_error_cm[side] <= 0.15
                for side in ("left", "right")
            )
        )
        foot_lock_passed = bool(
            foot_lock_available
            and foot_lock_active_frames > 0
            and all(
                foot_lock_side_active_frames[side] > 0
                and foot_lock_side_capture_counts[side] > 0
                for side in ("left", "right")
            )
            and foot_lock_bilateral_locomotion_passed
            and max_foot_lock_error_cm <= 1.0
            and max_support_anchor_step_cm <= 0.1
        )
        foot_lock_geometry = {"required": measure_foot_material}
        if foot_lock_geometry["required"]:
            from moveanyx.retarget.foot_contact_validation import plant_lock_metrics
            foot_lock_geometry.update(plant_lock_metrics(
                object_contact_trace, track=track_role,
                carry=task_manifest["hoi_nav_phases"]["carry"]))
            # A short annotated gait may contain a single support episode per foot.
            # Require measured bilateral floor contact and immutable world anchors,
            # including a rolling toe/heel, rather than two synthetic recaptures.
            # Legacy carry retains its existing validator and execution path.
            foot_lock_bilateral_locomotion_passed = foot_lock_geometry["passed"]
            foot_lock_passed = foot_lock_geometry["passed"]
        hand_contact_validation = hand_contact_verdict(
            full_grasp, hand_contact_error_available, max_hand_contact_error_cm)
        if ground_hand_surface["required"]:
            hands = ground_hand_surface.get("hands", {})
            hand_contact_validation = {
                "source": ground_hand_surface.get("source"),
                "tolerance_cm": ground_hand_surface.get("contact_tolerance_cm", .5),
                "penetration_tolerance_cm": ground_hand_surface.get("penetration_tolerance_cm", .1),
                "maximum_error_cm": max((max(h["maximum_penetration_cm"], h["maximum_contact_gap_cm"])
                                          for h in hands.values()), default=None),
                "passed": bool(ground_hand_surface.get("passed", False) and ground_hand_orientation.get("passed", False)),
            }
        if authored_custom_pose:
            hand_contact_validation = {
                "required": False, "role": "diagnostic; original animation preserved",
                "source": ground_hand_surface.get("source", "unsolved_original_animation_contact"),
                "tolerance_cm": ground_hand_surface.get("contact_tolerance_cm", .5),
                "passed": ground_hand_surface.get("passed", False),
                "available": ground_hand_surface.get("available", False),
            }
        hand_contact_tolerance_cm = hand_contact_validation["tolerance_cm"]
        hand_contact_passed = hand_contact_validation["passed"]
        minimum_elbow_flexion_tolerance_degrees = 5.0
        # A preserved authored SMPL-X elbow plane may be exactly tangential. Allow
        # floating-point noise around zero without accepting a real inward fold.
        minimum_elbow_outward_dot_tolerance = -1e-6
        minimum_elbow_pole_alignment_tolerance = 0.95
        maximum_elbow_flexion_step_tolerance_degrees = 12.0
        elbow_constraint_passed = bool(
            not elbow_constraint_available
            or (
                minimum_elbow_flexion_degrees
                >= minimum_elbow_flexion_tolerance_degrees
                and minimum_elbow_outward_dot
                >= minimum_elbow_outward_dot_tolerance
                and minimum_elbow_pole_alignment
                >= minimum_elbow_pole_alignment_tolerance
                and max_elbow_flexion_step_degrees
                <= maximum_elbow_flexion_step_tolerance_degrees
            )
        )
        if task_hand_pose_policy == "interaction_grasp_v2":
            # Source elbow planes may point downward/inward intentionally. The opt-in
            # policy preserves them and gates final rotations across ALL frames.
            elbow_constraint_passed = interaction_motion_quality["passed"]
        dynamic_object_jitter_rms_cm_per_frame2 = 0.0
        dynamic_object_force_delta_rms_n = 0.0
        if len(dynamic_object_actual_positions_m) >= 3:
            actual_trace = np.asarray(dynamic_object_actual_positions_m, dtype=float)
            reference_trace = np.asarray(
                dynamic_object_reference_positions_m, dtype=float,
            )
            residual_cm = 100.0 * (actual_trace - reference_trace)
            residual_second_difference = np.diff(residual_cm, n=2, axis=0)
            dynamic_object_jitter_rms_cm_per_frame2 = float(np.sqrt(np.mean(
                np.sum(residual_second_difference * residual_second_difference, axis=1)
            )))
        if len(dynamic_object_forces_n) >= 2:
            force_difference = np.diff(
                np.asarray(dynamic_object_forces_n, dtype=float), axis=0,
            )
            dynamic_object_force_delta_rms_n = float(np.sqrt(np.mean(
                np.sum(force_difference * force_difference, axis=1)
            )))
        object_physics_mode = request.object_physics.mode
        physical_contact_mode = object_physics_mode in {
            "dynamic_contact", "dynamic_grasp",
        }
        object_humanoid_collision_filter_passed = bool(
            (
                object_physics_mode == "dynamic_pd"
                and (
                    request.object_physics.collide_with_humanoid
                    or dynamic_object_filtered_humanoid_colliders > 0
                )
            )
            or (
                physical_contact_mode
                and dynamic_object_active_hand_colliders > 0
            )
            or object_physics_mode == "kinematic"
        )
        reference_drive_disabled = bool(
            dynamic_object_force_samples == 0
            and max_dynamic_object_force_n <= 1.0e-6
            and max_dynamic_object_torque_nm <= 1.0e-6
        )
        if object_physics_mode == "kinematic":
            object_physics_passed = True
        elif object_physics_mode == "dynamic_pd":
            object_physics_passed = bool(
                dynamic_object_samples > 0
                and dynamic_object_force_samples > 0
                and dynamic_object_teleport_count == 1
                and max_dynamic_object_tracking_error_cm
                <= request.object_physics.max_tracking_error_cm
                and object_humanoid_collision_filter_passed
            )
        elif object_physics_mode == "dynamic_contact":
            object_physics_passed = bool(
                dynamic_object_samples > 0
                and dynamic_object_teleport_count == 1
                and reference_drive_disabled
                and object_humanoid_collision_filter_passed
            )
        else:
            object_physics_passed = bool(
                dynamic_object_samples > 0
                and dynamic_object_teleport_count == 1
                and reference_drive_disabled
                and object_humanoid_collision_filter_passed
                and dynamic_object_bilateral_contact_frames > 0
                and dynamic_object_grasp_acquired_count == 1
                and (
                    not request.object_physics.grasp_secondary_hand_enabled
                    or dynamic_object_secondary_grasp_acquired_count == 1
                )
                and dynamic_object_grasp_broken_count == 0
                and dynamic_object_max_lift_height_cm >= 5.0
            )
        requested_g1_controller = requested_controller
        fall_height_cm = 100.0 * float(getattr(request.humanoid_config, "physical_navigation_fall_height_m", 0.45))
        final_g1_root_tracking_error_cm = 0.0
        g1_route_progress_ratio = 1.0
        if g1_actual_root_positions_m and g1_reference_root_positions_m:
            actual_roots = np.asarray(g1_actual_root_positions_m, dtype=float)
            reference_roots = np.asarray(g1_reference_root_positions_m, dtype=float)
            final_g1_root_tracking_error_cm = 100.0 * float(np.linalg.norm(
                actual_roots[-1] - reference_roots[-1]
            ))
            reference_displacement = reference_roots[-1, :2] - reference_roots[0, :2]
            denominator = float(np.dot(reference_displacement, reference_displacement))
            if denominator > 1.0e-9:
                actual_displacement = actual_roots[-1, :2] - actual_roots[0, :2]
                g1_route_progress_ratio = float(
                    np.dot(actual_displacement, reference_displacement) / denominator
                )
        twist2_execution_passed = bool(
            requested_g1_controller != "twist2_reference"
            or (
                g1_twist2_samples == len(actor_locations)
                and g1_controllers == {"twist2_reference"}
                and max_g1_twist2_action_rms > 0.01
                and max_g1_twist2_locomotion_blend > 0.50
                and g1_fallen_frames == 0
                and max_g1_root_writes_during_replay == 0
                and minimum_g1_root_height_cm >= fall_height_cm
                and final_g1_root_tracking_error_cm <= 50.0
                and g1_route_progress_ratio >= 0.80
            )
        )
        direct_qpos_pd_requested = bool(
            requested_g1_controller == "reference_replay"
            and requested_execution_mode == "position_target"
        )
        direct_qpos_pd_execution_passed = bool(
            not direct_qpos_pd_requested
            or (
                g1_dynamic_samples == len(actor_locations)
                and g1_controllers == {"reference_replay"}
                and g1_execution_modes == {"position_target"}
                and g1_policy_solver_used_frames == 0
                and g1_direct_root_drive_enabled_frames == len(actor_locations)
                and max_g1_direct_root_drive_samples > 0
                and max_g1_root_writes_during_replay == 0
                and max_g1_joint_target_commands >= len(actor_locations)
            )
        )
        direct_qpos_pd_motion_quality_passed = bool(
            not direct_qpos_pd_requested
            or (
                g1_fallen_frames == 0
                and minimum_g1_root_height_cm >= fall_height_cm
                and g1_route_progress_ratio >= 0.80
            )
        )
        kinematic_replay_requested = bool(
            articulated_readback
            and requested_g1_controller == "reference_replay"
            and requested_execution_mode == "kinematic_replay"
        )
        kinematic_replay_execution_passed = bool(
            not kinematic_replay_requested
            or (
                g1_kinematic_samples == len(actor_locations)
                and g1_controllers == {"reference_replay"}
                and g1_execution_modes == {"kinematic_replay"}
                and g1_policy_solver_used_frames == 0
                and max_g1_root_writes_during_replay >= len(actor_locations)
            )
        )
        # Check the authored floating root and the configured reference joints.
        kinematic_replay_fidelity_passed = bool(
            not kinematic_replay_requested
            or (
                max_g1_root_tracking_error_cm <= 0.01
                and max_g1_joint_target_rms_error_rad <= 1.0e-5
                and max_g1_joint_target_max_error_rad <= 1.0e-5
            )
        )
        dynamic_execution_passed = bool(
            twist2_execution_passed and direct_qpos_pd_execution_passed
            and kinematic_replay_execution_passed
            and kinematic_replay_fidelity_passed
        )
        requested_views = {mount.view for mount in request.camera_mounts}
        if requested_views and articulated_readback:
            camera_mounts_passed &= requested_views.issubset(camera_mount_sources)
        grounded_transport_support = None
        if ground_support is not None:
            from moveanyx.contact.grounded_transport_support import measure_grounded_transport

            grounded_transport_support = dict(measure_grounded_transport(grounded_support_trace),
                                               trace=grounded_support_trace,
                                               sole_length_cm=ground_support.sole_length_cm)
            foot_lock_passed = foot_lock_passed and grounded_transport_support["passed"]
        ground_object_support = {"required": grounded_interaction}
        if grounded_interaction:
            support_height = request.box_support_height_cm if level_grounded_box else request.ground_height_cm
            ground_object_support.update(grounded_object_metrics(object_contact_trace, object_manifest, task_role, support_height))
            ground_object_support["support_height_cm"] = support_height
        # The baked animation is compressed by UE. Use the same centimetre
        # pose tolerance as the legacy skeletal readback.
        authored_root_tolerance_cm = 1.0
        authored_root_passed = not authored_track or max_authored_pelvis_error < authored_root_tolerance_cm
        measured_authored_grounding = bool(authored_track and request.foot_grounding_enabled and (
            manifest["skeletal_replay"][track_role].get("kinematics_file")
            or getattr(backend, "hoi_nav_supports_articulated_soles", False)))
        ground_contact_required = bool(skeletal and (not authored_track or measured_authored_grounding))
        if measured_authored_grounding:
            ground_contact_passed = (foot_grounding_evaluated_frames == len(plan.source_frames)
                and foot_grounding_accepted_frames == foot_grounding_evaluated_frames
                and minimum_grounded_gap_cm >= -0.5)
        passed = bool(
            runtime_alignment_passed and final_error < 0.1
            and authored_root_passed
            and (not grounded_interaction or ground_object_support["passed"])
            and (not object_endpoints["required"] or object_endpoints["passed"])
            and (not root_route_metrics["required"] or root_route_metrics.get("passed", False))
            and visibility_passed and skeletal_state_passed and camera_mounts_passed
            and object_physics_passed
            and dynamic_execution_passed
            and (not (qpos_readback and hand_driven_object and not authored_custom_pose)
                 or (hand_contact_error_available and hand_contact_passed))
            and (not ground_contact_required or (
                ground_contact_passed
                and (not foot_lock_enabled or foot_lock_passed)
                and (authored_track or authored_custom_pose or (hand_contact_passed and elbow_constraint_passed))
            ))
        )
        object_relative_quality=None
        if relative_policy and not source_geometry_only:
            from moveanyx.contact.object_relative_quality import measure_object_relative_contact
            measure_contacts = (measure_object_relative_contact if contact_strategy is None
                                else contact_strategy.measure_contacts)
            object_relative_quality=measure_contacts(object_contact_trace,object_manifest if named_track else task_manifest,
                embodiment=plan.embodiment_name,replay_root=articulation.root if named_track else replay,
                **({"named_replay":articulation} if named_track and contact_strategy is None else {}))
            hand_contact_error_available=bool(object_relative_quality.get("available"))
            # The complete verdict also includes elbow limits and motion
            # fidelity. Report those separately from actual material contact.
            hands=object_relative_quality.get("hands",{})
            hand_contact_passed=bool(hand_contact_error_available and hands and
                                     all(h.get("passed") for h in hands.values()))
            elbow_constraint_passed=bool(object_relative_quality.get("pose",{}).get("passed") and object_relative_quality.get("original_source_pose",{}).get("passed"))
            max_hand_contact_error_cm=max((h.get("maximum_material_error_cm",0.) for h in object_relative_quality.get("hands",{}).values()),default=float("inf"))
            max_hand_contact_error_key="final_fixed_material_contact_in_object_frame"
            hand_contact_tolerance_cm=object_relative_quality.get("material_tolerance_cm",.05)
            hand_contact_validation=dict(required=True,available=hand_contact_error_available,passed=hand_contact_passed,
                source=max_hand_contact_error_key,tolerance_cm=hand_contact_tolerance_cm,maximum_error_cm=max_hand_contact_error_cm)
            for diagnostic in (ground_hand_surface,ground_palm_contact,ground_hand_orientation):
                diagnostic.update(required=False,superseded_by='object_relative_quality; raw measurements retained')
            passed=bool(object_relative_quality.get("passed") and runtime_alignment_passed and max_error<1e-3 and final_error<.1
                and authored_root_passed
                and (not grounded_interaction or ground_object_support.get("passed"))
                and object_endpoints.get("available") and object_endpoints.get("passed")
                and visibility_passed and skeletal_state_passed and camera_mounts_passed
                and object_physics_passed and dynamic_execution_passed
                and (not ground_contact_required or ground_contact_passed))
        object_trace_metrics = _object_trace_metrics(object_contact_trace)
        hinge_readbacks = [(key, value) for row in object_contact_trace
                           for key, value in row.get("hinge_limits", {}).items()
                           if key.startswith(f"{track_role}_")]
        hinge_excess = [v for k, v in hinge_readbacks if k.endswith("_limit_excess_degrees")]
        maximum_hinge_limit_excess = max(hinge_excess, default=None)
        maximum_hinge_step = max((v for k, v in hinge_readbacks if k.endswith("_flexion_step_degrees")),
                                 default=None)
        if maximum_hinge_limit_excess is not None and not (authored_track or authored_custom_pose):
            allowed_step = 240. / float(manifest["fps"])
            passed &= maximum_hinge_limit_excess <= .2 and (
                maximum_hinge_step is None or maximum_hinge_step <= allowed_step + .2)
        report_payload = {
            "passed": passed,
            "interaction_type": request.interaction_type,
            "native_authored_motion": request.native_authored_motion,
            "object_relative_quality": object_relative_quality,
            "maximum_hinge_limit_excess_degrees": maximum_hinge_limit_excess,
            "maximum_hinge_step_degrees": maximum_hinge_step,
            "hinge_limit_readbacks": len(hinge_excess),
            "source_geometry_only": bool(source_geometry_only and relative_policy),
            "ground_object_support": ground_object_support,
            "task_hand_pose_policy": task_hand_pose_policy,
            "interaction_motion_quality": interaction_motion_quality,
            "hand_contact_required": not (authored_custom_pose or authored_track) or relative_policy,
            "elbow_constraints_required": not (authored_custom_pose or authored_track) or relative_policy,
            "ground_hand_surface": ground_hand_surface,
            "ground_palm_contact": ground_palm_contact,
            "ground_hand_orientation": ground_hand_orientation,
            "pipeline": "walkanywhere-default-hiphi-contact-retarget-v1",
            "native_interaction_stance": native_stance_report,
            "embodiment": plan.embodiment_name,
            "replay": str(replay),
            "frames": int(len(plan.actor_locations_cm)),
            "start_cm": list(map(float, request.start_cm)),
            "goal_cm": list(map(float, request.goal_cm)),
            "route_anchor": request.route_anchor,
            "route_waypoints_cm": [
                list(map(float, point)) for point in (
                    request.route_waypoints_cm
                    if len(request.route_waypoints_cm)
                    else (request.start_cm, request.goal_cm)
                )
            ],
            "humanoid_route_waypoints_cm": [
                list(map(float, point))
                for point in request.humanoid_route_waypoints_cm
            ],
            "planned_actor_start_cm": list(map(float, actor_locations[0])),
            "planned_actor_goal_cm": list(map(float, actor_locations[-1])),
            "route_distance_cm": plan.route_distance_cm,
            "walking_speed_cm_s": plan.walking_speed_cm_s,
            "walking_time_seconds": plan.walking_time_seconds,
            "playback_rate": plan.playback_rate,
            "loop_count": plan.loop_count,
            "complete_loops": plan.complete_loops,
            "partial_loop_fraction": plan.partial_loop_fraction,
            "transition_seconds": plan.transition_seconds,
            "arrival_transition_seconds": plan.arrival_transition_seconds,
            "carry_loop_frames": (
                list(request.carry_loop_frames)
                if request.carry_loop_frames is not None else None
            ),
            "lower_body_locomotion_animation_asset": (
                request.lower_body_locomotion_animation_asset
            ),
            "lower_body_locomotion_reference_speed_cm_s": (
                locomotion_reference_speed_cm_s
            ),
            "lower_body_locomotion_forward_yaw_degrees": (
                locomotion_forward_yaw_degrees
            ),
            "lower_body_target_locomotion_forward_yaw_degrees": (
                target_locomotion_forward_yaw_degrees
            ),
            "lower_body_locomotion_play_rate": locomotion_play_rate,
            "lower_body_locomotion_blend_weight": (
                request.lower_body_locomotion_blend_weight
            ),
            "source_authored_speed_cm_s": (
                plan.walking_speed_cm_s / plan.playback_rate
            ),
            "twist2_arrival_hold_frames": arrival_hold_frames,
            "twist2_arrival_hold_index": arrival_hold_index,
            "max_runtime_error_cm": max_error,
            "max_skeletal_object_error_cm": max_skeletal_object_error,
            "authored_object_path_alignment_expected": not hand_driven_object,
            "hand_driven_object_alignment_passed": hand_driven_object_alignment_passed,
            "grasp_closure": grasp_closure,
            "rigid_carry_grasp": rigid_carry,
            "full_grasp_contact": full_grasp,
            "object_endpoint_geometry": object_endpoints,
            "object_fit_residual_stage": "authored_pose_before_hand_ik",
            "object_hand_drive_error_available": object_hand_drive_error_available,
            "max_object_hand_drive_error_cm": max_object_hand_drive_error_cm,
            "max_object_hand_drive_frame": max_object_hand_drive_frame,
            "max_bilateral_object_hand_drive_error_cm": (
                max_bilateral_object_hand_drive_error_cm
            ),
            "bilateral_object_hand_drive_frames": bilateral_object_hand_drive_frames,
            "max_bilateral_object_hand_drive_frame": max_bilateral_object_hand_drive_frame,
            "max_bilateral_object_hand_drive_state": (
                max_bilateral_object_hand_drive_state
            ),
            "max_object_hand_drive_state": max_object_hand_drive_state,
            "object_hand_drive_tolerance_cm": 2.0,
            "max_smplx_pelvis_error_cm": max_smplx_pelvis_error,
            "max_smplx_object_pelvis_error_cm": max_smplx_object_pelvis_error,
            "runtime_alignment_passed": runtime_alignment_passed,
            "object_relative_placement": relative_placement,
            "max_native_g1_source_root_error_cm": max_native_source_root_error,
            "max_native_input_root_error_cm": max_native_source_root_error,
            "requested_g1_controller": requested_g1_controller,
            "requested_g1_execution_mode": requested_execution_mode,
            "g1_controllers": sorted(g1_controllers),
            "g1_execution_modes": sorted(g1_execution_modes),
            "g1_dynamic_samples": g1_dynamic_samples,
            "g1_kinematic_samples": g1_kinematic_samples,
            "g1_policy_solver_used_frames": g1_policy_solver_used_frames,
            "g1_direct_root_drive_enabled_frames": (
                g1_direct_root_drive_enabled_frames
            ),
            "max_g1_direct_root_drive_samples": max_g1_direct_root_drive_samples,
            "max_g1_direct_root_drive_force_n": max_g1_direct_root_drive_force_n,
            "max_g1_direct_root_drive_torque_nm": max_g1_direct_root_drive_torque_nm,
            "max_g1_joint_target_rms_error_rad": (
                max_g1_joint_target_rms_error_rad
            ),
            "max_g1_joint_target_max_error_rad": (
                max_g1_joint_target_max_error_rad
            ),
            "max_g1_joint_target_commands": max_g1_joint_target_commands,
            "g1_twist2_samples": g1_twist2_samples,
            "g1_twist2_hoi_output_modes": sorted(g1_twist2_hoi_output_modes),
            "max_g1_twist2_hoi_upper_body_blend": (
                max_g1_twist2_hoi_upper_body_blend
            ),
            "max_g1_twist2_action_rms": max_g1_twist2_action_rms,
            "max_g1_twist2_locomotion_blend": max_g1_twist2_locomotion_blend,
            "max_g1_root_tracking_error_cm": max_g1_root_tracking_error_cm,
            "final_g1_root_tracking_error_cm": final_g1_root_tracking_error_cm,
            "g1_route_progress_ratio": g1_route_progress_ratio,
            "minimum_g1_root_height_cm": (
                minimum_g1_root_height_cm
                if math.isfinite(minimum_g1_root_height_cm) else None
            ),
            "g1_fallen_frames": g1_fallen_frames,
            "max_g1_root_writes_during_replay": max_g1_root_writes_during_replay,
            "twist2_execution_passed": twist2_execution_passed,
            "direct_qpos_pd_requested": direct_qpos_pd_requested,
            "direct_qpos_pd_execution_passed": direct_qpos_pd_execution_passed,
            "direct_qpos_pd_motion_quality_passed": (
                direct_qpos_pd_motion_quality_passed
            ),
            "kinematic_replay_requested": kinematic_replay_requested,
            "kinematic_replay_execution_passed": (
                kinematic_replay_execution_passed
            ),
            "kinematic_replay_fidelity_passed": (
                kinematic_replay_fidelity_passed
            ),
            "dynamic_execution_passed": dynamic_execution_passed,
            "object_physics": request.object_physics.to_payload(),
            "object_physics_passed": object_physics_passed,
            "dynamic_object_samples": dynamic_object_samples,
            "dynamic_object_force_samples": dynamic_object_force_samples,
            "dynamic_object_teleport_count": dynamic_object_teleport_count,
            "dynamic_object_filtered_humanoid_colliders": (
                dynamic_object_filtered_humanoid_colliders
            ),
            "dynamic_object_active_hand_colliders": (
                dynamic_object_active_hand_colliders
            ),
            "dynamic_object_left_contact_frames": (
                dynamic_object_left_contact_frames
            ),
            "dynamic_object_right_contact_frames": (
                dynamic_object_right_contact_frames
            ),
            "dynamic_object_bilateral_contact_frames": (
                dynamic_object_bilateral_contact_frames
            ),
            "dynamic_object_grasp_acquired_count": (
                dynamic_object_grasp_acquired_count
            ),
            "dynamic_object_grasp_released_count": (
                dynamic_object_grasp_released_count
            ),
            "dynamic_object_grasp_broken_count": (
                dynamic_object_grasp_broken_count
            ),
            "dynamic_object_secondary_grasp_acquired_count": (
                dynamic_object_secondary_grasp_acquired_count
            ),
            "dynamic_object_secondary_grasp_released_count": (
                dynamic_object_secondary_grasp_released_count
            ),
            "dynamic_object_grasp_acquisition_kind": (
                dynamic_object_grasp_acquisition_kind
            ),
            "dynamic_object_max_lift_height_cm": (
                dynamic_object_max_lift_height_cm
            ),
            "dynamic_object_min_left_surface_distance_cm": (
                min(dynamic_object_left_surface_distances_cm)
                if dynamic_object_left_surface_distances_cm else None
            ),
            "dynamic_object_min_right_surface_distance_cm": (
                min(dynamic_object_right_surface_distances_cm)
                if dynamic_object_right_surface_distances_cm else None
            ),
            "dynamic_object_reference_drive_disabled": reference_drive_disabled,
            "object_humanoid_collision_filter_passed": (
                object_humanoid_collision_filter_passed
            ),
            "max_dynamic_object_tracking_error_cm": max_dynamic_object_tracking_error_cm,
            "max_dynamic_object_force_n": max_dynamic_object_force_n,
            "max_dynamic_object_torque_nm": max_dynamic_object_torque_nm,
            "dynamic_object_jitter_rms_cm_per_frame2": (
                dynamic_object_jitter_rms_cm_per_frame2
            ),
            "dynamic_object_force_delta_rms_n": dynamic_object_force_delta_rms_n,
            "max_camera_mount_position_error_cm": max_camera_mount_position_error,
            "max_camera_mount_quaternion_error": max_camera_mount_quaternion_error,
            "camera_mount_position_errors_by_name_cm": camera_mount_position_errors_by_name,
            "camera_mount_position_error_frames_by_name": camera_mount_position_error_frames_by_name,
            "minimum_visible_ankle_z_cm": (
                minimum_visible_ankle_z_cm
                if math.isfinite(minimum_visible_ankle_z_cm) else None
            ),
            "support_ankle_range_cm": (
                support_ankle_range_cm if math.isfinite(support_ankle_range_cm) else None
            ),
            "maximum_support_ground_error_cm": maximum_support_ground_error_cm,
            "ground_contact_available": ground_contact_available,
            "ground_contact_required": ground_contact_required,
            "ground_contact_passed": ground_contact_passed,
            "authored_root_max_error_cm": max_authored_pelvis_error if authored_track else None,
            "authored_root_tolerance_cm": authored_root_tolerance_cm if authored_track else None,
            "authored_root_passed": bool(authored_root_passed) if authored_track else None,
            "walking_ground_support": walking_ground_support,
            "foot_grounding_enabled": request.foot_grounding_enabled,
            "foot_grounding_available": foot_grounding_available,
            "foot_grounding_evaluated_frames": foot_grounding_evaluated_frames,
            "foot_grounding_accepted_frames": foot_grounding_accepted_frames,
            "minimum_grounded_gap_cm": (
                minimum_grounded_gap_cm
                if math.isfinite(minimum_grounded_gap_cm) else None
            ),
            "maximum_grounded_gap_cm": (
                maximum_grounded_gap_cm
                if math.isfinite(maximum_grounded_gap_cm) else None
            ),
            "foot_grounding_samples": foot_grounding_samples,
            "ankle_motion": ankle_motion_metrics(object_contact_trace, prefix=trace_prefix)
            if object_contact_trace else {},
            "foot_lock_available": foot_lock_available,
            "foot_lock_active_frames": foot_lock_active_frames,
            "foot_lock_side_active_frames": foot_lock_side_active_frames,
            "foot_lock_side_capture_counts": foot_lock_side_capture_counts,
            "foot_lock_side_max_error_cm": foot_lock_side_max_error_cm,
            "foot_lock_locomotion_frame_count": locomotion_frame_count,
            "foot_lock_side_locomotion_active_frames": foot_lock_side_locomotion_active_frames,
            "foot_lock_side_locomotion_capture_counts": foot_lock_side_locomotion_capture_counts,
            "foot_lock_side_locomotion_constrained_frames": foot_lock_side_locomotion_constrained_frames,
            "foot_lock_side_locomotion_contact_counts": foot_lock_side_locomotion_contact_counts,
            "foot_lock_side_locomotion_max_contact_error_cm": foot_lock_side_locomotion_max_contact_error_cm,
            "foot_lock_bilateral_full_plant_locomotion_passed": foot_lock_bilateral_full_plant_locomotion_passed,
            "foot_lock_bilateral_locomotion_passed": foot_lock_bilateral_locomotion_passed,
            "foot_lock_locomotion_trace": foot_lock_locomotion_trace,
            "support_contact_frames": support_contact_frames,
            "support_unlocked_contact_frames": support_unlocked_contact_frames,
            "max_support_anchor_step_cm": max_support_anchor_step_cm,
            "max_foot_lock_error_cm": max_foot_lock_error_cm,
            "max_foot_lock_error_frame": max_foot_lock_error_frame,
            "max_foot_lock_error_state": max_foot_lock_error_state,
            "foot_lock_passed": foot_lock_passed,
            "foot_lock_geometry": foot_lock_geometry,
            "grounded_transport_support": grounded_transport_support,
            "foot_lock_validation_skipped": not foot_lock_enabled,
            "preserved_authored_grounding": preserve_authored_grounding,
            "hand_contact_error_available": hand_contact_error_available,
            "max_hand_contact_error_cm": max_hand_contact_error_cm,
            "max_hand_contact_error_frame": max_hand_contact_error_frame,
            "max_hand_contact_error_key": max_hand_contact_error_key,
            "max_hand_contact_state": max_hand_contact_state,
            "hand_contact_tolerance_cm": hand_contact_tolerance_cm,
            "hand_contact_passed": hand_contact_passed,
            "hand_contact_validation": hand_contact_validation,
            "elbow_constraint_available": elbow_constraint_available,
            "minimum_elbow_flexion_degrees": (
                minimum_elbow_flexion_degrees
                if math.isfinite(minimum_elbow_flexion_degrees) else None
            ),
            "minimum_elbow_outward_dot": (
                minimum_elbow_outward_dot
                if math.isfinite(minimum_elbow_outward_dot) else None
            ),
            "minimum_elbow_pole_alignment": (
                minimum_elbow_pole_alignment
                if math.isfinite(minimum_elbow_pole_alignment) else None
            ),
            "minimum_elbow_flexion_frame": minimum_elbow_flexion_frame,
            "minimum_elbow_outward_frame": minimum_elbow_outward_frame,
            "minimum_elbow_flexion_key": minimum_elbow_flexion_key,
            "minimum_elbow_outward_key": minimum_elbow_outward_key,
            "minimum_elbow_pole_alignment_frame": (
                minimum_elbow_pole_alignment_frame
            ),
            "minimum_elbow_pole_alignment_key": minimum_elbow_pole_alignment_key,
            "max_elbow_flexion_step_degrees": max_elbow_flexion_step_degrees,
            "max_elbow_flexion_step_frame": max_elbow_flexion_step_frame,
            "max_elbow_flexion_step_key": max_elbow_flexion_step_key,
            "elbow_motion_trace": elbow_motion_trace,
            "minimum_elbow_state": minimum_elbow_state,
            "minimum_elbow_flexion_tolerance_degrees": (
                minimum_elbow_flexion_tolerance_degrees
            ),
            "minimum_elbow_outward_dot_tolerance": (
                minimum_elbow_outward_dot_tolerance
            ),
            "minimum_elbow_pole_alignment_tolerance": (
                minimum_elbow_pole_alignment_tolerance
            ),
            "maximum_elbow_flexion_step_tolerance_degrees": (
                maximum_elbow_flexion_step_tolerance_degrees
            ),
            "elbow_constraint_passed": elbow_constraint_passed,
            "maximum_task_object_offset_cm": float(
                np.linalg.norm(task_object_offsets, axis=1).max()
            ),
            "camera_mount_sources": camera_mount_sources,
            "camera_mounts_passed": bool(camera_mounts_passed),
            "final_position_error_cm": final_error,
            "planned_final_position_error_cm": planned_final_error,
            "final_position_error_source": ("runtime_object_geometry_centre" if object_endpoints["required"]
                                            else "runtime_root_xy" if root_route_metrics["required"]
                                            else "planned_route_endpoint"),
            "root_route_metrics": root_route_metrics,
            "visibility_passed": bool(visibility_passed),
            "skeletal_state_passed": bool(skeletal_state_passed),
            "source_replay_representation": manifest.get(
                "replay_representation", "procedural_mesh",
            ),
            "replay_representation": runtime_representation,
            "replay_ground_visible": False,
            "skeletal_samples": skeletal_samples,
            "object_contact_trace": object_contact_trace,
            "object_trace_metrics": object_trace_metrics,
        }
        if dynamic_object_actual_positions_m:
            np.savez_compressed(
                output / "object_physics_trace.npz",
                actual_positions_m=np.asarray(dynamic_object_actual_positions_m),
                reference_positions_m=np.asarray(dynamic_object_reference_positions_m),
                tracking_errors_cm=np.asarray(dynamic_object_tracking_errors_cm),
                forces_n=np.asarray(dynamic_object_forces_n),
                left_hand_contact=np.asarray(dynamic_object_left_contacts, dtype=bool),
                right_hand_contact=np.asarray(dynamic_object_right_contacts, dtype=bool),
                left_hand_raw_contact=np.asarray(
                    dynamic_object_raw_left_contacts, dtype=bool,
                ),
                right_hand_raw_contact=np.asarray(
                    dynamic_object_raw_right_contacts, dtype=bool,
                ),
                grasp_active=np.asarray(dynamic_object_grasp_active, dtype=bool),
                grasp_secondary_active=np.asarray(
                    dynamic_object_secondary_grasp_active, dtype=bool,
                ),
                lift_heights_cm=np.asarray(dynamic_object_lift_heights_cm),
                contact_forces_n=np.asarray(dynamic_object_contact_forces_n),
                left_hand_surface_distances_cm=np.asarray(
                    dynamic_object_left_surface_distances_cm,
                ),
                right_hand_surface_distances_cm=np.asarray(
                    dynamic_object_right_surface_distances_cm,
                ),
            )
            report_payload["object_physics_trace"] = str(
                output / "object_physics_trace.npz"
            )
        if g1_actual_root_positions_m:
            np.savez_compressed(
                output / "g1_execution_trace.npz",
                actual_root_positions_m=np.asarray(g1_actual_root_positions_m),
                reference_root_positions_m=np.asarray(g1_reference_root_positions_m),
                actual_root_velocities_m_s=np.asarray(g1_actual_root_velocities_m_s),
                reference_root_velocities_m_s=np.asarray(
                    g1_reference_root_velocities_m_s
                ),
                actual_root_yaw_degrees=np.asarray(g1_actual_root_yaw_degrees),
                reference_root_yaw_degrees=np.asarray(g1_reference_root_yaw_degrees),
                joint_target_rms_errors_rad=np.asarray(
                    g1_joint_target_rms_errors_rad
                ),
                joint_target_max_errors_rad=np.asarray(
                    g1_joint_target_max_errors_rad
                ),
                joint_target_command_counts=np.asarray(
                    g1_joint_target_command_counts
                ),
                direct_root_drive_forces_n=np.asarray(
                    g1_direct_root_drive_forces_n
                ),
                direct_root_drive_torques_nm=np.asarray(
                    g1_direct_root_drive_torques_nm
                ),
            )
            report_payload["g1_execution_trace"] = str(
                output / "g1_execution_trace.npz"
            )
        if request.object_appearance is not None:
            report_payload["object_appearance"] = object_appearance_report
        if request.humanoid_appearance is not None:
            report_payload["humanoid_appearance"] = humanoid_appearance_report
        if request.extra_hand and skeletal and task_hand_pose_policy == "carry_grasp_v1":
            diagnostics = dict(requested=True, applied=False,
                               reason=skeletal_extra_error or "Evaluating measured UE poses")
            report_payload["extra_hand"] = diagnostics
            write_hoi_nav_report(output, report_payload)
            if skeletal_extra is not None:
                try:
                    diagnostics.update(skeletal_extra.refine(object_contact_trace, grasp_object_part, manifest["fps"]))
                except (KeyError, TypeError, ValueError, OSError, NotImplementedError) as error:
                    diagnostics["reason"] = str(error)
        elif request.extra_hand:
            from moveanyx.hoi.search_refinement import export_surface_playback
            display = HiphiHoiNavResult(replay, output / "result.json",
                                       len(plan.actor_locations_cm), max_error, final_error)
            diagnostics = dict(requested=True, applied=False)
            report_payload["extra_hand"] = dict(diagnostics, reason="refining final surface")
            write_hoi_nav_report(output, report_payload)
            try:
                model = request.action.smplx_model or _smplx_model(original_source_replay)
                diagnostics.update(export_surface_playback(
                    display, model, report_payload, original_source_replay, extra_hand=True))
                diagnostics["display_mesh"] = str(output / "surface_playback" / "display_mesh.npz")
            except (ValueError, OSError, NotImplementedError) as error:
                diagnostics["reason"] = str(error)
            report_payload["extra_hand"] = diagnostics
        report = write_hoi_nav_report(output, report_payload)
        if not passed and raise_on_verification_failure:
            raise RuntimeError(
                f"HoiNav replay verification failed; report: {report} "
                f"(runtime_alignment={runtime_alignment_passed}, "
                f"final_error_cm={final_error:.6g}, visibility={visibility_passed})"
            )
        return HiphiHoiNavResult(
            replay, report, len(plan.actor_locations_cm), max_error, final_error,
            verification=report_payload,
        )
    finally:
        expected.close()
        if actor is not None and not actor_handed_off:
            world._call(lambda: world.backend.destroy_hoi_nav_replay(actor))
