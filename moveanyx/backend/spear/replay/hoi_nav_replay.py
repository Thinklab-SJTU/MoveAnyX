"""SPEAR runtime adapter for framework-owned HiPHI HoiNav replays."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from moveanyx.interactions.constraints import HoiContactStrategy
from moveanyx.replay.tracks import (
    PairedSkeletalTracks, normalize_replay_embodiment, paired_contact_model,
    paired_replay_track, paired_track_uses_legacy_adapter,
)


class _ReplayGroundSupport:
    def __init__(self, profile, carry_transport=False, *, allow_short_recovery=False):
        import numpy as np
        from moveanyx.contact.grounded_transport_support import GroundedTransportSupport

        self.pose_prefix = profile["pose_prefix"]
        self.carry_transport = carry_transport
        self.soles = tuple(np.asarray(foot["sole_points_cm"]) for foot in profile["feet"])
        self.sole_length_cm = max(float(np.linalg.norm(np.ptp(sole, axis=0))) for sole in self.soles)
        self.support = GroundedTransportSupport(self.sole_length_cm, allow_short_recovery=allow_short_recovery)
        self.rendered_soles = None
        self.rendered_gaps = None
        self.rendered_material_error = None
        self.rendered_pelvis = None
        self.pelvis_correction_cm = 0.
        self.reach_demand_cm = 0.
        self.initial_support = None
        self.adapt_stride = allow_short_recovery
        self.landing_geometry = None

    def _world_soles(self, state):
        from scipy.spatial.transform import Rotation

        poses = [state[f"{self.pose_prefix}_{side}_ankle"] for side in ("left", "right")]
        return [Rotation.from_quat(pose[3:7]).apply(local) + pose[:3]
                for pose, local in zip(poses, self.soles, strict=True)]

    def update(self, state, dt, route_location=None):
        soles = self._world_soles(state)
        centres = [sole[:, :2].mean(axis=0) for sole in soles]
        displayed = None if self.rendered_soles is None else [sole[:, :2].mean(axis=0) for sole in self.rendered_soles]
        extended=max(self.reach_demand_cm,self.pelvis_correction_cm)>.65*self.support.reach_cm
        travel = None
        if self.carry_transport and route_location is not None:
            travel = state[f"{self.pose_prefix}_pelvis"][:2], route_location[:2]
        handoff=self.support.update(centres,
                                    [sole[:, 2].min() for sole in soles],dt,
                                    displayed_centres=displayed,displayed_gaps=self.rendered_gaps,
                                    material_error_cm=self.rendered_material_error,prefer_transfer=extended,
                                    carry_travel=travel,displayed_pelvis_cm=self.rendered_pelvis,
                                    initial_support=self.initial_support, landing_geometry=self.landing_geometry)
        if handoff.swing_center_cm is not None:
            offset = handoff.swing_center_cm - centres[1 - handoff.foot]
            return handoff, offset
        # During a corner, the other shoe can be near the floor without
        # advancing along the old stance direction. Let it settle when the
        # planted leg extends, then wait for the measured landing to transfer.
        if (extended and self.support.age>=.2 and self.rendered_gaps is not None
            and 0.<=self.rendered_gaps[1-handoff.foot]<=.28*self.sole_length_cm):
            handoff=replace(handoff,prepare_landing=True,landing_offset_cm=None)
        return handoff, handoff.landing_offset_cm

    def prime(self, state):
        """Carry a displayed contact across the pickup-to-walking handoff."""
        if not self.carry_transport:
            return
        displacement = self.measure_step(state)
        feet = {foot["side"]: foot for foot in state.get("foot_grounding", {}).get("feet", ())}
        candidates = []
        for index, side in enumerate(("left", "right")):
            foot = feet.get(side, {})
            hit = foot.get("after_ground_hit", foot.get("ground_hit", False))
            gap = abs(self.rendered_gaps[index])
            if hit and gap <= .5 * self.support.contact_band_cm:
                plant = foot.get("plant", {})
                supported = plant.get("locked") and plant.get("lock_satisfied")
                candidates.append((not supported, displacement[index], gap, index))
        self.initial_support = min(candidates)[-1] if candidates else None

    def measure_step(self, state):
        import numpy as np

        soles = self._world_soles(state)
        previous = self.rendered_soles
        self.rendered_soles = soles
        grounding = state.get("foot_grounding", {})
        self.reach_demand_cm = grounding.get("transport_reach_demand_cm", 0.)
        feet = {foot["side"]: foot for foot in grounding.get("feet", ())}
        self.rendered_gaps = [feet.get(side, {}).get("after_gap_cm", np.inf) for side in ("left", "right")]
        self.landing_geometry = None
        hits = [feet.get(side, {}).get("after_ground_hit", feet.get(side, {}).get("ground_hit", False))
                for side in ("left", "right")]
        if self.adapt_stride and all(hits) and np.isfinite(self.rendered_gaps).all():
            chains = [[state.get(f"{self.pose_prefix}_{side}_{role}")
                       for role in ("hip", "knee", "ankle")] for side in ("left", "right")]
            if all(p is not None and len(p) >= 3 for chain in chains for p in chain):
                sole_frames = [(sole[:, :2].mean(axis=0), sole[:, 2].min()) for sole in soles]
                floor = [low-gap for (_,low),gap in zip(sole_frames,self.rendered_gaps,strict=True)]
                self.landing_geometry = ([[p[:3] for p in chain] for chain in chains], sole_frames, floor)
        stance = feet.get(("left", "right")[self.support.foot], {}) if self.support.foot is not None else {}
        self.rendered_material_error = stance.get("landing", {}).get("actual_contact_error_xy_cm")
        planned_pelvis = state.get(f"uncorrected_{self.pose_prefix}_pelvis")
        displayed_pelvis = state.get(f"{self.pose_prefix}_pelvis")
        self.rendered_pelvis = None if displayed_pelvis is None else np.asarray(displayed_pelvis[:2])
        if planned_pelvis is not None and displayed_pelvis is not None:
            self.pelvis_correction_cm = float(np.linalg.norm(
                np.asarray(displayed_pelvis[:3]) - np.asarray(planned_pelvis[:3])))
        else:
            shift = grounding.get("transport_pelvis_shift_cm")
            self.pelvis_correction_cm = 0. if shift is None else float(np.linalg.norm(shift))
        return [0., 0.] if previous is None else [
            float(np.linalg.norm(sole - last, axis=1).max())
            for sole, last in zip(soles, previous, strict=True)]


class SpearHoiNavReplayMixin:
    """Keep Unreal replay actor details behind the SPEAR backend boundary."""

    hoi_nav_supports_level_grounded_box = True

    hoi_nav_supports_ground_push_pull = True
    hoi_nav_supports_articulated_soles = True
    hoi_nav_supports_object_relative_pose = True
    hoi_nav_supports_contact_strategy = True

    @staticmethod
    def make_hoi_nav_ground_support(actor: Any, *, carry_transport=False, allow_short_recovery=False):
        raw = actor.GetReplayTransportSoleProfile()
        profile = raw if isinstance(raw, dict) else json.loads(raw)
        return (_ReplayGroundSupport(profile, carry_transport, allow_short_recovery=allow_short_recovery)
                if profile.get("valid") else None)

    @staticmethod
    def sample_hoi_nav_reference_poses(values, frame_a, frame_b, alpha):
        """Match UE: per-frame SLERP followed by FTransform's normalized lerp."""
        import numpy as np
        from moveanyx.hoi.planning.plan import _sample_poses
        a, b = _sample_poses(values, frame_a), _sample_poses(values, frame_b)
        weight = float(np.clip(alpha, 0., 1.))
        result = a*(1.-weight)+b*weight
        qa, qb = a[...,3:7], b[...,3:7]
        qb = np.where(np.sum(qa*qb,axis=-1,keepdims=True)<0., -qb, qb)
        quat = qa*(1.-weight)+qb*weight
        result[...,3:7] = quat/np.maximum(np.linalg.norm(quat,axis=-1,keepdims=True),1.e-12)
        return result

    def spawn_hoi_nav_replay(
        self, replay: str | Path, embodiment: str, *,
        object_physics: dict[str, Any] | None = None,
        humanoid_config: Any | None = None,
        lower_body_locomotion_animation_asset: str = "",
        lower_body_locomotion_target_animation_asset: str = "",
        foot_grounding_enabled: bool = True,
        foot_lock_enabled: bool = True,
        pickup_foot_plant_enabled: bool | None = None,
        preserve_authored_robot_arms: bool = False,
        contact_strategy: HoiContactStrategy | None = None,
        apply_object_relative_pose: bool = True,
    ) -> Any:
        mode = str((object_physics or {}).get("mode", "kinematic"))
        if mode != "kinematic":
            raise NotImplementedError(
                "SPEAR HoiNav currently supports only kinematic object replay"
            )
        execution_mode = str(getattr(
            humanoid_config, "execution_mode", "kinematic_replay",
        ))
        if execution_mode != "kinematic_replay":
            raise NotImplementedError(
                "SPEAR HoiNav currently supports only kinematic humanoid replay"
            )
        replay_path = Path(replay).expanduser().resolve()
        if replay_path.is_dir():
            replay_path = replay_path / "g1_replay.json"
        if not replay_path.is_file():
            raise FileNotFoundError(replay_path)
        manifest = json.loads(replay_path.read_text(encoding='utf-8'))
        selected = normalize_replay_embodiment(embodiment)
        track = paired_replay_track(manifest, selected)
        show_source = track == "source"
        object_relative = manifest.get('task_hand_pose_policy') == 'object_relative_pose_v2'
        legacy_track = paired_track_uses_legacy_adapter(manifest, track)
        slot = (manifest.get("skeletal_replay") or {}).get(track, {})
        model_path = slot.get("kinematics_file") if foot_grounding_enabled else None
        if model_path is not None:
            model_path = (replay_path.parent / model_path).resolve()
            if not model_path.is_relative_to(replay_path.parent):
                raise ValueError("Mechanical model escapes the replay directory")
            if not model_path.is_file():
                raise FileNotFoundError(model_path)
        if manifest.get('hoi_auto_package') and contact_strategy is None:
            raise ValueError('Native contact packages require an explicit HoiNav contact strategy')
        if contact_strategy is not None and not object_relative:
            raise ValueError('A contact strategy requires an object-relative replay')
        actor = self.game.unreal_service.spawn_actor(
            uclass="AG1ReplayActor", location={"X": 0.0, "Y": 0.0, "Z": 0.0},
        )
        if not actor.LoadReplayFile(Path=str(replay_path)):
            status = actor.GetReplayStatus()
            self.game.unreal_service.destroy_actor(actor=actor)
            raise RuntimeError(f"cannot load HoiNav replay: {status}")
        if not actor.SetReplayVisibility(
            bShowSource=show_source, bShowTarget=not show_source, bShowGround=False,
        ):
            self.game.unreal_service.destroy_actor(actor=actor)
            raise RuntimeError("cannot configure HoiNav replay visibility")
        # With a single clip, configure the body selected for replay. A paired
        # clip declaration can also animate the source demonstration for reference.
        source_gait = lower_body_locomotion_animation_asset
        target_gait = lower_body_locomotion_target_animation_asset
        if not show_source and not target_gait:
            target_gait, source_gait = source_gait, ""
        if show_source and target_gait and not source_gait:
            self.game.unreal_service.destroy_actor(actor=actor)
            raise ValueError("The active source track needs its own gait clip")
        for role, path in (("source", source_gait), ("target", target_gait if not show_source else "")):
            if not path:
                continue
            configure = actor.ConfigureLowerBodyLocomotion if role == "source" else actor.ConfigureTargetLowerBodyLocomotion
            if not configure(AnimationPath=str(path)):
                status = actor.GetReplayStatus()
                self.game.unreal_service.destroy_actor(actor=actor)
                raise RuntimeError(f"cannot configure {role} track locomotion: {status}")
        # A configured mechanical solver owns leg constraints, including its
        # joint limits. Applying a second ankle IK before it distorts its input.
        pickup_plant = foot_lock_enabled if pickup_foot_plant_enabled is None else pickup_foot_plant_enabled
        actor.SetReplayPickupFootPlantEnabled(bEnabled=bool(pickup_plant and model_path is None))
        mechanical = None
        articulated = False
        legacy_hinge_stream = legacy_track and paired_contact_model(manifest, track) == "g1_29dof"
        if model_path is not None:
            from moveanyx.backend.spear.replay.paired_grounding import PairedMechanicalGrounding
            try:
                mechanical = PairedMechanicalGrounding(actor, track, model_path, foot_lock_enabled)
            except Exception:
                self.game.unreal_service.destroy_actor(actor=actor)
                raise
        elif foot_grounding_enabled:
            if legacy_hinge_stream:
                actor.SetReplayRobotFootLockEnabled(bEnabled=bool(foot_lock_enabled))
            else:
                articulated = actor.ConfigureReplayArticulatedGrounding(
                    Track=track, bEnableFootLock=bool(foot_lock_enabled))
                if not articulated:
                    self.game.unreal_service.destroy_actor(actor=actor)
                    raise NotImplementedError(
                        "Replay grounding needs a distinct articulated forefoot or a declared kinematics_file")
        # Free Mixamo locomotion has no hand-object contact target. Preserve
        # local arm animation while the G1 root/legs handle grounding. This
        # explicit opt-in never changes SMPL-X or existing HOI callers.
        if legacy_hinge_stream and mechanical is None and preserve_authored_robot_arms:
            actor.SetReplayRobotPreserveAuthoredArms(bEnabled=True)
        if object_relative and apply_object_relative_pose:
            from moveanyx.backend.spear.replay.object_relative_runtime import NativeObjectRelativeRuntime

            factory = (NativeObjectRelativeRuntime if contact_strategy is None
                       else contact_strategy.create_runtime)
            if not hasattr(self, '_native_object_relative'):
                self._native_object_relative = {}
            try:
                runtime = factory(actor, replay_path, selected)
                if contact_strategy is None and manifest.get("hoi_nav_phases"):
                    from moveanyx.hoi.planning.contact_chain import bind_navigation_contact
                    bind_navigation_contact(runtime)
                self._native_object_relative[id(actor)] = runtime
            except Exception:
                self.game.unreal_service.destroy_actor(actor=actor)
                raise
        if not hasattr(self, "_paired_replay_slots"):
            self._paired_replay_slots = {}
        if mechanical is not None:
            if not hasattr(self, "_paired_grounding"):
                self._paired_grounding = {}
            self._paired_grounding[id(actor)] = mechanical
        if articulated:
            if not hasattr(self, "_paired_articulated_grounding"):
                self._paired_articulated_grounding = set()
            self._paired_articulated_grounding.add(id(actor))
        self._paired_replay_slots[id(actor)] = (selected, track, legacy_track)
        return actor

    def _paired_replay_slot(self, actor: Any, embodiment: str | None) -> tuple[str, bool]:
        binding = getattr(self, "_paired_replay_slots", {}).get(id(actor))
        if binding is None:
            return paired_replay_track({}, "smplx" if embodiment is None else embodiment), True
        body, role, legacy = binding
        if embodiment is not None and normalize_replay_embodiment(embodiment) != body:
            raise ValueError(f"Replay actor is bound to {body!r}, got {embodiment!r}")
        return role, legacy

    def get_hoi_nav_object_relative_calibration(self,actor):
        runtime=getattr(self,'_native_object_relative',{}).get(id(actor))
        return runtime.calibration if runtime is not None else None

    def sample_hoi_nav_approach_geometry(self, replay, embodiment, frame, strategy):
        """Read both authored chains before any task IK on a disposable actor."""
        import numpy as np
        actor = self.spawn_hoi_nav_replay(replay, embodiment, foot_grounding_enabled=False,
            foot_lock_enabled=False, apply_object_relative_pose=False, contact_strategy=strategy)
        def unpack(value):
            return value if isinstance(value, dict) else json.loads(value)
        try:
            arms = unpack(actor.SampleNativeTargetArmGeometry(Frame=float(frame)))
            if arms.get('error'):
                raise RuntimeError(arms['error'])
            pose = unpack(actor.GetReplayStatus())
            sole = unpack(actor.GetReplayTransportSoleProfile())
            length = max((np.linalg.norm(np.ptp(foot['sole_points_cm'], axis=0))
                          for foot in sole.get('feet', ())), default=0.)
            return {**pose, **arms}, float(length)
        finally:
            self.destroy_hoi_nav_replay(actor)

    def sample_hoi_nav_native_arm_geometry(self, replay, frames, embodiment=None):
        """Read the actual UE skeleton before task IK; do not infer it from meshes."""
        manifest = json.loads((Path(replay) / "g1_replay.json").read_text(encoding="utf-8"))
        selected = PairedSkeletalTracks.from_manifest(manifest).target_embodiment if embodiment is None else embodiment
        active_track = paired_replay_track(manifest, selected)
        actor = self.spawn_hoi_nav_replay(replay, selected, foot_grounding_enabled=False,
                                         foot_lock_enabled=False)
        try:
            samples = []
            wanted = set(map(int,frames))
            count = int(manifest["frames"])
            pelvis_track = []
            for frame in range(count):
                value = actor.SampleNativeTargetArmGeometry(Frame=float(frame))
                state = value if isinstance(value, dict) else json.loads(value)
                if state.get("error"):
                    raise RuntimeError(state["error"])
                pelvis_track.append(state[f"{active_track}_pelvis"])
                if frame not in wanted:
                    continue
                samples.append({**{key: value for key, value in state.items()
                                   if key.startswith(("source_", "target_"))}, "frame": int(frame)})
            return {"samples":samples, "pelvis_poses":pelvis_track}
        finally:
            self.destroy_hoi_nav_replay(actor)

    def measure_hoi_nav_authored_floor(self, replay, plan, locations, frames):
        """Read the lower authored sole on the placed route before foot IK."""
        actor = self.spawn_hoi_nav_replay(replay, plan.embodiment_name,
                                         foot_grounding_enabled=False, foot_lock_enabled=False)
        try:
            track, _ = self._paired_replay_slot(actor, plan.embodiment_name)
            gaps = []
            for i in frames:
                self.set_hoi_nav_replay_root_offset(actor, plan.embodiment_name, plan.mesh_root_offsets_actor_cm[i])
                self.set_hoi_nav_replay_blend(
                    actor, float(plan.source_frames[i]), float(plan.source_blend_frames[i]),
                    float(plan.source_blend_alpha[i]), location_cm=locations[i],
                    yaw_degrees=plan.actor_yaw_degrees[i], embodiment=plan.embodiment_name,
                    foot_grounding_enabled=False,
                )
                value = actor.ReadReplaySoleContacts(Track=track)
                feet = (value if isinstance(value, dict) else json.loads(value)).get("feet", ())
                if len(feet) == 2 and all(foot.get("floor_hit") for foot in feet):
                    gaps.append((int(i), min(float(foot["gap_cm"]) for foot in feet)))
            return gaps
        finally:
            self.destroy_hoi_nav_replay(actor)

    def sample_hoi_nav_interaction_geometry(self, replay, frames, embodiment):
        """Sample the same material vertices/anchors used by the runtime IK."""
        from moveanyx.retarget.interaction_grasp import validate_profile
        manifest=json.loads((Path(replay)/"g1_replay.json").read_text())
        if manifest.get("task_hand_pose_policy") != "ground_contact_position_v1":
            validate_profile(manifest)
        actor=self.spawn_hoi_nav_replay(replay,embodiment,
            foot_grounding_enabled=False,foot_lock_enabled=False)
        prefix=paired_replay_track(manifest,embodiment)
        try:
            acquire=int(manifest['hoi_nav_phases']['carry'][0])
            if not actor.SetReplayFrame(Index=acquire):raise RuntimeError(actor.GetReplayStatus())
            wanted=set(map(int,frames));samples=[];pelvis=[]
            for frame in range(int(manifest['frames'])):
                method=actor.SampleNativeInteractionArmGeometry if frame in wanted else actor.SampleNativeTargetArmGeometry
                value=method(Frame=float(frame))
                state=value if isinstance(value,dict) else json.loads(value)
                if state.get('error'):raise RuntimeError(state['error'])
                pelvis.append(state[prefix+'_pelvis'])
                if frame in wanted:samples.append(dict(frame=frame,**state))
            return dict(samples=samples,pelvis_poses=pelvis,
                source='native UE skeleton and captured runtime material grasps')
        finally:self.destroy_hoi_nav_replay(actor)

    def validate_hoi_nav_material_route(self, route):
        """Require the planned route itself to remain on NavMesh; never snap it."""
        import numpy as np
        nav=self.game.get_unreal_object(uclass='UNavigationSystemV1')
        points=np.asarray(route,dtype=float);checked=0;maximum=0.
        for start,end in zip(points[:-1],points[1:]):
            count=max(2,int(np.ceil(np.linalg.norm(end[:2]-start[:2])/20.))+1)
            for t in np.linspace(0.,1.,count):
                point=start*(1.-t)+end*t
                result=nav.K2_ProjectPointToNavigation(
                    Point=dict(zip(('X','Y','Z'),map(float,point))),
                    QueryExtent={'X':2.,'Y':2.,'Z':80.},as_dict=True)
                if not isinstance(result,dict) or not result.get('ReturnValue',result.get('return_value',False)):
                    return dict(passed=False,error='Material-contact stance route leaves NavMesh',point_cm=point.tolist(),raw_result=result)
                projected=result.get('ProjectedLocation',result.get('projected_location'))
                fields={str(k).lower():v for k,v in projected.items()} if isinstance(projected,dict) else {}
                coordinates=[fields.get(k) for k in ('x','y')]
                if any(not isinstance(v,(int,float)) for v in coordinates):
                    return dict(passed=False,error='Invalid projected FVector schema',raw_result=result)
                delta=np.linalg.norm(np.asarray(coordinates)-point[:2])
                if delta>2.:return dict(passed=False,error='Material-contact route requires an unplanned NavMesh snap',point_cm=point.tolist(),raw_result=result)
                checked+=1;maximum=max(maximum,float(delta))
        return dict(passed=True,samples=checked,maximum_planar_projection_cm=maximum,
                    source='UE NavigationSystemV1 20cm samples; original route unchanged')

    @staticmethod
    def get_hoi_nav_lower_body_locomotion_calibration(actor: Any) -> dict[str, float]:
        """Read the same stride calibration used by UE locomotion."""
        return {
            "reference_speed_cm_s": float(
                actor.GetLowerBodyLocomotionReferenceSpeedCmS()
            ),
            "forward_yaw_degrees": float(
                actor.GetLowerBodyLocomotionForwardYawDegrees()
            ),
            "target_forward_yaw_degrees": float(
                actor.GetTargetLowerBodyLocomotionForwardYawDegrees()
            ),
            "target_reference_speed_cm_s": float(actor.GetTargetLowerBodyLocomotionReferenceSpeedCmS()),
            "target_min_play_rate": float(actor.GetTargetLowerBodyLocomotionMinPlayRate()),
            "target_max_play_rate": float(actor.GetTargetLowerBodyLocomotionMaxPlayRate()),
            "min_play_rate": float(actor.GetLowerBodyLocomotionMinPlayRate()),
            "max_play_rate": float(actor.GetLowerBodyLocomotionMaxPlayRate()),
        }

    @staticmethod
    def get_hoi_nav_target_locomotion_reference_speed(actor: Any) -> float:
        """Target-rig stride calibration for opt-in directional interaction gait."""
        return float(actor.GetTargetLowerBodyLocomotionReferenceSpeedCmS())

    @staticmethod
    def set_hoi_nav_replay_task_offset(actor: Any, offset_cm) -> None:
        """Move the task prop independently while replay IK keeps hands attached."""
        value = tuple(float(component) for component in offset_cm)
        if len(value) != 3:
            raise ValueError("task object offset must contain XYZ")
        if not actor.SetTaskObjectOffset(Offset={
            "X": value[0], "Y": value[1], "Z": value[2],
        }):
            raise RuntimeError(actor.GetReplayStatus())

    def set_hoi_nav_replay_root_offset(
        self, actor: Any, embodiment: str, offset_cm,
    ) -> None:
        """Place the replay mesh relative to the navigation actor."""
        value = tuple(float(component) for component in offset_cm)
        if len(value) != 3:
            raise ValueError("replay mesh root offset must contain XYZ")
        role, _ = self._paired_replay_slot(actor, embodiment)
        if not actor.SetReplayMeshRootOffset(
            Embodiment=role,
            Offset={"X": value[0], "Y": value[1], "Z": value[2]},
        ):
            raise RuntimeError(actor.GetReplayStatus())

    def reset_hoi_nav_replay_foot_lock_state(self, actor: Any) -> None:
        """Reset contact continuity after a non-adjacent source-pose blend."""
        mechanical = getattr(self, "_paired_grounding", {}).get(id(actor))
        if mechanical is not None:
            mechanical.reset()
        actor.ResetReplayFootLockState()

    @staticmethod
    def set_hoi_nav_replay_frame(
        actor: Any,
        frame: float,
        *,
        location_cm: tuple[float, float, float],
        yaw_degrees: float,
        route_location_cm: tuple[float, float, float] | None = None,
    ) -> dict:
        # Foot locking is solved in world space. Place the replay actor first so
        # the evaluated ankle anchors belong to this frame's route transform.
        actor.K2_SetActorLocationAndRotation(
            NewLocation={
                "X": float(location_cm[0]),
                "Y": float(location_cm[1]),
                "Z": float(location_cm[2]),
            },
            NewRotation={"Roll": 0.0, "Pitch": 0.0, "Yaw": float(yaw_degrees)},
            bSweep=False,
            bTeleport=True,
        )
        if not actor.SetReplaySample(Frame=float(frame)):
            raise RuntimeError(actor.GetReplayStatus())
        value = actor.GetReplayStatus()
        return value if isinstance(value, dict) else json.loads(value)

    def set_hoi_nav_replay_blend(
        self, actor: Any,
        frame_a: float,
        frame_b: float,
        blend_alpha: float,
        *,
        location_cm: tuple[float, float, float],
        yaw_degrees: float,
        route_location_cm: tuple[float, float, float] | None = None,
        lower_body_locomotion_time_seconds: float = 0.0,
        lower_body_locomotion_blend_alpha: float = 0.0,
        embodiment: str | None = None,
        delta_seconds: float = 1.0 / 30.0,
        foot_grounding_enabled: bool = True,
        level_grounded_box: bool = False,
        ground_support=None,
    ) -> dict:
        """Evaluate a true two-pose replay blend and place it on the route."""
        track, legacy_track = self._paired_replay_slot(actor, embodiment)
        mechanical = getattr(self, "_paired_grounding", {}).get(id(actor))
        articulated = id(actor) in getattr(self, "_paired_articulated_grounding", ())
        if not legacy_track and foot_grounding_enabled and mechanical is None and not articulated:
            raise NotImplementedError("This paired track needs a compatible grounding adapter")
        # Apply route placement before pose evaluation. G1ReplayActor's support
        # anchors are world-space constraints and must see the final actor pose.
        actor.K2_SetActorLocationAndRotation(
            NewLocation={
                "X": float(location_cm[0]),
                "Y": float(location_cm[1]),
                "Z": float(location_cm[2]),
            },
            NewRotation={"Roll": 0.0, "Pitch": 0.0, "Yaw": float(yaw_degrees)},
            bSweep=False,
            bTeleport=True,
        )
        if not actor.SetLowerBodyLocomotion(
            TimeSeconds=float(lower_body_locomotion_time_seconds),
            BlendAlpha=float(lower_body_locomotion_blend_alpha),
        ):
            raise RuntimeError(actor.GetReplayStatus())
        if not actor.SetReplayBlend(
            FrameA=float(frame_a), FrameB=float(frame_b),
            BlendAlpha=float(blend_alpha),
        ):
            raise RuntimeError(actor.GetReplayStatus())
        value = actor.GetReplayStatus()
        state = value if isinstance(value, dict) else json.loads(value)
        finish_hands = (getattr(actor, "FinishGroundedHandFrame", None)
                        if state.get("ground_palm_contact_mode") == "task_surface_patch_v2" else None)

        def displayed_status():
            return (finish_hands(DeltaSeconds=float(delta_seconds)) if finish_hands is not None
                    else actor.GetReplayStatus())

        # SetReplayBlend can already have moved the body away from the prop.
        # Use the measured pose at entry for route alignment only. The hand
        # and support solves below still use the displayed pose.
        uncorrected_source_pelvis = state.get("source_navigation_pre_clearance_pelvis", state.get("source_pelvis"))
        uncorrected_target_pelvis = state.get("target_navigation_pre_clearance_pelvis", state.get("target_pelvis"))
        uncorrected_ankles = None
        if foot_grounding_enabled:
            pose_track = ground_support.pose_prefix if ground_support is not None and ground_support.carry_transport else track
            ankles = [state.get(f"{pose_track}_{side}_ankle") for side in ("left", "right")]
            if all(ankle is not None for ankle in ankles):
                uncorrected_ankles = [ankle[:3] for ankle in ankles]
        carry_swing_target = None
        carry_swing_redirected = None
        landing_adjustment = None
        if foot_grounding_enabled:
            if mechanical is not None:
                if ground_support is None:
                    grounding = mechanical.apply(actor, delta_seconds)
                else:
                    from math import radians
                    grounding = mechanical.apply(actor, delta_seconds, heading=radians(yaw_degrees))
            elif ground_support is not None:
                handoff, offset = ground_support.update(state, delta_seconds, route_location_cm)
                landing_adjustment = handoff.landing_adjustment
                parameters = dict(
                    DeltaSeconds=float(delta_seconds), SupportFoot=handoff.foot,
                    SwingClearanceCm=handoff.swing_clearance_cm,
                    bSettleSwing=handoff.prepare_landing,
                )
                if offset is not None:
                    carry_swing_target = handoff.swing_center_cm
                    swing = ground_support.support.carry_swing
                    carry_swing_redirected = None if swing is None else swing.redirected
                    grounding = actor.UpdateReplayTransportStep(**parameters,
                        bArticulated=articulated,
                        bPreserveAuthoredSwing=handoff.landing_offset_cm is not None,
                        PelvisBiasCm={"X": handoff.pelvis_bias_cm[0], "Y": handoff.pelvis_bias_cm[1], "Z": 0.},
                        SwingOffsetCm={"X": float(offset[0]), "Y": float(offset[1]), "Z": 0.})
                elif articulated and track != "source":
                    grounding = actor.UpdateReplayArticulatedGrounding(
                        Track=track, DeltaSeconds=float(delta_seconds), SupportFoot=handoff.foot)
                else:
                    grounding = actor.UpdateReplayTransportGrounding(**parameters)
            elif articulated:
                grounding = actor.UpdateReplayArticulatedGrounding(
                    Track=track, DeltaSeconds=float(delta_seconds), SupportFoot=-1)
            elif track == "source":
                grounding = actor.UpdateReplayFootGrounding(
                    bApplyCorrection=True, DeltaSeconds=float(delta_seconds),
                )
            else:
                grounding = actor.UpdateReplayRobotFootGroundingFromMotion(
                    bApplyCorrection=True, DeltaSeconds=float(delta_seconds),
                )
            state["foot_grounding"] = (
                grounding if isinstance(grounding, dict) else json.loads(grounding)
            )
            if landing_adjustment is not None:
                state["foot_grounding"]["landing_reach"] = landing_adjustment
            if carry_swing_target is not None:
                state["foot_grounding"]["carry_swing_target_cm"] = carry_swing_target
                state["foot_grounding"]["carry_swing_redirected"] = carry_swing_redirected
            # Read sockets after the correction layer changed the final pose.
            value = actor.GetReplayStatus() if level_grounded_box else displayed_status()
            corrected = value if isinstance(value, dict) else json.loads(value)
            corrected["foot_grounding"] = state["foot_grounding"]
            corrected["uncorrected_source_pelvis"] = uncorrected_source_pelvis
            # Robot foot grounding changes the final G1 pose and then reapplies
            # the task hand IK. Use those post-grounding contact residuals as
            # the authoritative errors; the earlier replay status describes the
            # pre-grounding pose and can otherwise report a false hand miss.
            if track == "target":
                for side in ("left", "right"):
                    post_key = f"post_grounding_{side}_hand_contact_error_cm"
                    if post_key in state["foot_grounding"]:
                        corrected[f"target_{side}_hand_contact_error_cm"] = float(
                            state["foot_grounding"][post_key]
                        )
            state = corrected
        if level_grounded_box:
            if not actor.LevelGroundedTaskBox(Embodiment=track):
                raise RuntimeError(actor.GetReplayStatus())
            status = displayed_status()
            state.update(status if isinstance(status, dict) else json.loads(status))
        elif not foot_grounding_enabled and finish_hands is not None:
            status = displayed_status()
            state.update(status if isinstance(status, dict) else json.loads(status))
        state['uncorrected_source_pelvis']=uncorrected_source_pelvis
        state['uncorrected_target_pelvis']=uncorrected_target_pelvis
        if uncorrected_ankles is not None:
            state["uncorrected_carry_ankles_cm"] = uncorrected_ankles
        runtime=getattr(self,'_native_object_relative',{}).get(id(actor))
        if runtime is not None:
            state = runtime.apply(state, float(frame_a), float(frame_b), float(blend_alpha))
        return state

    @staticmethod
    def set_hoi_nav_continuous_foot_recovery(actor: Any, enabled: bool) -> None:
        actor.SetReplayContinuousFootRecoveryEnabled(bEnabled=bool(enabled))

    def destroy_hoi_nav_replay(self, actor: Any) -> None:
        getattr(self, "_paired_articulated_grounding", set()).discard(id(actor))
        getattr(self,'_native_object_relative',{}).pop(id(actor),None)
        getattr(self, "_paired_replay_slots", {}).pop(id(actor), None)
        getattr(self, "_paired_grounding", {}).pop(id(actor), None)
        self.game.unreal_service.destroy_actor(actor=actor)

    def attach_hoi_nav_replay_sensor(
        self, actor: Any, sensor: Any, *, embodiment: str, view: str, pose: Any,
    ) -> None:
        sensor_actor = self.get_sensor_actor(sensor)
        attached = actor.AttachReplaySensor(
            InSensorActor=sensor_actor,
            Embodiment=str(embodiment), View=str(view),
            OffsetLocation=pose.location, OffsetRotation=pose.rotation,
        )
        if not attached:
            raise RuntimeError(actor.GetReplayStatus())
