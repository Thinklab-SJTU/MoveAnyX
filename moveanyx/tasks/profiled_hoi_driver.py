"""Execute the shared HoiNav plan on a configured mechanical embodiment."""

import json
from dataclasses import replace

import numpy as np

from .hoi_driver import HoiNavDriver
from ..execution.hoi_nav import HoiNavExecution
from moveanyx.hoi.profiled import ProfiledHoiPose


def profiled_contact_state(state):
    """Keep native solver conditioning out of the profiled grip schedule."""
    for latch in state.get("task_object_latches") or ():
        nominal = latch.get("nominal_grip_alpha")
        if latch.get("role") != "source_object" or nominal is None:
            continue
        source = dict(state)
        for side in ("left", "right"):
            key = f"source_{side}_hand_contact_alpha"
            source[key] = min(float(state.get(key, 0.0)), float(nominal))
        return source
    return state


class ProfiledHoiDriver(HoiNavDriver):
    def __init__(self, world, task, actor, target, request, *, provenance, profile, adaptation):
        self.world, self.task = world,task
        self.actor,self.target,self.request = actor,target,request
        self.profile = profile
        self.metrics = {}
        self.provenance = dict(provenance,executor="hoi_nav_profiled",
                               embodiment=actor.embodiment,includes_approach=False)
        self.phase = "prepared"
        self.binding = None
        self.started = False
        self._errors = np.zeros(4)
        self._error_frames = np.full(4, -1)
        self._readback = np.zeros(2)
        self._seen = np.zeros(4,dtype=bool)
        self.execution = HoiNavExecution(world, request, on_spawn=self._bind,
            raise_on_verification_failure=False,source_geometry_only=True)
        try:
            prepared = self.execution.prepare()
            with (prepared.replay/"g1_replay.json").open(encoding="utf-8") as stream:
                manifest = json.load(stream)
            make_pose = profile.pose_factory or ProfiledHoiPose
            self.motion = make_pose(profile, request.action, manifest,
                prepared.plan,contact=adaptation=="contact",grounding=request.foot_grounding_enabled,
                locking=request.foot_lock_enabled,ground_height_cm=request.ground_height_cm,
                object_route=request.route_anchor=="object")
            self.provenance.update(replay=str(prepared.replay),
                                   planned_frames=len(prepared.plan.source_frames))
        except BaseException:
            self.execution.close()
            raise

    def _bind(self, runtime, plan, request):
        binding = self.world.backend.make_profiled_hoi_binding(
            self.world,self.actor,self.target,runtime,plan,request,self.motion)
        binding.set_manifest(self.execution.preparation.replay)
        self.binding = self.world.representations.bind(self.actor,self.target,binding)

    def before_step(self):
        frame = self.execution.advance()
        if frame is None:
            raise RuntimeError("HOI execution ended without a final acknowledged frame")
        self.phase = frame.phase
        if isinstance(self.motion, ProfiledHoiPose):
            frame = replace(frame, state=self.motion.planned_object_state(frame.index, frame.state))
        fk, weights, error = self.motion.frame(frame.index,profiled_contact_state(frame.state))
        if frame.index == 0 and getattr(self.motion, 'approach_report', None) is not None:
            self.provenance['approach'] = self.motion.approach_report
        if isinstance(self.motion, ProfiledHoiPose):
            frame = replace(frame, state=self.motion.solved_object_state(frame.state))
        active = weights >= .5
        self._error_frames[active & (error > self._errors)] = frame.index
        self._errors[active] = np.maximum(self._errors[active],error[active])
        self._seen |= active
        self.binding.update(frame,fk)
        self._fk = fk

    def after_step(self):
        frame = self.binding.frame
        if frame.index % 10 == 0 or frame.index == frame.total-1:
            self._readback = np.maximum(self._readback,self.binding.readback(self._fk))
        self.execution.acknowledge_step()
        if not self.execution.done:
            return None
        result = self.execution.result
        readback_cm,object_error_cm = self._readback
        prop = self.binding.pose(self.target)
        final_error_cm = float(np.linalg.norm(np.asarray([prop.x,prop.y,prop.z])-self.request.goal_cm))
        self.metrics = dict(frames=result.frames,reference_report=str(result.report),
            reference_verification_passed=bool(result.verification["passed"]),
            max_ue_bone_error_cm=float(readback_cm),max_ue_object_error_cm=float(object_error_cm),
            final_position_error_cm=final_error_cm,
            max_active_hand_error_cm=float(self._errors[:2].max()*100.) if self._seen[:2].any() else None,
            max_active_hand_error_frame=int(self._error_frames[np.argmax(self._errors[:2])]) if self._seen[:2].any() else None,
            max_planted_foot_error_cm=float(self._errors[2:].max()*100.) if self._seen[2:].any() else None)
        limit_excess = getattr(self.motion, "max_joint_limit_excess_rad", None)
        if limit_excess is not None:
            self.metrics["max_joint_limit_excess_rad"] = limit_excess
            if limit_excess > 1.e-6:
                self.phase = "verification_failed"
                return "failed", "JOINT_LIMIT_MISMATCH", "Pose exceeded configured joint limits"
        step_excess = getattr(self.motion, "max_hinge_step_excess_rad", None)
        if step_excess is not None:
            self.metrics["max_hinge_step_excess_rad"] = step_excess
            self.metrics["min_hinge_flexion_rad"] = self.motion.min_hinge_flexion_rad
            if step_excess > 1.e-6:
                self.phase = "verification_failed"
                return "failed", "JOINT_STEP_MISMATCH", "Elbow or knee flexion exceeded its per-frame bound"
        support = getattr(self.motion, "support_trace", ())
        box_depth=getattr(self.motion,"box_depth_trace_cm",())
        palm_trace = getattr(self.motion, "grounded_palm_trace", ())
        if getattr(self.motion, "grounded_palms", None) is not None:
            self.metrics["ground_palm_contact"] = dict(
                measurement="dominant_link_lod0_palm_samples", trace=palm_trace,
                passed=bool(palm_trace and all(row["passed"] for row in palm_trace)))
        if box_depth:
            self.metrics["held_box_surface"]=dict(measurement="dominant_link_lod0_samples",
                maximum_penetration_cm=max(box_depth),worst_frame=int(np.argmax(box_depth)),
                penetration_cm=box_depth)
            witnesses = getattr(self.motion,"grounded_penetration_trace",())
            if witnesses:
                self.metrics["held_box_surface"]["worst_witness"] = max(witnesses,key=lambda row:row["depth_cm"])
                self.metrics["held_box_surface"]["link_witnesses"] = witnesses
        if support:
            from moveanyx.contact.grounded_transport_support import measure_grounded_transport

            self.metrics["grounded_transport_support"] = dict(measure_grounded_transport(support), trace=support)
        if readback_cm > 1. or object_error_cm > .1 or final_error_cm > .1:
            self.phase = "verification_failed"
            return "failed","TRACK_READBACK_MISMATCH","Humanoid or object readback differs from the planned task"
        if self.motion.contact and (not self._seen[:2].any() or self._errors[:2].max() > .05):
            self.phase = "verification_failed"
            return "failed","HAND_CONTACT_MISMATCH","Active contact could not be established within 5 cm"
        if box_depth and getattr(self.motion,"grounded_palms",None) is not None and max(box_depth) > .1:
            self.phase = "verification_failed"
            return "failed","PROP_PENETRATION","Displayed surface samples exceeded 1 mm penetration"
        if "ground_palm_contact" in self.metrics and not self.metrics["ground_palm_contact"]["passed"]:
            self.phase = "verification_failed"
            return "failed","PALM_PATCH_MISMATCH","The anatomical palm did not cover its contact face"
        if self.motion.locking and self._seen[2:].any() and self._errors[2:].max() > .04:
            self.phase = "verification_failed"
            return "failed","FOOT_SUPPORT_MISMATCH","Foot support could not be established within 4 cm"
        if support and not self.metrics["grounded_transport_support"]["passed"]:
            self.phase = "verification_failed"
            return "failed", "GROUND_SUPPORT_MISMATCH", "Sole clearance, stance drift or foot displacement exceeded its bound"
        self.phase = "complete"
        return "succeeded","",""
