"""Task driver for a prepared contact-preserving HOI execution.

No simulation clock or capture loop lives here. The contact context is held
by one execution for its entire pickup/travel/place lifetime.
"""
from pathlib import Path

from ..execution.hoi_nav import HoiNavExecution


class HoiNavDriver:
    def __init__(self, world, task, actor, target, request, *, provenance):
        self.world, self.task = world, task
        self.actor, self.target, self.request = actor, target, request
        self.metrics = {}
        self.provenance = dict(provenance, executor='hoi_nav_incremental',
            initial_actor_placement='generated_interaction_stance',includes_approach=False)
        self.phase = 'prepared'
        self.binding = None
        self.started = False
        self.execution = HoiNavExecution(world, request, retain_actor=True,
                                         on_spawn=self._bind)
        try:
            prepared = self.execution.prepare()
            self.provenance.update(replay=str(prepared.replay),
                                   planned_frames=len(prepared.plan.source_frames))
        except BaseException:
            self.execution.close()
            raise

    def _bind(self, runtime, plan, request):
        self.binding = self.world.representations.bind_hoi(
            self.actor, self.target, runtime, plan, request, replay=self.execution.preparation.replay)

    def start(self):
        if self.started:raise RuntimeError('HOI task already started')
        if self.request is not None:
            import math
            pose=self.target.pose
            actual=(pose.x,pose.y,pose.z)
            if math.dist(actual,self.request.start_cm)>.1:
                self.phase='stale_plan'
                self.metrics=dict(expected_object_start_cm=list(self.request.start_cm),
                                  actual_object_start_cm=list(actual))
                return ('failed','STALE_PLAN','Object moved after HOI preparation; prepare again against its current state')
        self.started = True
        # First frame is applied before this World's next capture/step.

    def before_step(self):
        frame = self.execution.advance()
        if frame is None:raise RuntimeError('HOI plan ended without a final acknowledged frame')
        self.phase = frame.phase
        self.binding.update(frame)
        self.metrics = dict(frame=frame.index, frames_total=frame.total,
                            source_frame=frame.source_frame, phase=frame.phase)

    def after_step(self):
        self.execution.acknowledge_step()
        if self.execution.done:
            result = self.execution.result
            report = Path(result.report)
            self.metrics.update(report=str(report), frames=result.frames,
                max_runtime_error_cm=result.max_runtime_error_cm,
                final_position_error_cm=result.final_position_error_cm)
            # Preserve solver verdict and diagnostics, not a second success rule.
            self.metrics['verification'] = dict(result.verification)
            self.phase = 'complete'
            return ('succeeded', '', '')

    def cancel(self):
        self.execution.close()
        self.phase = 'cancelled'
        # Freeze the last applied representation; do not teleport either
        # entity to its pre-task origin. A subsequent controller hands off.

    def close(self):
        self.execution.close()
        if self.binding is not None and self.binding.frame is None:
            self.world.representations.release(self.actor)
        # World owns a bound representation after the task (including errors),
        # so attached sensors and the final pose remain valid until handoff.
