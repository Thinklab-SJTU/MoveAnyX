"""One scheduler for task ownership, lifecycle, composition and cancellation.

Drivers must never advance simulation. The World calls the scheduler outside
backend frame scopes, once before and once after its single simulation step.
"""
from dataclasses import asdict, is_dataclass, replace
from copy import deepcopy
from collections.abc import Mapping
import math
import uuid

from .._cleanup import cleanup_all
from .model import (EntityRef, Interact, ObjectMotionGoal, Navigate, Parallel, Play,
    PreparedTask, Reference, Search, Sequence, TaskError, TaskResult,
    TaskState, TaskStatus, TERMINAL, task_to_dict, TaskPreparationError, TaskSpec,
    InvalidTask, UnsupportedTask, InvalidTaskType, MissingTaskResource)


def coordinates(value):
    from ..entities import EntityPose
    if isinstance(value,EntityPose):
        if any((value.pitch,value.yaw,value.roll)):
            raise NotImplementedError('This position-only controller cannot enforce a goal orientation')
        value=value.location
    result = tuple(float(value[k]) for k in 'XYZ') if isinstance(value, dict) else tuple(map(float, value))
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError('Position must contain three finite coordinates in cm')
    return dict(zip('XYZ', result))


def snapshot(value):
    return asdict(value) if is_dataclass(value) else dict(value)


class NativeDriver:
    def __init__(self, world, entity, task, *, requests=(), interaction=None, target=None):
        self.world, self.entity, self.task = world, entity, task
        self.requests, self.interaction, self.target = requests, interaction, target
        self.started = False
        self.metrics = {}
        self.provenance = {'executor': 'native', 'task_kind': type(task).__name__}

    def start(self):
        if self.started:return None
        def begin():
            actor = self.entity.value
            if isinstance(self.task, Play):return actor.schedule_animations(self.requests)
            if isinstance(self.task, Navigate):return actor.navigate_to(coordinates(self.task.destination),
                speed=self.task.speed_cm_s, acceptance_radius=self.task.acceptance_radius_cm)
            return actor.interact(self.interaction, self.target.as_interaction_target())
        self.world.representations.release(self.entity)
        if self.target is not None:self.world.representations.release(self.target)
        self.started = True
        status = self.world._call(begin)
        return self._verdict(status, initial=True)

    def before_step(self):pass

    def after_step(self):
        def read():
            actor = self.entity.value
            if isinstance(self.task, Play):return actor.animation_status()
            if isinstance(self.task, Navigate):return actor.navigation_status()
            return actor.interaction_status()
        return self._verdict(self.world._call(read))

    def _verdict(self, status, initial=False):
        self.last_status = status
        self.phase = str(getattr(status,'phase','') or status.state).lower()
        self.metrics = snapshot(status)
        state, error = status.state, getattr(status, 'error', '')
        if error or state == 'Failed':return ('failed', 'EXECUTION_FAILED', error or 'Backend reported failure')
        if isinstance(self.task, Play):
            if state == 'Completed':return ('succeeded', '', '')
            if not initial and state in {'Idle', 'Stopped'}:return ('failed', 'INTERRUPTED', 'Animation ended without completion')
        elif isinstance(self.task, Navigate):
            if state in {'Reached', 'Succeeded'}:return ('succeeded', '', '')
            if state in {'Cancelled', 'Idle'} and not initial:return ('failed', 'INTERRUPTED', 'Navigation ended without arrival')
        else:
            # Legacy Stopped is ambiguous. Only documented phase/measurement
            # completion is accepted, never a blanket terminal-state mapping.
            phase = str(getattr(status, 'phase', '')).lower()
            if getattr(status, 'physical_grip_broken', False):
                return ('failed', 'CONTACT_LOST', 'Physical grasp broke during the task')
            finished = bool(getattr(status, 'animation_finished', False) or getattr(status, 'destination_reached', False))
            if state == 'Stopped' and (finished or phase in {'crossed', 'door_closed', 'seated', 'stood_up', 'completed', 'complete'}):
                return ('succeeded', '', '')
            if state == 'Stopped':return ('failed', 'UNVERIFIED_COMPLETION', f'No completion evidence for interaction phase {phase!r}')
        return None

    def cancel(self):
        if not self.started:return
        def stop():
            actor = self.entity.value
            if isinstance(self.task, Play):return actor.stop_animation()
            if isinstance(self.task, Navigate):return actor.cancel_navigation()
            return actor.stop_interaction()
        status=self.world._call(stop)
        if status is not None:
            error=getattr(status,'error','')
            state=getattr(status,'state','')
            if error or state not in {'Stopped','Idle','Cancelled','Reached','Completed','Succeeded'}:
                raise RuntimeError(error or f'Controller did not acknowledge cancellation: {state}')

    def close(self):pass


class ParallelDriver:
    def __init__(self, plans):
        self.plans = plans
        self.drivers = [p._driver for p in plans]
        self.active = set()
        self.completed = set()
        self.metrics = {}
        self.provenance = {'executor': 'parallel',
            'children': [dict(p.provenance) for p in plans]}

    def start(self):
        if not self.drivers:return ('succeeded', '', '')
        for index, driver in enumerate(self.drivers):
            self.active.add(index)
            verdict = driver.start()
            if verdict:
                outcome = self._finish_child(index, verdict)
                if outcome:return outcome

    def _finish_child(self, index, verdict):
        if verdict[0]=='succeeded':self.active.discard(index)
        self.metrics = {'completed_children':len(self.completed),
            'children':[dict(d.metrics) for d in self.drivers]}
        if verdict[0] != 'succeeded':return verdict
        self.completed.add(index)
        self.metrics['completed_children'] = len(self.completed)
        if len(self.completed) == len(self.drivers):return ('succeeded', '', '')

    def before_step(self):
        for index in sorted(self.active):
            verdict=self.drivers[index].before_step()
            if verdict:
                outcome=self._finish_child(index,verdict)
                if outcome:return outcome

    def after_step(self):
        for index in sorted(self.active):
            verdict = self.drivers[index].after_step()
            if verdict:
                outcome = self._finish_child(index, verdict)
                if outcome:return outcome
        self.metrics = {'completed_children': len(self.completed),
            'children': [dict(d.metrics) for d in self.drivers]}

    @property
    def phase(self):
        return '|'.join(f'{index}:{getattr(self.drivers[index],"phase", "running")}'
                        for index in sorted(self.active)) or 'complete'

    def cancel(self):
        cleanup_all(*(self.drivers[index].cancel for index in sorted(self.active)))

    def close(self):
        cleanup_all(*(driver.close for driver in reversed(self.drivers)))


class TaskHandle:
    def __init__(self, scheduler, plan):
        self._scheduler, self.plan = scheduler, plan
        self.id = plan._token
        self._status = TaskStatus(self.id, TaskState.READY)
        self._result = None

    @property
    def status(self):return self._status

    @property
    def done(self):return self.status.state in TERMINAL

    @property
    def metrics(self):return dict(self.plan._driver.metrics)

    @property
    def provenance(self):return dict(self.plan._driver.provenance)

    @property
    def result(self):
        if not self.done:raise RuntimeError('Task has not completed; use World.step or World.run')
        return self._result

    def cancel(self):return self._scheduler.cancel(self)


class TaskScheduler:
    def __init__(self, world):
        self.world = world
        self._handles = {}
        self._claims = {}
        self._submitted_plans = set()
        self._prepared = {}
        self._discarded = set()

    @property
    def has_claims(self):
        return bool(self._claims)

    def entity(self, value):
        if self.world._closed:raise ValueError('Entity belongs to a closed world')
        ref = value if isinstance(value, EntityRef) else getattr(value, 'ref', None)
        if ref is None and isinstance(value, str):ref = self.world.actors[value].ref
        if not isinstance(ref, EntityRef):raise TypeError('Tasks require a world entity or EntityRef')
        generation = getattr(self.world.backend, 'world_generation', 0)
        if ref.world_id != self.world.identity or ref.generation != generation:
            raise ValueError('Entity reference belongs to another or expired world')
        entity = self.world.actors[ref.name]
        if entity._value is None:raise RuntimeError(f'Entity {ref.name!r} is not spawned')
        return entity

    def prepare(self, task, *, motion=None, profile=None, adaptation=None):
        try:
            return self._prepare(task,motion=motion,profile=profile,adaptation=adaptation)
        except TaskError:raise
        except Exception as error:
            cls,code=TaskPreparationError,'PREPARATION_FAILED'
            if isinstance(error,NotImplementedError):cls,code=UnsupportedTask,'UNSUPPORTED_CAPABILITY'
            elif isinstance(error,KeyError):cls,code=MissingTaskResource,'MISSING_RESOURCE'
            elif isinstance(error,TypeError):cls,code=InvalidTaskType,'INVALID_TASK_TYPE'
            elif isinstance(error,ValueError):cls,code=InvalidTask,'INVALID_TASK'
            result=TaskResult(uuid.uuid4().hex,TaskState.FAILED,
                provenance={'failed_stage':'preparation','task_kind':type(task).__name__},
                error_code=code,error=str(error))
            raise cls(result) from error

    def normalize_intent(self, task):
        if isinstance(task,PreparedTask):
            self.prepare(task)  # retain the submitted/expired-plan diagnostics
            raise ValueError('Do not reuse the same prepared child or freeze future state; compose task intents')
        if isinstance(task,TaskSpec):
            inner,claims=self.normalize_intent(task.task)
            value=replace(task,task=inner)
            if value.profile is not None:self.world.resources.profiles[value.profile]
            if isinstance(inner,Interact):
                if isinstance(value.motion,Reference):resource=self.world.resources.motions[value.motion.key]
                elif isinstance(value.motion,Search):resource=self.world.resources.collections[value.motion.collection]
                elif value.profile is not None:resource=self.world.resources.profiles[value.profile]
                else:raise ValueError('Object task requires an explicit motion or execution profile')
                if not callable(getattr(resource,'prepare',None)):
                    raise TypeError('Object task resource has no execution preparation adapter')
            if isinstance(inner,Navigate) and any(v is not None for v in (value.motion,value.profile,value.adaptation)):
                raise ValueError('Navigation uses its body controller, not a motion resource')
            if isinstance(inner,(Sequence,Parallel)) and any(v is not None for v in (value.motion,value.profile,value.adaptation)):
                raise ValueError('Bind execution choices to individual children')
            task_to_dict(value)
            return value,claims
        if isinstance(task,(Sequence,Parallel)):
            nodes=[];claims=set()
            for child in task.tasks:
                if isinstance(child,Interact):
                    raise ValueError('Object tasks in composites require TaskSpec with an explicit execution choice')
                value,child_claims=self.normalize_intent(child)
                if isinstance(task,Parallel) and claims.intersection(child_claims):
                    raise ValueError('Parallel tasks claim the same entity control')
                nodes.append(value);claims.update(child_claims)
            return replace(task,tasks=tuple(nodes)),frozenset(claims)
        value,claims,actor,target=self.normalize_leaf(task)
        if isinstance(value,Navigate):coordinates(value.destination)
        if isinstance(value,Play):value.playback.validate()
        task_to_dict(value)
        return value,frozenset(claims)

    def normalize_leaf(self, task):
        if not isinstance(task,(Play,Navigate,Interact)):
            raise TypeError(f'Unsupported task type: {type(task).__name__}')
        actor=self.entity(task.actor)
        from ..scene import HumanoidInstance,ActorInstance
        if not isinstance(actor,HumanoidInstance):raise TypeError('Task actor must be a humanoid entity')
        value=replace(task,actor=actor.ref)
        claims={('actor',actor.name)}
        target=None
        if isinstance(value,Interact):
            target=self.entity(value.object)
            if not isinstance(target,ActorInstance):raise TypeError('Object target must be an ordinary actor entity')
            value=replace(value,object=target.ref)
            if not isinstance(value.kind,str) or not value.kind.strip():
                raise ValueError('Interaction kind must be a nonempty string')
            if not isinstance(value.goal,Mapping):
                raise TypeError('Interaction goal must be an ObjectMotionGoal or mapping')
            value=replace(value,goal=deepcopy(value.goal))
            if isinstance(value.goal,ObjectMotionGoal):coordinates(value.goal.destination)
            claims.add(('object',target.name))
        elif isinstance(value,Navigate):value=replace(value,destination=deepcopy(value.destination))
        return value,claims,actor,target

    def _prepare(self, task, *, motion=None, profile=None, adaptation=None):
        if isinstance(task, PreparedTask):
            if task._world_id != self.world.identity or task._generation != getattr(self.world.backend, 'world_generation', 0):
                raise ValueError('Prepared task belongs to an expired or foreign world')
            if any(p._token in self._discarded for p in self._plans(task)):
                raise ValueError('Prepared task was discarded')
            if any(p._token in self._submitted_plans for p in self._plans(task)):
                raise ValueError('A prepared task can only be submitted once')
            if motion is not None or profile is not None or adaptation is not None:
                raise ValueError('A prepared task already has frozen execution choices')
            return task
        if isinstance(task,TaskSpec):
            if motion is not None or profile is not None or adaptation is not None:
                raise ValueError('TaskSpec already specifies its execution choices')
            plan=self.prepare(task.task,motion=task.motion,profile=task.profile,adaptation=task.adaptation)
            intent=replace(task,task=plan.task)
            plan._driver.provenance['intent']=task_to_dict(intent)
            plan=replace(plan,task=intent,provenance=dict(plan._driver.provenance))
            self._prepared[plan._token]=plan
            return plan
        claims = set()
        if isinstance(task, (Sequence, Parallel)):
            if motion is not None or profile is not None or adaptation is not None:
                raise ValueError('Bind sequence/parallel choices per child using TaskSpec')
            task,claims=self.normalize_intent(task)
            from .composition import DeferredSequenceDriver
            if isinstance(task,Sequence):
                driver=DeferredSequenceDriver(self,task.tasks,claims)
                driver.provenance['intent']=task_to_dict(task)
                plan=PreparedTask(task,claims,dict(driver.provenance),driver,
                    self.world.identity,getattr(self.world.backend,'world_generation',0))
                self._prepared[plan._token]=plan
                return plan
            claims=set()
            plans = []
            try:
                for child in task.tasks:
                    plan = self.prepare(child)
                    plans.append(plan)
                    if claims.intersection(plan.claims):
                        raise ValueError('Parallel tasks claim the same entity control')
                    claims.update(plan.claims)
                driver = ParallelDriver(plans)
                task = replace(task,tasks=tuple(p.task for p in plans))
            except BaseException as error:
                cleanup_all(*(lambda plan=plan: self.discard(plan) for plan in reversed(plans)),
                            primary=error)
                raise
        else:
            task,claims,actor,target=self.normalize_leaf(task)
            if isinstance(task,(Play,Navigate)) and adaptation is not None:
                raise ValueError('Adaptation policy applies to object interaction tasks')
            if isinstance(task,Navigate) and (motion is not None or profile is not None):
                raise ValueError('Navigation uses its body controller, not a motion resource')
            if isinstance(task, Play):
                if profile is not None:raise ValueError('Animation playback has no interaction profile')
                from ..humanoid import AnimationRequest
                task.playback.validate()
                choice = task.motion if motion is None else motion
                task=replace(task,motion=choice)
                choices = choice if isinstance(choice, tuple) else (choice,)
                requests = []
                for reference in choices:
                    if not isinstance(reference, Reference):raise TypeError('Play requires resolved Reference resources')
                    action = self.world.resources.motions.get(reference.key, reference.key)
                    if not isinstance(action, str):raise TypeError('Play resource is not a named animation')
                    request = AnimationRequest(action, count=task.playback.count,
                        play_rate=task.playback.play_rate, root_motion_mode=task.playback.root_motion)
                    request.validate();requests.append(request)
                if not requests:raise ValueError('Play requires at least one animation')
                driver = NativeDriver(self.world, actor, task, requests=tuple(requests))
                driver.provenance['motions'] = [r.action for r in requests]
            elif isinstance(task, Navigate):
                task=replace(task,destination=deepcopy(task.destination))
                coordinates(task.destination)
                if not math.isfinite(task.speed_cm_s) or task.speed_cm_s <= 0:raise ValueError('Navigation speed must be positive')
                if not math.isfinite(task.acceptance_radius_cm) or task.acceptance_radius_cm < 0:raise ValueError('Navigation acceptance radius must be nonnegative')
                driver = NativeDriver(self.world, actor, task)
            elif isinstance(task, Interact):
                if isinstance(motion, Search):
                    provider = self.world.resources.collections[motion.collection]
                elif isinstance(motion, Reference):
                    provider = self.world.resources.motions[motion.key]
                elif profile is not None:
                    provider = self.world.resources.profiles[profile]
                else:raise ValueError('Object tasks require an explicit motion provider or execution profile')
                task_to_dict(task)  # Reject callbacks/native objects before resource preparation.
                if motion is not None and profile is not None:
                    executor=self.world.resources.profiles[profile]
                    driver=executor.prepare(self.world,task,actor=actor,target=target,
                        selection=motion,resource=provider,adaptation=adaptation)
                elif adaptation is None:
                    driver = provider.prepare(self.world, task, actor=actor, target=target, selection=motion)
                else:
                    driver = provider.prepare(self.world, task, actor=actor, target=target,
                                              selection=motion, adaptation=adaptation)
            else:raise TypeError(f'Unsupported task type: {type(task).__name__}')
        driver.provenance['intent'] = task_to_dict(task)
        if motion is not None:driver.provenance['motion_selection']=task_to_dict(motion)
        if profile is not None:driver.provenance['profile']=profile
        plan=PreparedTask(task, frozenset(claims), dict(driver.provenance), driver,
            self.world.identity, getattr(self.world.backend, 'world_generation', 0))
        self._prepared[plan._token]=plan
        return plan

    def _plans(self, plan):
        yield plan
        for child in getattr(plan._driver,'plans',()):yield from self._plans(child)

    def take_child_plan(self, plan):
        children=tuple(self._plans(plan))
        if any(p._token in self._submitted_plans for p in children):
            raise ValueError('A child plan can only be executed once')
        for child in children:
            self._submitted_plans.add(child._token)
            self._prepared.pop(child._token,None)

    def discard(self, plan):
        plan=self.prepare(plan)
        children=tuple(self._plans(plan))
        if any(p._token in self._submitted_plans for p in children):
            raise ValueError('Cancel a submitted task through its handle')
        for child in children:
            self._discarded.add(child._token)
            self._prepared.pop(child._token,None)
        plan._driver.close()

    def submit(self, task, **options):
        plan = self.prepare(task, **options)
        children=tuple(self._plans(plan))
        if any(p._token in self._submitted_plans for p in children):
            raise ValueError('A prepared task can only be submitted once')
        conflicts = plan.claims.intersection(self._claims)
        if conflicts:
            code = 'CONTROL_CONFLICT'
            message = f'Entity control already owned by an active task: {sorted(conflicts)}'
            try:
                self.discard(plan)
            except Exception as error:
                code, message = 'CLEANUP_FAILED', str(error)
            raise TaskPreparationError(TaskResult(plan._token, TaskState.FAILED,
                provenance={**plan.provenance, 'failed_stage': 'submission'},
                error_code=code, error=message))
        handle = TaskHandle(self, plan)
        for child in children:
            self._submitted_plans.add(child._token)
            self._prepared.pop(child._token,None)
        self._handles[handle.id] = handle
        for claim in plan.claims:self._claims[claim] = handle.id
        return handle

    def _finish(self, handle, state, code='', error='', *, unsafe=False, cancel_active=True):
        driver = handle.plan._driver
        cleanup_failed = unsafe
        try:
            if state == TaskState.FAILED and cancel_active:
                cleanup_all(driver.cancel, driver.close)
            else:
                driver.close()
        except Exception as cleanup_error:
            cleanup_failed = True
            details = '; '.join((str(cleanup_error), *getattr(cleanup_error, '__notes__', ())))
            error = f'{code}: {error}; cleanup: {details}' if error else details
            state, code = TaskState.FAILED, 'CLEANUP_FAILED'
        reasons = self.world.representations.failure_reasons(name for _, name in handle.plan.claims)
        if reasons:
            cleanup_failed=True
            error = '; '.join(filter(None, (error, *reasons)))
            state, code = TaskState.FAILED, 'CLEANUP_FAILED'
        handle._status = TaskStatus(handle.id, state, str(getattr(driver,'phase',handle.status.phase)),
            handle.status.completed_frames, code, error)
        handle._result = TaskResult(handle.id, state, dict(driver.metrics),
            dict(driver.provenance), code, error, handle.status.completed_frames)
        for claim in handle.plan.claims:
            if not cleanup_failed and self._claims.get(claim) == handle.id:del self._claims[claim]
        if not cleanup_failed:self._handles.pop(handle.id,None)

    def cancel(self, handle, *, code='CANCELLED', reason='Cancelled by caller'):
        if handle._scheduler is not self:raise ValueError('Foreign task handle')
        if handle.done:return handle.result
        try:handle.plan._driver.cancel()
        except Exception as error:
            self._finish(handle, TaskState.FAILED, 'CANCEL_FAILED', str(error), unsafe=True, cancel_active=False)
        else:self._finish(handle, TaskState.CANCELLED, code, reason)
        return handle.result

    def _apply_verdict(self, handle, verdict):
        if verdict:self._finish(handle, TaskState(verdict[0]), verdict[1], verdict[2])

    def before_step(self):
        for handle in tuple(self._handles.values()):
            if handle.done:continue
            try:
                if handle.status.state == TaskState.READY:
                    handle._status = TaskStatus(handle.id, TaskState.RUNNING)
                    self._apply_verdict(handle, handle.plan._driver.start())
                if not handle.done:self._apply_verdict(handle,handle.plan._driver.before_step())
            except TaskError as error:
                self._finish(handle,TaskState.FAILED,error.result.error_code,error.result.error)
            except Exception as error:
                self._finish(handle, TaskState.FAILED, 'EXECUTION_FAILED', str(error))

    def fail_uncommitted_step(self, error):
        """Terminate running drivers that emitted a pose but did not advance."""
        for handle in tuple(self._handles.values()):
            if handle.status.state == TaskState.RUNNING:
                self._finish(handle, TaskState.FAILED, 'WORLD_STEP_FAILED', str(error))

    def after_step(self):
        for handle in tuple(self._handles.values()):
            if handle.status.state != TaskState.RUNNING:continue
            handle._status = TaskStatus(handle.id, TaskState.RUNNING,
                str(getattr(handle.plan._driver, 'phase', '')), handle.status.completed_frames + 1)
            try:
                verdict=handle.plan._driver.after_step()
                handle._status=replace(handle.status,phase=str(getattr(handle.plan._driver,'phase','')))
                self._apply_verdict(handle,verdict)
            except TaskError as error:
                self._finish(handle,TaskState.FAILED,error.result.error_code,error.result.error)
            except Exception as error:
                self._finish(handle, TaskState.FAILED, 'EXECUTION_FAILED', str(error))

    def run(self, task, *, max_frames=10000, render=True, raise_on_failure=True,
            on_step=None, capture=None, **options):
        if max_frames < 1:raise ValueError('max_frames must be positive')
        self.world.validate_step_options(render=render)
        try:handle = task if isinstance(task, TaskHandle) else self.submit(task, **options)
        except TaskPreparationError as error:
            if raise_on_failure:raise
            return error.result
        if handle._scheduler is not self:raise ValueError('Foreign task handle')
        from contextlib import nullcontext
        try:
            recording = self.world.capture(capture) if capture is not None else nullcontext()
            if not self.world.running:self.world.start()
            with recording:
                for _ in range(max_frames):
                    if handle.done:break
                    self.world.step(render=render)
                    if on_step is not None:on_step(handle)
                if not handle.done:
                    self.cancel(handle, code='TIMEOUT', reason=f'Task exceeded {max_frames} simulation frames')
        except BaseException:
            if not handle.done:self.cancel(handle, reason='Run observer, capture or world step failed')
            raise
        if capture is not None:
            handle._result=replace(handle.result,recordings=tuple(dict(r) for r in recording.receipts))
        result = handle.result
        if raise_on_failure and not result.succeeded:raise TaskError(result)
        return result

    def close(self):
        def cancel_handle(handle):
            result = self.cancel(handle, reason='World closed')
            if result.state == TaskState.FAILED:
                raise TaskError(result)

        def discard_prepared(plan):
            if plan._token in self._prepared:
                self.discard(plan)

        cleanup_all(
            *(lambda handle=handle: cancel_handle(handle)
              for handle in tuple(self._handles.values()) if not handle.done),
            *(lambda plan=plan: discard_prepared(plan)
              for plan in reversed(tuple(self._prepared.values()))),
        )

    def wait_existing(self, entity, kind, *, max_frames=10000):
        """Legacy wait helpers share the scheduler but retain native result types."""
        actor = self.entity(entity)
        if kind == 'animation':task = Play(actor, Reference('__existing__'))
        elif kind == 'navigation':task = Navigate(actor, (0,0,0))
        elif kind == 'interaction':task = Interact(actor, None, '__existing__')
        else:raise ValueError('Unknown existing operation')
        driver = NativeDriver(self.world, actor, task)
        driver.started = True
        driver.provenance['adopted_legacy_operation'] = True
        plan = PreparedTask(task, frozenset({('actor',actor.name)}), driver.provenance,
            driver, self.world.identity, getattr(self.world.backend,'world_generation',0))
        result = self.run(plan, max_frames=max_frames, raise_on_failure=False)
        if result.error_code == 'TIMEOUT':raise TimeoutError(result.error)
        return driver.last_status
