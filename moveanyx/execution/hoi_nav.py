"""Incremental execution of the existing contact-preserving HoiNav pipeline.

Preparation and sampling never advance simulation. The owning World supplies
exactly one step for each emitted frame. Closing also unwinds native resources.
"""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HoiNavPreparation:
    plan: Any
    replay: Any
    request: Any


@dataclass(frozen=True)
class HoiNavFrame:
    index: int
    total: int
    source_frame: float
    phase: str
    state: Any


class HoiNavExecution:
    def __init__(self, world, request, *, frame_observer=None, retain_actor=False, on_spawn=None,
                 raise_on_verification_failure=True, source_geometry_only=False):
        from moveanyx.hoi.pipeline import iter_hiphi_hoi_nav
        self._iterator=iter_hiphi_hoi_nav(world,request,frame_observer=frame_observer,
            retain_actor=retain_actor,on_spawn=on_spawn,
            raise_on_verification_failure=raise_on_verification_failure,
            source_geometry_only=source_geometry_only)
        self.preparation=None
        self.frame=None
        self.result=None
        self.done=False
        self._awaiting_step=False

    def prepare(self):
        if self.preparation is None:
            try:
                event=next(self._iterator)
                if not isinstance(event,HoiNavPreparation):raise RuntimeError('Missing HoiNav preparation boundary')
                self.preparation=event
            except BaseException:
                self.close()
                raise
        return self.preparation

    def advance(self):
        if self.done:return None
        if self._awaiting_step:raise RuntimeError('Previous HoiNav frame has not been stepped')
        self.prepare()
        try:event=next(self._iterator)
        except StopIteration as end:
            self.done=True;self.result=end.value
            return None
        except BaseException:
            self.close();raise
        if not isinstance(event,HoiNavFrame):raise RuntimeError('Unexpected HoiNav execution event')
        self.frame=event;self._awaiting_step=True
        return event

    def acknowledge_step(self):
        if not self._awaiting_step:raise RuntimeError('HoiNav has no pending simulation frame')
        self._awaiting_step=False
        if self.frame.index==self.frame.total-1:
            self.advance()
            if not self.done:raise RuntimeError('HoiNav emitted frames beyond its declared plan')

    def close(self):
        self._iterator.close()
        self.done=True


def run_legacy(world,request,*,frame_observer=None,render_step=True):
    execution=HoiNavExecution(world,request,frame_observer=frame_observer)
    try:
        execution.prepare()
        while execution.advance() is not None:
            world.step(**({} if render_step else {'render':False}))
            execution.acknowledge_step()
        return execution.result
    finally:execution.close()
