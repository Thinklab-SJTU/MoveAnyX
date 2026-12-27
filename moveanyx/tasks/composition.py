"""Compile sequential children against live state at each task boundary."""
from dataclasses import asdict
from .._cleanup import cleanup_all
from .model import TaskError


class DeferredSequenceDriver:
    def __init__(self, scheduler, nodes, claims):
        self.scheduler, self.nodes, self.claims = scheduler, tuple(nodes), claims
        self.plans, self.drivers = [], []
        self._closed_children = set()
        self.active = None
        self.completed = 0
        self.metrics = {'completed_children':0,'children':[]}
        self.provenance = dict(executor='sequence',children=[],
                               child_preparation='at_execution_boundary')

    @property
    def phase(self):
        if self.active is not None:
            return f'{self.active}:{getattr(self.drivers[self.active],"phase","running")}'
        return 'complete' if self.completed==len(self.nodes) else f'between_children:{self.completed}'

    def _snapshot(self):
        self.metrics.update(completed_children=self.completed,
            children=[dict(driver.metrics) for driver in self.drivers])

    def _begin(self):
        index=self.completed
        try:plan=self.scheduler.prepare(self.nodes[index])
        except TaskError as error:
            self.provenance['failed_child']=index
            self.provenance['child_preparation_error']=asdict(error.result)
            raise
        if not plan.claims.issubset(self.claims):
            self.scheduler.discard(plan)
            raise RuntimeError('A sequence child acquired undeclared entity control')
        self.scheduler.take_child_plan(plan)
        self.plans.append(plan);self.drivers.append(plan._driver)
        self.provenance['children'].append(dict(task_id=plan._token,**plan.provenance))
        self.active=index
        return self._consume(plan._driver.start())

    def _consume(self, verdict):
        self._snapshot()
        if not verdict:return None
        if verdict[0]!='succeeded':return verdict  # still active: cancel on failure
        self._close_child(self.active)
        self.completed+=1
        self.active=None
        self._snapshot()
        if self.completed==len(self.nodes):return ('succeeded','','')

    def start(self):
        if not self.nodes:return ('succeeded','','')
        return self._begin()

    def before_step(self):
        while self.active is None:
            outcome=self._begin()
            if outcome:return outcome
        outcome=self.drivers[self.active].before_step()
        return self._consume(outcome) if outcome else None

    def after_step(self):
        return self._consume(self.drivers[self.active].after_step())

    def cancel(self):
        if self.active is not None:self.drivers[self.active].cancel()

    def _close_child(self, index):
        if index not in self._closed_children:
            self._closed_children.add(index)
            self.drivers[index].close()

    def close(self):
        cleanup_all(*(lambda index=index: self._close_child(index)
                      for index in reversed(range(len(self.drivers)))))
