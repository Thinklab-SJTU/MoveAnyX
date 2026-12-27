"""World-owned representation changes; logical entities/sensors remain stable."""
from ._cleanup import cleanup_all
from .entities import EntityState


class Representations:
    def __init__(self, world):
        self.world = world
        self._bindings = {}
        self._broken = {}

    def get(self, entity):return self._bindings.get(entity.name)

    def failure_reasons(self, names):
        return sorted({self._broken[name] for name in names if name in self._broken})

    def check_hoi(self, actor, target, embodiment):
        method=getattr(self.world.backend,'check_hoi_entity_binding',None)
        if method is None:raise NotImplementedError('Backend has no stable HOI entity binding')
        configured=getattr(actor,'embodiment',None)
        if configured is None:raise ValueError('Declare the humanoid embodiment before using HOI resources')
        if configured!=embodiment:raise ValueError('HOI resource and humanoid embodiment differ')
        self.world._call(lambda: method(actor.value,target.value,embodiment))
        for entity, object_target in ((actor, False), (target, True)):
            for _, mount in self.world.actors.mounted_sensors(entity):
                self.world.backend.validate_hoi_sensor_mount(mount, object_target=object_target)

    def bind_hoi(self, actor, target, runtime, plan, request, *, replay):
        binding=self.world.backend.make_hoi_entity_binding(self.world,actor,target,runtime,plan,request)
        binding.set_manifest(replay)
        return self.bind(actor,target,binding)

    def bind(self,actor,target,binding):
        self.release(actor);self.release(target)
        try:binding.install()
        except BaseException as original:
            try:binding.rollback()
            except Exception as rollback:
                reason=f'HOI binding failed: {original}; rollback failed: {rollback}'
                self._broken[actor.name]=self._broken[target.name]=reason
                raise RuntimeError(reason) from rollback
            raise
        self._bindings[actor.name]=self._bindings[target.name]=binding
        return binding

    def release(self, entity):
        binding=self.get(entity)
        if binding is None:return
        try:
            binding.handoff()
        except Exception as error:
            reason = f'HOI handoff failed: {error}'
            for name, value in self._bindings.items():
                if value is binding:
                    self._broken[name] = reason
            raise
        self._forget(binding)

    def _forget(self, binding):
        for name,value in tuple(self._bindings.items()):
            if value is binding:
                del self._bindings[name]
                self._broken.pop(name, None)

    def pose(self, entity):
        binding=self.get(entity)
        if binding is None:return self.world._call(lambda:self.world.backend.get_entity_pose(entity.value))
        return binding.pose(entity)

    def state(self, entity):
        binding=self.get(entity)
        if binding is None:return self.world._call(lambda:self.world.backend.get_entity_state(entity.value))
        return EntityState(binding.pose(entity),True,None)

    def handback_external(self):
        cleanup_all(*(lambda binding=binding: self.release(binding.actor)
                      for binding in dict.fromkeys(self._bindings.values())
                      if not binding.actor.owned or not binding.target.owned))

    def close(self):
        # Sensors are stopped/destroyed by World before their parent replays.
        def destroy(binding):
            binding.destroy()
            self._forget(binding)

        cleanup_all(*(lambda binding=binding: destroy(binding)
                      for binding in dict.fromkeys(self._bindings.values())))
        self._broken.clear()
