"""Execution policy is chosen independently of motion reference/search."""
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class HoiNavExecutionProfile:
    walking_speed_cm_s: float | None = None
    foot_grounding_enabled: bool | None = None
    foot_lock_enabled: bool | None = None
    lower_body_locomotion_animation_asset: str | None = None
    lower_body_locomotion_target_animation_asset: str | None = None
    task_hand_pose_policy: str | None = None

    def prepare(self, world, task, *, actor, target, resource, selection, adaptation=None):
        from .hoi_profiles import HoiNavReference, HoiNavCollection
        if not isinstance(resource,(HoiNavReference,HoiNavCollection)):
            raise TypeError('HoiNav profile requires a registered HOI reference or collection')
        overrides={k:v for k,v in asdict(self).items() if v is not None}
        request=replace(resource.request,**overrides)
        if isinstance(resource,HoiNavCollection) and resource.resolved is not None:
            for key in ('walking_speed_cm_s','task_hand_pose_policy'):
                value=getattr(self,key)
                if value is not None and value!=getattr(resource.request,key):
                    raise ValueError(f'Resolve the search collection with {key} before launching the backend')
            resolved=replace(resource.resolved,playback=replace(resource.resolved.playback,**overrides))
            resource=replace(resource,request=request,resolved=resolved)
        else:resource=replace(resource,request=request)
        driver=resource.prepare(world,task,actor=actor,target=target,
                                selection=selection,adaptation=adaptation)
        driver.provenance['execution_profile']=asdict(self)
        return driver
