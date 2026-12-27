"""Prepare sources before backend startup; legacy DTOs stay inside this adapter."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..tasks import Interact, Play, Reference, Search, Sequence, Parallel, TaskSpec, Route
from ..tasks.hoi_profiles import HoiNavReference, HoiNavCollection


@dataclass(frozen=True)
class PreparationContext:
    resource_root: Path
    output: Path
    embodiment: str
    humanoid_config: object
    load_action: Callable
    dataset_root: Path | None = None
    retarget_cache: Path | None = None
    index_cache: Path | None = None

    def path(self, relative):
        path = (self.resource_root / relative).resolve()
        if not path.is_relative_to(self.resource_root.resolve()):
            raise ValueError(f'Resource escapes bundle: {relative}')
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    def action(self, sample, cycle):
        cache = None if self.retarget_cache is None else (
            self.retarget_cache / f'{Path(sample).name}_cycle_{cycle}_camera_v2')
        return self.load_action(Path(sample), cycle=cycle, cache_dir=cache)


def nodes(task):
    if isinstance(task, (Sequence, Parallel)):
        for child in task.tasks:
            yield from nodes(child)
    elif isinstance(task, TaskSpec):
        yield task
    else:
        yield TaskSpec(task)


def binding(episode, key, selection_type):
    matches = [node for node in nodes(episode.tasks)
               if isinstance(node.motion, selection_type)
               and (node.motion.key if selection_type is Reference else node.motion.collection) == key]
    if len(matches) != 1:
        raise ValueError(f'Resource {key!r} needs exactly one explicit task binding for offline preparation')
    node = matches[0]
    task = node.task
    if not isinstance(task, Interact):
        raise TypeError(f'{key}: HOI source needs Interact')
    if 'destination' not in task.goal:
        raise ValueError(f'{key}: HOI object-motion goal requires destination')
    unknown = set(task.goal)-{'destination','route'}
    if unknown:raise ValueError(f'Unsupported HOI goal fields: {sorted(unknown)}')
    target = next(entity for entity in episode.entities if entity.name == task.object)
    from ..tasks.runtime import coordinates
    end = tuple(coordinates(task.goal['destination']).values())
    route = task.goal.get('route', ())
    kind = task.kind
    if not isinstance(route, Route):
        raise ValueError('Episode HOI routes require an explicit Route anchor')
    # A resolved search cannot predict objects moved by previous tasks. Reject
    # such graphs instead of compiling against the initial declaration.
    previous = []
    for other in nodes(episode.tasks):
        if other is node:
            break
        previous.append(other.task)
    if any(isinstance(other, Interact) and other.object == task.object for other in previous):
        raise NotImplementedError('Offline episode assets cannot freeze a target changed by an earlier interaction')
    return task, target, tuple(end), route, kind


@dataclass
class PreparedAssets:
    motions: dict
    collections: dict
    evidence: dict

    def install(self, world):
        for key, value in self.motions.items():
            world.resources.motion(key, value)
        for key, value in self.collections.items():
            world.resources.collection(key, value)


def check_size(key, target, size):
    if any(abs(a-b) > .1 for a,b in zip(target.size_cm,size)):
        raise ValueError(f'Resource {key!r} geometry does not match the declared UE XYZ box: '
                         f'{size} vs {target.size_cm} cm')


def prepare_assets(episode, context):
    """The same preparation entry point for native, reference and searched tasks."""
    from moveanyx.hoi.pipeline import HiphiHoiNavRequest
    from moveanyx.hoi.search import SearchedHiphiHoiNavRequest

    motions, collections = {}, {}
    evidence = {'animations': {}, 'references': {}, 'collections': {}}
    available = context.humanoid_config.animation_assets
    for key in episode.assets.animations:
        if key not in available:
            raise KeyError(f'Animation {key!r} unavailable for {context.embodiment}')
        # Native controllers resolve action names against the body's mapping.
        # Keep the alias here; an asset path is not a valid controller key.
        motions[key] = key
        evidence['animations'][key] = str(available[key])
    for key, source in episode.assets.references.items():
        task, target, end, route, kind = binding(episode, key, Reference)
        sample = context.path(source.sample)
        action = context.action(sample, source.cycle)
        provider = HoiNavReference(HiphiHoiNavRequest(
            action=action, embodiment=context.embodiment,
            start_cm=tuple(target.position), goal_cm=end,
            output_dir=context.output / 'solver' / key,
            walking_speed_cm_s=source.speed_cm_s,
            foot_lock_enabled=source.foot_lock,
            humanoid_config=context.humanoid_config, interaction_type=kind))
        check_size(key, target, provider.object_size_cm)
        motions[key] = provider
        evidence['references'][key] = dict(sample=str(sample), cycle=source.cycle,
            replay=str(action.resolve_replay()), object_size_cm=provider.object_size_cm)
    for key, source in episode.assets.collections.items():
        task, target, end, route, kind = binding(episode, key, Search)
        if route.anchor != 'humanoid_ground':
            raise NotImplementedError('Offline collection preparation currently expects a humanoid_ground route')
        root = context.dataset_root or context.path(source.dataset)
        request = SearchedHiphiHoiNavRequest(
            hiphi_root=root, object_mesh=context.path(source.object_mesh),
            object_start_cm=tuple(target.position), object_end_cm=end,
            path_waypoints_cm=route.points, embodiment=context.embodiment,
            output_dir=context.output / 'solver' / key, interaction_type=kind,
            walking_speed_cm_s=source.speed_cm_s, walking_time_seconds=source.walking_seconds,
            max_height_adaptation_cm=source.max_height_error_cm,
            max_object_scale_ratio=source.max_size_ratio,
            max_object_size_difference_cm=source.max_size_difference_cm,
            max_interaction_standoff_cm=source.max_standoff_cm,
            object_category=source.object_category, travel_direction=source.travel_direction,
            require_two_hands=source.require_two_hands, task_hand_pose_policy=source.task_hand_pose_policy,
            foot_lock_enabled=source.foot_lock, humanoid_config=context.humanoid_config,
            extra_hand=source.extra_hand,
            index_cache=context.index_cache or context.output / 'resources' / f'{key}_index.json',
            action_factory=lambda hit: context.action(hit.motion_path, hit.cycle))
        check_size(key, target, request.object_size_cm)
        resolved = HoiNavCollection(request).resolve()
        collections[key] = resolved
        evidence['collections'][key] = resolved.resolved.selection.to_dict()
    return PreparedAssets(motions, collections, evidence)
