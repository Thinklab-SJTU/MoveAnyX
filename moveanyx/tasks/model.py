"""Backend-independent task intent, lifecycle and resource selection values."""
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, Mapping
import uuid


@dataclass(frozen=True)
class EntityRef:
    world_id: str
    generation: int
    name: str


@dataclass(frozen=True)
class Reference:
    key: str


@dataclass(frozen=True)
class Search:
    collection: str
    constraints: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Adaptation:
    # Independent of Reference/Search: source fidelity vs task-contact fitting.
    mode: str = 'contact'

    def validate(self):
        if self.mode not in {'authored', 'contact'}:
            raise ValueError('Adaptation must be authored or contact')


@dataclass(frozen=True)
class Playback:
    count: int = 1
    play_rate: float = 1.0
    root_motion: str = 'continue_root'

    def validate(self):
        if self.root_motion not in {'continue_root','force_origin'}:
            raise ValueError('Task playback supports continue_root or force_origin; freeze_root is deprecated')


@dataclass(frozen=True)
class Play:
    actor: Any
    motion: Reference | tuple[Reference, ...]
    playback: Playback = Playback()


@dataclass(frozen=True)
class Navigate:
    actor: Any
    destination: Any
    speed_cm_s: float = 200.0
    acceptance_radius_cm: float = 15.0


@dataclass(frozen=True)
class Route:
    # Full polyline including endpoints; unit cm. Explicitly name its anchor.
    points: tuple
    anchor: str = 'object'


@dataclass(frozen=True)
class ObjectMotionGoal(Mapping):
    """Object-centre destination and an explicitly anchored optional route.

    Shared by carry, push, pull, drag and other object-motion interactions.
    Mapping access preserves existing resource-provider contracts.
    """
    destination: Any
    route: Route | tuple = ()

    def __getitem__(self, key):
        if key not in ('destination', 'route'):raise KeyError(key)
        return getattr(self, key)

    def __iter__(self):return iter(('destination', 'route'))

    def __len__(self):return 2


@dataclass(frozen=True)
class Interact:
    actor: Any
    object: Any
    kind: str
    goal: ObjectMotionGoal | Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Equivalent dictionary and typed declarations have one canonical form.
        if (isinstance(self.goal, Mapping) and not isinstance(self.goal, ObjectMotionGoal)
                and 'destination' in self.goal
                and set(self.goal) <= {'destination', 'route'}):
            object.__setattr__(self, 'goal', ObjectMotionGoal(
                self.goal['destination'], self.goal.get('route', ())))


def Carry(actor, object, placement, route=()) -> Interact:
    """Compatibility constructor; carry has no separate task or dispatch type."""
    return Interact(actor, object, 'carry', ObjectMotionGoal(placement, route))


@dataclass(frozen=True)
class TaskSpec:
    task: Any
    motion: Reference | Search | None = None
    profile: str | None = None
    adaptation: Adaptation | None = None


@dataclass(frozen=True)
class Sequence:
    tasks: tuple


@dataclass(frozen=True)
class Parallel:
    tasks: tuple


class TaskState(str, Enum):
    PREPARING = 'preparing'
    READY = 'ready'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


TERMINAL = frozenset({TaskState.SUCCEEDED, TaskState.FAILED, TaskState.CANCELLED})


@dataclass(frozen=True)
class TaskStatus:
    task_id: str
    state: TaskState
    phase: str = ''
    completed_frames: int = 0
    error_code: str = ''
    error: str = ''


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    state: TaskState
    metrics: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    error_code: str = ''
    error: str = ''
    completed_frames: int = 0
    recordings: tuple = ()

    @property
    def succeeded(self):
        return self.state == TaskState.SUCCEEDED


class TaskError(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f'{result.error_code}: {result.error}')


class TaskPreparationError(TaskError):
    """Preparation failed before submission; carries the same TaskResult schema."""


class InvalidTask(TaskPreparationError, ValueError):pass
class UnsupportedTask(TaskPreparationError, NotImplementedError):pass
class InvalidTaskType(TaskPreparationError, TypeError):pass
class MissingTaskResource(TaskPreparationError, KeyError):pass


@dataclass(frozen=True)
class PreparedTask:
    task: Any
    claims: frozenset
    provenance: Mapping[str, Any]
    _driver: Any = field(repr=False, compare=False)
    _world_id: str = field(repr=False, compare=False, default='')
    _generation: int = field(repr=False, compare=False, default=0)
    _token: str = field(default_factory=lambda:uuid.uuid4().hex,repr=False,compare=False)


class Resources:
    """World-scoped resources and providers, separate from serializable intent."""
    def __init__(self):
        self.motions = {}
        self.collections = {}
        self.profiles = {}

    def motion(self, key, resource):
        if key in self.motions:raise ValueError(f'Duplicate motion resource: {key}')
        self.motions[key] = resource
        return Reference(key)

    def collection(self, key, provider):
        if key in self.collections:raise ValueError(f'Duplicate motion collection: {key}')
        self.collections[key] = provider
        return Search(key)

    def profile(self, key, profile):
        if key in self.profiles:raise ValueError(f'Duplicate execution profile: {key}')
        self.profiles[key] = profile
        return key


def task_to_dict(value):
    """Serialize intent only; providers and native handles are never task data."""
    import math
    if is_dataclass(value):
        return {'type':type(value).__name__, **{f.name:task_to_dict(getattr(value,f.name))
            for f in fields(value) if not f.name.startswith('_')}}
    if isinstance(value,Enum):return value.value
    if isinstance(value,Mapping):return {str(k):task_to_dict(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [task_to_dict(v) for v in value]
    if value is None or isinstance(value,(str,int,bool)):return value
    if isinstance(value,float) and math.isfinite(value):return value
    raise TypeError(f'Task intent contains unsupported data: {type(value).__name__}')
