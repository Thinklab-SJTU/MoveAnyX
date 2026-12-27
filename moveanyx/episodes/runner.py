"""One resource, capture, composition and result pipeline for episode scripts."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import uuid

from .. import ActorResource, CaptureConfig, Recording, SensorConfig, SensorMount, Simulator
from ..tasks import TaskResult, TaskState, TaskError, task_to_dict
from .model import Person, Box
from .resources import prepare_assets


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


@dataclass(frozen=True)
class Environment:
    simulator_config: object
    world_asset: str
    humanoid_config: object
    preparation: object


@dataclass(frozen=True)
class PreparedEpisode:
    episode: object
    assets: object
    environment: Environment


def prepare_episode(episode, environment):
    """Offline preparation. Existing output folders are never reused."""
    output = environment.preparation.output
    output.mkdir(parents=True, exist_ok=False)
    try:
        episode.validate()
        write_json(output / 'episode.json', task_to_dict(episode))
        assets = prepare_assets(episode, environment.preparation)
        write_json(output / 'resources.json', assets.evidence)
        return PreparedEpisode(episode, assets, environment)
    except Exception as error:
        result = TaskResult(uuid.uuid4().hex, TaskState.FAILED,
            provenance={'episode': episode.name, 'failed_stage': 'resources'},
            error_code='RESOURCE_PREPARATION_FAILED', error=str(error))
        write_json(output / 'result.json', asdict(result))
        raise TaskError(result) from error


def declare(world, episode, environment):
    for entity in episode.entities:
        if isinstance(entity, Person):
            world.actors.humanoid(entity.name, environment.humanoid_config,
                ground_location=dict(zip('XYZ', entity.position)),
                embodiment=environment.preparation.embodiment)
        elif isinstance(entity, Box):
            world.actors.resource(entity.name, ActorResource('box', size_cm=entity.size_cm),
                location=dict(zip('XYZ', entity.position)))
        else:
            raise TypeError(f'Unsupported episode entity: {type(entity).__name__}')
    for camera in episode.capture.cameras:
        mount = None if camera.target is None else SensorMount(
            camera.target, view=camera.view, pose=camera.pose)
        world.actors.sensor(camera.name, SensorConfig(camera.name,
            width=episode.capture.width, height=episode.capture.height,
            fov=camera.fov, pose=camera.pose if mount is None else type(camera.pose)()), mount=mount)


def run_episode(prepared, *, simulator=None):
    """Only World.run drives tasks. All demos emit exactly the same artifacts."""
    episode, environment = prepared.episode, prepared.environment
    output = environment.preparation.output
    owned = simulator is None
    world = None
    frames = []
    result = None
    try:
        simulator = simulator or Simulator(environment.simulator_config)
        world = simulator.load_world(environment.world_asset, fix_map=True)
        prepared.assets.install(world)
        declare(world, episode, environment)
        world.spawn_all()
        capture = CaptureConfig(tuple(Recording(world.actors[camera.name],
            output / f'{camera.name}.mp4',
            fps=1. / environment.simulator_config.fixed_delta_time / episode.capture.every_n_frames,
            every_n_frames=episode.capture.every_n_frames) for camera in episode.capture.cameras))

        def record(handle):
            frames.append({'world_frame': world.frame_index, 'status': asdict(handle.status),
                'entities': {entity.name: asdict(world.actors[entity.name].pose)
                             for entity in episode.entities}})

        result = world.run(episode.tasks, capture=capture, on_step=record,
            max_frames=episode.max_frames, raise_on_failure=False)
    except Exception as error:
        result = error.result if isinstance(error, TaskError) else TaskResult(
            uuid.uuid4().hex, TaskState.FAILED,
            provenance={'episode': episode.name, 'failed_stage': 'runtime'},
            error_code='EPISODE_EXECUTION_FAILED', error=str(error))
    finally:
        errors = []
        if world is not None:
            try:
                world.close()
            except Exception as error:
                errors.append(str(error))
        if owned and simulator is not None:
            try:
                simulator.close()
            except Exception as error:
                errors.append(str(error))
        if errors and result is not None:
            result = replace(result, state=TaskState.FAILED, error_code='CLEANUP_FAILED',
                error='; '.join(errors), provenance={**result.provenance,
                    'prior_error_code': result.error_code, 'prior_error': result.error})
    write_json(output / 'trace.json', frames)
    write_json(output / 'result.json', asdict(result))
    if not result.succeeded:
        raise TaskError(result)
    return result
