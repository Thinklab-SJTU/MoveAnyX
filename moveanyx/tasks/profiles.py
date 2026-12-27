"""Adapters for existing native interactions; solver settings live in profiles."""
from dataclasses import dataclass, replace

from .model import Interact
from .runtime import NativeDriver, coordinates


@dataclass(frozen=True)
class NativeInteractionProfile:
    interaction: object

    def prepare(self, world, task, *, actor, target, selection=None, adaptation=None):
        if adaptation is not None:
            adaptation.validate()
            if adaptation.mode!='contact':raise NotImplementedError('Native interaction profiles solve contacts; authored fidelity is unsupported')
        if not isinstance(task, Interact):raise TypeError('Native interaction profile requires Interact')
        interaction = self.interaction
        if task.kind != interaction.kind:
            raise ValueError('Task and execution profile interaction kinds differ')
        # These are semantic goals, independent of solver/physics settings.
        allowed = {'carry': {'destination', 'route'},
                   'door': {'open_angle_degrees', 'mode'},
                   'push': {'direction', 'destination', 'route'},
                   'pull': {'direction', 'destination', 'route'},
                   'sit': {'stand_up'}}.get(task.kind, set())
        unknown = set(task.goal)-allowed
        if unknown:raise ValueError(f'Unsupported semantic goal fields: {sorted(unknown)}')
        goal = dict(task.goal)
        route = goal.pop('route', ())
        if route:
            raise NotImplementedError('This native interaction profile plans its own route; explicit waypoints are unsupported')
        if task.kind=='carry' and 'destination' not in goal:
            raise ValueError('Carry interaction goal requires destination')
        if goal.get('destination') is not None:
            goal['destination'] = tuple(coordinates(goal['destination']).values())
        if goal:interaction = replace(interaction, **goal)
        interaction.validate()
        driver = NativeDriver(world, actor, task, interaction=interaction, target=target)
        driver.provenance.update(executor='native_interaction', kind=interaction.kind,
                                 solver_profile=type(interaction).__name__)
        return driver
