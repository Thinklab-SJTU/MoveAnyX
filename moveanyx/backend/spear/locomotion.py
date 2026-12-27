"""SPEAR reflection adapter for automatic locomotion."""
from dataclasses import fields
from math import isfinite

from ...locomotion import LocomotionStatus


def locomotion_status_from_spear(value):
    value = value.get("ReturnValue", value)
    normalized = {str(k).replace("_", "").lower(): v for k, v in value.items()}
    return LocomotionStatus(**{
        field.name: normalized.get(field.name.replace("_", ""), field.default)
        for field in fields(LocomotionStatus)
    })


class SpearLocomotionMixin:
    def _get_locomotion_library(self):
        if self._locomotion_library is None:
            self._locomotion_library = self.game.get_unreal_object(uclass="UHumanoidLocomotionLibrary")
        return self._locomotion_library

    def enable_automatic_locomotion(self, humanoid, *, speed=55.0, draw_debug=False):
        if not isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        actor = self._get_humanoid_handle(humanoid)
        return locomotion_status_from_spear(self._get_locomotion_library().EnableAutomaticLocomotion(
            Humanoid=actor, Speed=float(speed), DrawDebug=bool(draw_debug), as_dict=True))

    def disable_automatic_locomotion(self, humanoid):
        actor = self._get_humanoid_handle(humanoid)
        return locomotion_status_from_spear(self._get_locomotion_library().DisableAutomaticLocomotion(
            Humanoid=actor, as_dict=True))

    def locomotion_status(self, humanoid):
        actor = self._get_humanoid_handle(humanoid)
        return locomotion_status_from_spear(self._get_locomotion_library().GetLocomotionStatus(
            Humanoid=actor, as_dict=True))
