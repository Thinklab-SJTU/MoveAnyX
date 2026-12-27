"""SPEAR implementation of backend-independent map checks."""
from __future__ import annotations
from typing import Any
from ...mapcheck import MapCheck, MapCheckReport

class SpearMapCheckMixin:
    @property
    def map_check(self) -> MapCheck:
        return MapCheck(self)

    def _map_check_native(self, *, fix: bool = False) -> Any:
        library = self.game.get_unreal_object(uclass="UMapCheckLibrary")
        method = library.FixCurrentMap if fix else library.CheckCurrentMap
        # game.get_world() is a SPEAR world identifier, not a UObject pointer.
        # Let the bound service inject its actual UWorld into this parameter.
        return method(world_context_object="World", as_dict=True)
