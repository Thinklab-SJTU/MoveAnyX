"""Extensible, backend-independent map sanity checks."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable

@dataclass(frozen=True)
class MapCheckIssue:
    rule: str
    code: str
    message: str
    severity: str = "error"
    fixed: bool = False

@dataclass(frozen=True)
class MapCheckReport:
    valid: bool
    map_name: str = ""
    navigation_data_count: int = 0
    navigation_bounds_count: int = 0
    maximum_surface_offset: float = 0.0
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    issues: tuple[MapCheckIssue, ...] = ()
    rule_reports: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_backend(cls, value: Any) -> "MapCheckReport":
        raw = value.get("ReturnValue", value) if isinstance(value, dict) else value
        if not isinstance(raw, dict):
            raise RuntimeError("MapCheck backend returned an invalid report")
        def get(name: str, default: Any):
            key = next((k for k in raw if str(k).replace("_", "").lower() == name.replace("_", "").lower()), None)
            return raw.get(key, default) if key is not None else default
        errors = tuple(map(str, get("errors", ()) or ()))
        warnings = tuple(map(str, get("warnings", ()) or ()))
        issues = tuple(MapCheckIssue("navigation", item, item) for item in errors)
        return cls(bool(get("bValid", False)), str(get("map_name", "")), int(get("navigation_data_count", 0)), int(get("navigation_bounds_count", 0)), float(get("maximum_surface_offset", 0.0)), errors, warnings, issues, {"navigation": raw})

    def format(self) -> str:
        lines = [f"MapCheck {self.map_name or '<unknown>'}: {'valid' if self.valid else 'INVALID'}"]
        for issue in self.issues:
            lines.append(f"  [{issue.severity}] {issue.rule}: {issue.code} ({issue.message})")
        return "\n".join(lines)

class MapCheckRule(ABC):
    """One independently replaceable sanity rule and its optional fixer."""
    name: str
    @abstractmethod
    def evaluate(self, report: MapCheckReport) -> Iterable[MapCheckIssue]: ...
    def can_fix(self, issue: MapCheckIssue) -> bool:
        return False

class NavigationMeshRule(MapCheckRule):
    name = "navigation"
    def evaluate(self, report: MapCheckReport) -> Iterable[MapCheckIssue]:
        yield from (issue for issue in report.issues if issue.rule == self.name)
    def can_fix(self, issue: MapCheckIssue) -> bool:
        return True
    def fix(self, backend: Any) -> None:
        backend._map_check_native(fix=True)

class MapCheck:
    """Runs native checks and applies registered rules in deterministic order."""
    def __init__(self, backend: Any, rules: Iterable[MapCheckRule] | None = None):
        self.backend = backend
        self._rules = list(rules or (NavigationMeshRule(),))
    @property
    def rules(self) -> tuple[MapCheckRule, ...]:
        return tuple(self._rules)
    def register(self, rule: MapCheckRule) -> None:
        if any(item.name == rule.name for item in self._rules):
            raise ValueError(f"MapCheck rule already registered: {rule.name}")
        self._rules.append(rule)
    def check(self, *, build_navigation: bool = False) -> MapCheckReport:
        native = MapCheckReport.from_backend(self.backend._map_check_native(fix=build_navigation))
        issues = tuple(issue for rule in self._rules for issue in rule.evaluate(native))
        return MapCheckReport(native.valid and not any(i.severity == "error" for i in issues), native.map_name, native.navigation_data_count, native.navigation_bounds_count, native.maximum_surface_offset, native.errors, native.warnings, issues, native.rule_reports)
    def require_valid(self, *, fix: bool = False) -> MapCheckReport:
        report = self.check(build_navigation=fix)
        if not report.valid:
            hint = "\n  hint: retry load_world(..., fix_map=True)" if not fix else ""
            raise RuntimeError(report.format() + hint)
        return report