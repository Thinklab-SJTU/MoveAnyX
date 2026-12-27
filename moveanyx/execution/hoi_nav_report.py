"""Serialize the result of HoiNav validation for offline inspection."""
from __future__ import annotations

import json
from pathlib import Path


def write_hoi_nav_report(output: Path, verification: dict) -> Path:
    report = output / "result.json"
    report.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    return report
