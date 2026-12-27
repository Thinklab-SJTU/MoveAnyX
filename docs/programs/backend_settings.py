"""Read the tutorial settings and resolve local input paths."""
import json
from pathlib import Path

# Run from the checkout root so checked-in and copied examples use the same paths.
HERE = Path.cwd()


def read_settings():
    return json.loads((HERE / "settings.json").read_text(encoding="utf8"))


def asset_path(value):
    return (HERE / Path(value).expanduser()).resolve(strict=True)
