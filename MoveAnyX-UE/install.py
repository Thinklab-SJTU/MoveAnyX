"""Install the MoveAnyX UE plugin into an existing C++ project."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent
SPEAR = ("SpCore", "SpServices", "SpUnrealTypes", "SpContent", "SpModuleRules")
PLUGINS = ("MoveAnyX",)


def prepare(project, spear):
    if project.suffix != ".uproject" or not project.is_file():
        raise ValueError("Choose the .uproject file")
    root = project.parent
    if not list((root / "Source").rglob("*Editor.Target.cs")):
        raise ValueError("Create a C++ class and an Editor target in the project first")
    original = project.read_bytes()
    config = json.loads(original)
    version = config.get("EngineAssociation", "")
    if version[:1].isdigit() and version.split(".")[:2] != ["5", "8"]:
        raise ValueError("Use a UE 5.8 project")
    directory = (spear / "cpp/unreal_plugins").resolve(strict=True)
    for name in SPEAR:
        if not (directory / name / (name + ".uplugin")).is_file():
            raise FileNotFoundError(f"Incomplete SPEAR checkout: {name}")
    others = config.setdefault("AdditionalPluginDirectories", [])
    paths = [(root / item).resolve() for item in others]
    for other in paths:
        if other != directory and any((other / n / (n + ".uplugin")).exists() for n in SPEAR):
            raise ValueError(f"A different SPEAR installation is already configured: {other}")
    if directory not in paths:
        try:
            path = os.path.relpath(directory, root)
        except ValueError:
            path = str(directory)
        others.append(Path(path).as_posix())
    enabled = config.setdefault("Plugins", [])
    # SimCapture now lives in the MoveAnyX descriptor. An installed legacy
    # descriptor still conflicts and is rejected by the scan below.
    enabled[:] = [p for p in enabled if p["Name"].lower() != "simcapture"]
    for name in (*PLUGINS, *SPEAR, "PythonScriptPlugin"):
        existing = next((p for p in enabled if p["Name"].lower() == name.lower()), None)
        if existing is None:
            enabled.append({"Name": name, "Enabled": True})
        elif not existing.get("Enabled"):
            raise ValueError(f"Enable {name} in your project before installation")

    destination = root / "Plugins"
    if destination.resolve() != destination:
        raise ValueError("Install into a project with a regular Plugins directory")
    # UE discovers plugins recursively. A second copy in a nested directory
    # could mask the one just installed and load incompatible native classes.
    known = {name.lower(): name for name in (*PLUGINS, *SPEAR, "SimCapture")}
    for folder in (destination, *paths):
        if folder == directory or not folder.is_dir():
            continue
        for manifest in folder.rglob("*.uplugin"):
            name = known.get(manifest.stem.lower())
            if name == "SimCapture":
                raise FileExistsError(f"Move the standalone SimCapture plugin outside the plugin search paths first: {manifest}")
            if name is None:
                try:
                    modules = json.loads(manifest.read_bytes()).get("Modules", [])
                except (ValueError, OSError):
                    continue
                if any(m.get("Name", "").lower() in {"simcapture", "moveanyx", "egolocomotioneditor"} for m in modules):
                    raise FileExistsError(f"Conflicting module found at {manifest}")
                continue
            expected = destination / name
            if name in SPEAR or manifest.parent != expected:
                raise FileExistsError(f"Conflicting plugin found at {manifest}")
    todo = []
    for name in PLUGINS:
        src = ROOT / "Plugins" / name
        dst = destination / name
        if not (src / (name + ".uplugin")).is_file():
            raise FileNotFoundError(src)
        if dst.resolve() != dst:
            raise ValueError(f"Plugin location resolves outside the project: {dst}")
        if dst.exists():
            for file in src.rglob("*"):
                if file.is_file():
                    other = dst / file.relative_to(src)
                    if not other.is_file() or file.read_bytes() != other.read_bytes():
                        raise FileExistsError(f"Plugin differs. Preserve and reconcile it first: {dst}")
        else:
            todo.append((src, dst))
    return original, config, todo


def install(project, spear, check=False):
    project = project.expanduser().resolve(strict=True)
    original, config, todo = prepare(project, spear.expanduser())
    update = config != json.loads(original)
    print("Plugins to add:", ", ".join(dst.name for _, dst in todo) or "none")
    print("Update descriptor:", update)
    if check or not (update or todo):
        return
    with tempfile.TemporaryDirectory(dir=project.parent) as tmp:
        staging = Path(tmp)
        for src, dst in todo:
            shutil.copytree(src, staging / dst.name)
        descriptor = staging / project.name
        descriptor.write_text(json.dumps(config, indent=4, ensure_ascii=False) + "\n", encoding="utf8")
        if project.read_bytes() != original:
            raise RuntimeError("Project changed during installation")
        if update:
            backup = project.with_suffix(".uproject.before-moveanyx")
            with backup.open("xb") as f:
                f.write(original)
            print("Descriptor backup:", backup)
        for _, dst in todo:
            dst.parent.mkdir(exist_ok=True)
            if dst.resolve() != dst or dst.exists():
                raise FileExistsError(dst)
            (staging / dst.name).rename(dst)
        if update:
            descriptor.replace(project)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--spear", type=Path, default=Path("spear"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    install(args.project, args.spear, args.check)
