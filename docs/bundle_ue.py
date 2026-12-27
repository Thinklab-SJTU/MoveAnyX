"""Embed portable tutorial programs and configuration templates for copying."""
import ast
import json
from pprint import pformat
from pathlib import Path

root = Path(__file__).resolve().parent
programs = {}
sources = root / "programs"
names = """minimal.py minimal_isaac.py minimal_walk.py sensors_ue.py sensors_isaac.py sensors_single_ue.py sensors_single_isaac.py
locomotion.py replay.py replay_refined_carry.py prepare_motion.py retarget_clip.py
carry.py search.py search_platforms.py convert_carry.py
session.py backend_settings.py settings.example.json""".split()
for name in names:
    text = (sources / name).read_text(encoding="utf8")
    if name.endswith(".py"):
        compile(text, name, "exec")
    else:
        json.loads(text)
    programs[name] = text


# Keep the authoring files modular and publish readable, self-contained scripts.
# Include only the helpers referenced by each entry point, never the main block
# of another example.
trees = {Path(name).stem: ast.parse(text) for name, text in programs.items() if name.endswith(".py")}


def names_defined(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {alias.asname or alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return {n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)}
    return set()


def local_import(node):
    return isinstance(node, ast.ImportFrom) and node.module in trees and node.level == 0


def configuration_reader(module, node):
    return isinstance(node, ast.FunctionDef) and (module, node.name) in {
        ("backend_settings", "read_settings"), ("session", "settings")
    }


def is_constant(node):
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return False
    names = names_defined(node)
    return bool(names) and all(name.isupper() for name in names)


def source_start(lines, node):
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
    if is_constant(node):
        while start > 0 and lines[start - 1].startswith("#"):
            start -= 1
    return start


def source_node(module, node):
    if configuration_reader(module, node):
        return f"def {node.name}():\n    return dict(SETTINGS)"
    lines = programs[module + ".py"].splitlines()
    return "\n".join(lines[source_start(lines, node):node.end_lineno])


def merge_sdk_imports(source):
    """Keep one top-level import for the SDK names shown in a copied program."""
    tree = ast.parse(source)
    imported = [node for node in tree.body
                if isinstance(node, ast.ImportFrom) and node.module == "moveanyx"]
    if not imported:
        return source
    used = {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    names = dict.fromkeys(
        (entry.name, entry.asname) for node in imported for entry in node.names
        if (entry.asname or entry.name) in used
    )
    terms = [name if alias is None else f"{name} as {alias}" for name, alias in names]
    statement = "from moveanyx import " + ", ".join(terms)
    if len(statement) > 99:
        statement = "from moveanyx import (\n" + "".join(f"    {term},\n" for term in terms) + ")"
    lines = source.splitlines(keepends=True)
    for node in reversed(imported):
        lines[node.lineno - 1:node.end_lineno] = (
            [statement + "\n"] if node is imported[0] and terms else []
        )
    return "".join(lines)


def standalone(entry, config=None):
    selected = {}
    definitions = {module: {name: node for node in tree.body for name in names_defined(node)}
                   for module, tree in trees.items()}

    def require(module, name):
        node = definitions[module][name]
        nodes = selected.setdefault(module, set())
        if node in nodes:
            return
        nodes.add(node)
        if configuration_reader(module, node):
            if config is None:
                raise ValueError(f"Missing inline settings for {entry}")
            return
        if local_import(node):
            for alias in node.names:
                if alias.asname and alias.asname != alias.name:
                    raise ValueError(f"Unsupported local import alias in {module}: {alias.name}")
                require(node.module, alias.name)
        else:
            for ref in ast.walk(node):
                if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load) and ref.id in definitions[module]:
                    require(module, ref.id)

    for node in trees[entry].body:
        if local_import(node):
            for alias in node.names:
                require(node.module, alias.name)

    order = []

    def visit(module):
        if module in order:
            return
        for node in trees[module].body:
            if node in selected[module] and local_import(node):
                visit(node.module)
        order.append(module)

    for module in selected:
        visit(module)
    imports = []
    helpers = []
    shared_constants = []
    for module in order:
        constants = []
        for node in trees[module].body:
            if node not in selected[module] or local_import(node):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append(source_node(module, node))
            elif is_constant(node):
                constants.append(source_node(module, node))
            else:
                helpers.append(source_node(module, node))
        if constants:
            shared_constants.append("\n".join(constants))

    entry_lines = programs[entry + ".py"].splitlines(keepends=True)
    entry_constants = []
    doc = ""
    for node in trees[entry].body:
        if node is trees[entry].body[0] and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            doc = source_node(entry, node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if not local_import(node):
                imports.append(source_node(entry, node))
        elif is_constant(node):
            entry_constants.append(source_node(entry, node))
        else:
            continue
        for i in range(source_start(entry_lines, node), node.end_lineno):
            entry_lines[i] = ""
    imports = list(dict.fromkeys(imports))
    imports.sort(key=lambda statement: not statement.startswith("from __future__ import "))
    settings = "" if config is None else (
        "# Set the input paths and task options before running the example.\n"
        "SETTINGS = " + pformat(config, sort_dicts=False, width=88)
    )
    header = [doc, "\n".join(imports), settings, "\n".join(entry_constants), *shared_constants]
    shared = "\n\n".join(helpers)
    if entry in {"minimal", "minimal_isaac", "sensors_ue", "sensors_isaac",
                 "sensors_single_ue", "sensors_single_isaac", "locomotion", "replay", "carry",
                 "search"}:
        # Put the paths and tutorial code first, with shared support below.
        start_main = trees[entry].body[-1].lineno - 1
        example = "".join(entry_lines[:start_main]).strip()
        main = "".join(entry_lines[start_main:]).strip()
        pieces = [*header, example, shared, main]
    else:
        pieces = [*header, shared, "".join(entry_lines).strip()]
    text = "\n\n".join(piece for piece in pieces if piece) + "\n"
    text = merge_sdk_imports(text)
    compile(text, entry + ".py", "exec")
    return text


# Embed only the configuration that the corresponding example uses.
base = ["editor", "project"]
backend = ["backend", *base, "level", "isaac_root", "isaac_level"]
body = ["embodiment", "character", "animations", "isaac_humanoid", "spear_humanoid"]
contact = backend + ["g1_usd"] + body + ["resources", "model", "solver"]
script_fields = {
    "locomotion": backend + body + ["bank", "start", "waypoints"],
    "retarget_clip": ["canonical_motion", "retarget_robot", "retarget_profile", "moveanyx", "models", "solver", "gmr_root"],
    "replay": backend + body + ["start", "action"],
    "carry": contact + ["box", "carry"],
    "convert_carry": contact + ["ue_resources", "ue_replay_binding"],
    "search": contact,
}
template = json.loads(programs["settings.example.json"])
script_settings = {key: {field: template[field] for field in fields}
                   for key, fields in script_fields.items()}
script_settings["locomotion"].update(
    level="/Game/MoveAnyXMinimal/MinimalFloor", bank="",
    start=[-150, 0, 0], waypoints=[[120, 0, 0]],
    spear_humanoid={**template["spear_humanoid"], "navigation_profile_path":
                    "/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation.DA_Navigation"},
)
for example in ("locomotion", "replay"):
    script_settings[example]["isaac_humanoid"] = {
        **template["isaac_humanoid"], "usd_path": template["g1_usd"],
    }
script_settings["replay"]["animations"] = {"clip": "/Game/MoveAnyX/Replay/G1Replay.G1Replay"}
script_settings["replay"]["isaac_humanoid"] = {
    **script_settings["replay"]["isaac_humanoid"],
    "animation_assets": {"clip": "results/retarget/unitree_g1.npz"},
}
standalone_programs = {name: standalone(Path(name).stem, script_settings.get(Path(name).stem))
                       for name in programs if name.endswith(".py") and name not in {
                           "session.py", "backend_settings.py", "minimal_walk.py", "prepare_motion.py", "search_platforms.py"
                       }}
for name in ("prepare_motion.py", "search_platforms.py"):
    standalone_programs[name] = programs[name]
(root / "ue-kit.js").write_text(
    "const standalonePrograms=" + json.dumps(standalone_programs, ensure_ascii=False) + ";\n", encoding="utf8", newline="\n")
print("Portable examples", len(standalone_programs))
