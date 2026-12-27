"""Configure and launch the SPEAR session for a simulator world."""

from __future__ import annotations

import json
from pathlib import Path


def _reconcile_stdout_flags(command_line_args: dict[str, str | None]) -> None:
    """Remove contradictory UE stdout switches in-place.

    SPEAR's defaults include ``-nostdout``. A caller that asks for captured UE
    output must not inherit that switch alongside ``-stdout``; UE's behavior
    otherwise depends on argument parsing order and may suppress diagnostics.
    """
    def matching(name: str) -> list[str]:
        return [
            key for key in command_line_args
            if key.split("=", 1)[0].casefold() == name.casefold()
        ]

    stdout_keys = matching("stdout")
    no_stdout_keys = matching("nostdout")
    if stdout_keys:
        for key in no_stdout_keys:
            command_line_args.pop(key, None)
    elif no_stdout_keys:
        for name in ("fullstdoutlogoutput",):
            for key in matching(name):
                command_line_args.pop(key, None)


def build_spear_config(settings, level_name: str):
    import spear

    output = Path(settings.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = spear.get_config()
    config.defrost()
    config.SPEAR.LAUNCH_MODE = settings.launch_mode
    config.SPEAR.INSTANCE.EDITOR_LAUNCH_MODE = "game"
    if settings.editor is not None:
        config.SPEAR.INSTANCE.EDITOR_EXECUTABLE = str(Path(settings.editor).resolve())
    if settings.game_executable is not None:
        config.SPEAR.INSTANCE.GAME_EXECUTABLE = str(
            Path(settings.game_executable).resolve())
    if settings.project is not None:
        project_path = Path(settings.project).resolve()
        config.SPEAR.INSTANCE.EDITOR_UPROJECT = str(project_path)
    config.SPEAR.INSTANCE.TEMP_DIR = str(output / "instance")
    config.SPEAR.INSTANCE.INITIALIZE_CLIENT_MAX_TIME_SECONDS = 240.0
    # A freshly rebuilt UE editor can spend several minutes compiling
    # project shaders before it services the first synchronous frame RPC.
    # Keep the ordinary interactive RPC contract, but do not tear down a
    # valid instance merely because that first frame exceeds two minutes.
    config.SPEAR.INSTANCE.CLIENT_INTERNAL_TIMEOUT_SECONDS = 600.0
    # Keep shader workers available. Fresh or changed projects may need to
    # compile shaders before RPC starts; -noshaderworker can make the
    # editor terminate before it creates the requested log.
    # The UE post-process debug canvas considers SPEAR's external texture
    # readback an unused material output. Suppress screen messages at startup
    # so they never contaminate generated camera images.
    for key in ("unattended", "nosplash", "noscreenmessages"):
        config.SPEAR.INSTANCE.COMMAND_LINE_ARGS[key] = None
    # UE 5.8 needs a persistent writable cache for animation compression.
    # A forced memory-only DDC rebuilds imported clips in every process and can
    # terminate a high-resolution multi-camera run at first playback.
    if settings.project is not None:
        ddc_path = Path(settings.project).resolve().parent / "Saved" / "DerivedDataCache"
        ddc_path.mkdir(parents=True, exist_ok=True)
        config.SPEAR.INSTANCE.COMMAND_LINE_ARGS["LocalDataCachePath"] = str(ddc_path)
        # The project descriptor may contain a checkout-relative SPEAR
        # path from another machine. Always expose the plugins bundled
        # with this Python package as explicit -PLUGIN arguments; this is
        # process-local and does not write a personal path into .uproject.
        descriptor = json.loads(project_path.read_text(encoding="utf-8"))
        plugin_roots = []
        for entry in descriptor.get("AdditionalPluginDirectories", []):
            plugin_root = Path(entry)
            if not plugin_root.is_absolute():
                plugin_root = project_path.parent / plugin_root
            plugin_roots.append(plugin_root)
        bundled_plugins = (
            Path(__file__).resolve().parents[3]
            / "spear" / "cpp" / "unreal_plugins"
        )
        if bundled_plugins.is_dir():
            plugin_roots.append(bundled_plugins)
        for plugin_root in plugin_roots:
            for plugin in sorted(plugin_root.glob("*/*.uplugin")):
                config.SPEAR.INSTANCE.COMMAND_LINE_ARGS[
                    f"PLUGIN={plugin.resolve()}"] = None
    config.SPEAR.INSTANCE.COMMAND_LINE_ARGS["ddc"] = "InstalledNoZenLocalFallback"
    config.SPEAR.INSTANCE.COMMAND_LINE_ARGS["abslog"] = str(output / "unreal.log")
    # Configure stencil before any world/components exist. Setting this CVar
    # at sensor-spawn time invokes FGlobalComponentReregisterContext, which
    # resets animation samplers and can invalidate active camera resources.
    config.SPEAR.INSTANCE.COMMAND_LINE_ARGS[
        "ini:Engine:[/Script/Engine.RendererSettings]:r.CustomDepth"] = "3"
    for key, value in settings.command_line_args.items():
        config.SPEAR.INSTANCE.COMMAND_LINE_ARGS[str(key)] = value
    _reconcile_stdout_flags(config.SPEAR.INSTANCE.COMMAND_LINE_ARGS)
    config.SP_CORE.SHARED_MEMORY_INITIAL_UNIQUE_ID = settings.rpc_port * 10000
    config.SP_SERVICES.RPC_SERVICE.RPC_SERVER_PORT = settings.rpc_port
    service = config.SP_SERVICES.INITIALIZE_ENGINE_SERVICE
    service.OVERRIDE_GAME_DEFAULT_MAP = True
    service.GAME_DEFAULT_MAP = level_name
    service.OVERRIDE_FIXED_DELTA_TIME = True
    service.FIXED_DELTA_TIME = settings.fixed_delta_time
    world_registry = config.SP_SERVICES.WORLD_REGISTRY_SERVICE
    world_registry.OVERRIDE_GAME_PAUSED = True
    world_registry.GAME_PAUSED = True
    # Keep SPEAR's own Unreal output device in sync with the -stdout
    # command-line switch.  Otherwise a caller can request startup output
    # yet receive an empty process log when UE fails before -abslog opens.
    config.SP_CORE.OUTPUT_LOG.ENABLE_STDOUT = any(
        key.split("=", 1)[0].casefold() == "stdout"
        for key in config.SPEAR.INSTANCE.COMMAND_LINE_ARGS
    )
    config.freeze()
    return config

def launch_spear(config):
    import spear

    spear.configure_system(config=config)
    return spear.Instance(config=config)
