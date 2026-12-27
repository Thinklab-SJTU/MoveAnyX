"""Install the retargeted clip set without modifying the source catalog."""

import json
import os
from pathlib import Path
import sys

import unreal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from install_navigation_turns import install_clip


def main():
    packet = Path(os.environ["MOVEANYX_TERRAIN_TRACKS"])
    output = Path(os.environ["MOVEANYX_TERRAIN_CLIP_RECEIPT"])
    root = os.environ["MOVEANYX_TERRAIN_ASSET_ROOT"].rstrip("/")
    if output.exists():
        raise FileExistsError(output)
    data = json.loads(packet.read_text(encoding="utf-8"))
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    receipt = {}
    for identity, rig in data.items():
        template = unreal.load_asset(rig["template"])
        if not isinstance(template, unreal.AnimSequence):
            raise ValueError(f"Missing target animation template for {identity}")
        clips = {name: install_clip(tools, f"{root}/{identity}/Clips", name, template, motion,
                                    loop=motion.get("loop", True))
                 for name, motion in rig["clips"].items()}
        receipt[identity] = dict(mesh=rig["mesh"], clips={name: clip.get_path_name() for name, clip in clips.items()})
    with output.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2)
    unreal.log(f"TERRAIN_CLIPS_INSTALLED {len(receipt)} rigs, receipt {output}")


if __name__ == "__main__":
    main()
