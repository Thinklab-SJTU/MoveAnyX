"""Verify SimCapture rgb24 instance masks against instance_manifest.json."""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


RGB24_MAX = 0xFFFFFF


def decode_image(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16)


def colorize_ids(ids: np.ndarray) -> np.ndarray:
    """Map ids to bright display colors without changing the stored masks."""
    values = ids.astype(np.uint32, copy=False)
    hashed = values * np.uint32(2654435761)
    preview = np.empty((*values.shape, 3), dtype=np.uint8)
    preview[..., 0] = 64 + ((hashed >> 0) & 191)
    preview[..., 1] = 64 + ((hashed >> 8) & 191)
    preview[..., 2] = 64 + ((hashed >> 16) & 191)
    preview[values == 0] = 0
    return preview


def write_previews(run_dir: Path | str, preview_dir: Path | str) -> None:
    run_dir = Path(run_dir)
    preview_dir = Path(preview_dir)
    for camera in ("instance_fp", "instance_tp"):
        source_dir = run_dir / camera
        target_dir = preview_dir / camera
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(source_dir.glob("*.png")):
            ids = decode_image(path)
            Image.fromarray(colorize_ids(ids), "RGB").save(target_dir / path.name)


def range_index(instance_id: int, starts: list[int], ends: list[int]) -> int | None:
    index = bisect.bisect_right(starts, instance_id) - 1
    if index >= 0 and instance_id <= ends[index]:
        return index
    return None


def validate_run(
    run_dir: Path | str,
    *,
    min_frames: int = 1,
    min_static_agreement: float = 0.0,
    require_multi_instance_components: int = 1,
    require_shared_ids: int = 1,
    min_persistent_frames: int = 1,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    errors: list[str] = []
    manifest_path = run_dir / "instance_manifest.json"
    if not manifest_path.is_file():
        return {"errors": [f"missing manifest: {manifest_path}"]}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("encoding") != "rgb24_le":
        errors.append(f"unexpected encoding: {manifest.get('encoding')!r}")
    if int(manifest.get("background_id", -1)) != 0:
        errors.append("background_id must be 0")

    actor_ids = {int(item["id"]) for item in manifest.get("actors", [])}
    if 0 in actor_ids:
        errors.append("actor id 0 collides with background")

    components = sorted(
        manifest.get("instanced_components", []),
        key=lambda item: int(item["first_id"]),
    )
    is_foliage_component = [
        "InstancedFoliageActor" in str(item.get("actor_path", ""))
        or "FoliageInstancedStaticMeshComponent" in str(item.get("component_path", ""))
        for item in components
    ]
    starts: list[int] = []
    ends: list[int] = []
    previous_end = 0
    for item in components:
        first_id = int(item["first_id"])
        count = int(item["instance_count"])
        last_id = first_id + count - 1
        if first_id <= 0 or count <= 0 or last_id > RGB24_MAX:
            errors.append(
                f"invalid component range {item.get('component_path')}: "
                f"{first_id}..{last_id}"
            )
        if first_id <= previous_end:
            errors.append(
                f"overlapping component range at {item.get('component_path')}"
            )
        starts.append(first_id)
        ends.append(last_id)
        previous_end = max(previous_end, last_id)

    for actor_id in actor_ids:
        if range_index(actor_id, starts, ends) is not None:
            errors.append(f"actor id {actor_id} overlaps an instanced range")

    fp_files = {path.stem: path for path in (run_dir / "instance_fp").glob("*.png")}
    tp_files = {path.stem: path for path in (run_dir / "instance_tp").glob("*.png")}
    aligned = sorted(set(fp_files) & set(tp_files))
    if len(aligned) < min_frames:
        errors.append(
            f"only {len(aligned)} aligned instance frames, need at least {min_frames}"
        )

    visible_by_component: list[set[int]] = [set() for _ in components]
    camera_visible_ids: dict[str, set[int]] = {"fp": set(), "tp": set()}
    camera_visible_foliage_ids: dict[str, set[int]] = {"fp": set(), "tp": set()}
    foliage_ids_by_frame: dict[str, list[set[int]]] = {
        "fp": [], "tp": []
    }
    unknown_ids: set[int] = set()
    static_agreements: list[float] = []
    instanced_pixels = 0
    foliage_pixels = 0

    for camera, files in (("fp", fp_files), ("tp", tp_files)):
        previous: np.ndarray | None = None
        previous_instanced: np.ndarray | None = None
        for frame in aligned:
            ids = decode_image(files[frame])
            current_foliage_ids: set[int] = set()
            unique_ids = np.unique(ids)
            non_background = unique_ids[unique_ids != 0]
            camera_visible_ids[camera].update(int(value) for value in non_background)

            for value in non_background:
                instance_id = int(value)
                component_index = range_index(instance_id, starts, ends)
                if component_index is not None:
                    visible_by_component[component_index].add(instance_id)
                    if is_foliage_component[component_index]:
                        current_foliage_ids.add(instance_id)
                        camera_visible_foliage_ids[camera].add(instance_id)
                elif instance_id not in actor_ids:
                    unknown_ids.add(instance_id)

            instanced_mask = np.zeros(ids.shape, dtype=bool)
            foliage_mask = np.zeros(ids.shape, dtype=bool)
            for component_index, (first_id, last_id) in enumerate(zip(starts, ends)):
                range_mask = (ids >= first_id) & (ids <= last_id)
                instanced_mask |= range_mask
                if is_foliage_component[component_index]:
                    foliage_mask |= range_mask
            instanced_pixels += int(np.count_nonzero(instanced_mask))
            foliage_pixels += int(np.count_nonzero(foliage_mask))

            if (
                previous is not None
                and previous_instanced is not None
                and previous.shape == ids.shape
            ):
                overlap = previous_instanced & instanced_mask
                if np.any(overlap):
                    static_agreements.append(
                        float(np.count_nonzero(previous[overlap] == ids[overlap]))
                        / float(np.count_nonzero(overlap))
                    )
            previous = ids
            previous_instanced = instanced_mask
            foliage_ids_by_frame[camera].append(current_foliage_ids)

    if unknown_ids:
        preview = sorted(unknown_ids)[:20]
        errors.append(f"unknown ids in PNG: {preview}")

    multi_instance_components = sum(
        1 for visible_ids in visible_by_component if len(visible_ids) >= 2
    )
    visible_foliage_components = sum(
        1 for index, visible_ids in enumerate(visible_by_component)
        if is_foliage_component[index] and visible_ids
    )
    multi_foliage_components = sum(
        1 for index, visible_ids in enumerate(visible_by_component)
        if is_foliage_component[index] and len(visible_ids) >= 2
    )
    if multi_foliage_components < require_multi_instance_components:
        errors.append(
            "no foliage component exposes at least two distinct visible ids"
        )

    agreement_min = min(static_agreements) if static_agreements else 0.0
    # Pixel coordinates are not object identities: wind, animation, camera
    # motion, and occlusion legitimately move an otherwise stable instance.
    # Keep this metric for explicitly fixed-camera diagnostics only; identity
    # stability is enforced by decoded-id persistence below.
    if min_static_agreement > 0 and static_agreements and agreement_min < min_static_agreement:
        errors.append(
            f"static pixel agreement {agreement_min:.6f} is below "
            f"{min_static_agreement:.6f}"
        )


    max_persistent_frames = 0
    for camera_frames in foliage_ids_by_frame.values():
        streaks: dict[int, int] = {}
        for frame_ids in camera_frames:
            streaks = {
                instance_id: streaks.get(instance_id, 0) + 1
                for instance_id in frame_ids
            }
            if streaks:
                max_persistent_frames = max(
                    max_persistent_frames, max(streaks.values())
                )
    if max_persistent_frames < min_persistent_frames:
        errors.append(f"no plant id persists for {min_persistent_frames} frames")
    shared_ids = (
        camera_visible_foliage_ids["fp"] & camera_visible_foliage_ids["tp"]
    )
    if len(shared_ids) < require_shared_ids:
        errors.append(
            f"only {len(shared_ids)} ids are shared by fp/tp; "
            f"need at least {require_shared_ids}"
        )
    if foliage_pixels == 0:
        errors.append("no foliage pixels are visible")

    return {
        "run_dir": str(run_dir.resolve()),
        "errors": errors,
        "aligned_frame_count": len(aligned),
        "first_frame": aligned[0] if aligned else None,
        "last_frame": aligned[-1] if aligned else None,
        "manifest_actor_count": len(actor_ids),
        "manifest_instanced_component_count": len(components),
        "manifest_instanced_instance_count": sum(
            int(item["instance_count"]) for item in components
        ),
        "visible_id_count_fp": len(camera_visible_ids["fp"]),
        "visible_id_count_tp": len(camera_visible_ids["tp"]),
        "shared_ids_between_cameras": len(shared_ids),
        "multi_instance_components_visible": multi_instance_components,
        "visible_foliage_components": visible_foliage_components,
        "multi_foliage_components_visible": multi_foliage_components,
        "instanced_mesh_pixel_count": instanced_pixels,
        "foliage_pixel_count": foliage_pixels,
        "shared_foliage_ids_between_cameras": len(shared_ids),
        "static_pixel_agreement_min": agreement_min,
        "static_pixel_agreement_samples": len(static_agreements),
        "max_instanced_id_persistent_frames": max_persistent_frames,
        "unknown_ids": sorted(unknown_ids),
        "max_foliage_id_persistent_frames": max_persistent_frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify per-plant SimCapture instance segmentation"
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--min-frames", type=int, default=10)
    parser.add_argument("--min-static-agreement", type=float, default=0.0)
    parser.add_argument("--require-multi-components", type=int, default=1)
    parser.add_argument("--require-shared-ids", type=int, default=1)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--preview-dir", type=Path)
    parser.add_argument("--min-persistent-frames", type=int, default=10)
    args = parser.parse_args()

    report = validate_run(
        args.run_dir,
        min_frames=args.min_frames,
        min_static_agreement=args.min_static_agreement,
        require_multi_instance_components=args.require_multi_components,
        require_shared_ids=args.require_shared_ids,
        min_persistent_frames=args.min_persistent_frames,
    )
    output = json.dumps(report, ensure_ascii=False, indent=2)
    print(output)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    if args.preview_dir:
        write_previews(args.run_dir, args.preview_dir)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
