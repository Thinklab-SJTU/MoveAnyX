"""Recompute retargeting Tables 4-6 from a complete experiment directory."""

import argparse
import base64
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
SOURCE_MM = 15
ROBOT_MM = 10
RIGS = ("g1", "unitree_h2_plus", "agibot_a3_ultra_t3d0")
MAIN = ("baseline", "current")
PARTS = {"scale": ("large", "small"), "shift": ("planar", "height_up", "height_down")}
CONDITIONS = ("original", *PARTS["scale"], *PARTS["shift"])
PRIMARY = ("F10", "Ref", "Depth")
FIELDS = ("table", "rig", "method", "condition", "metric", "pairs", "score")


def contact_metrics(gaps_mm, robot_contacts_b64):
    """Frames alternate left and right. Robot contacts at 10 mm are packed MSB first."""
    n = len(gaps_mm)
    if not n or n % 2 or any(not math.isfinite(g) or g < 0 for g in gaps_mm):
        raise ValueError("Expected two finite, nonnegative hand gaps per frame")
    truth = [g <= SOURCE_MM for g in gaps_mm]
    packed = base64.b64decode(robot_contacts_b64, validate=True)
    bits = "".join(f"{byte:08b}" for byte in packed)
    if len(packed) == (n + 7) // 8 and "1" not in bits[n:]:
        mask = bits[:n]
    elif len(packed) == (3 * n + 7) // 8 and "1" not in bits[3*n:]:
        # Older measurement files stored the 10 mm mask between two other masks.
        if any(a > b or b > c for a, b, c in zip(bits[:n], bits[n:2*n], bits[2*n:])):
            raise ValueError("Inconsistent nested robot contact masks")
        mask = bits[n:2*n]
    else:
        raise ValueError("Invalid robot mask length or padding")
    tp = sum(hit and bit == "1" for hit, bit in zip(truth, mask))
    total = sum(truth) + mask.count("1")
    return {"F10": 2 * tp / total if total else None}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def measurements(folder):
    sources = json.loads((HERE / "sources.json").read_bytes())
    plan = json.loads((HERE / "tasks.json").read_bytes())
    clips = {}
    for row in read_csv(folder / "source_gaps.csv"):
        key = row["source"]
        gaps = list(map(float, row["gaps_mm"].split()))
        if key in clips or not row["raw"] or len(gaps) != 2 * int(row["frames"]):
            raise ValueError(f"Invalid or duplicate clip {key}")
        spec = sources[key]
        if row["raw"] != spec["raw"] or any(float(row[k]) != spec[k] for k in ("start_seconds", "seconds", "frames")):
            raise ValueError(f"Clip window does not match the protocol for {key}")
        clips[key] = row["raw"], gaps
    if clips.keys() != sources.keys() or plan.keys() != sources.keys():
        raise ValueError("Source roster does not match the paper protocol")

    tasks = defaultdict(dict)
    for row in read_csv(folder / "measurements.csv"):
        rig, condition, source, method = (row[k] for k in ("rig", "condition", "source", "method"))
        raw, gaps = clips[source]
        task = tasks[rig, condition, raw, source]
        if rig not in RIGS or condition not in CONDITIONS or method in task:
            raise ValueError(f"Invalid or duplicate measurement {rig}/{condition}/{source}/{method}")
        values = contact_metrics(gaps, row["robot_contacts_b64"])
        for name in ("Ref", "Depth"):
            # A blank field means the measurement is undefined for this task.
            value = float(row[name]) if row[name] else None
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Non-finite {name} for {source}/{rig}/{method}")
            values[name] = value
        task[method] = values
    expected = {(rig, condition, clips[key][0], key)
                for rig in RIGS for key in plan for condition in plan[key]}
    if expected != tasks.keys():
        raise ValueError("Incomplete or unexpected task roster")
    for key, task in tasks.items():
        if set(task) != set(MAIN):
            raise ValueError(f"Incomplete or unknown methods for {key}")
    return tasks


def layout():
    for table, setting in ((4, "original"), (5, "scale"), (6, "shift")):
        for rig, method, metric in product(RIGS, MAIN, PRIMARY):
            yield table, rig, method, setting, metric


def compute(input_dir):
    """Return table cells without reading expected scores."""
    tasks = measurements(Path(input_dir))
    rows = []
    for table, rig, method, setting, metric in layout():
        parts = PARTS.get(setting, (setting,))
        groups = {part: defaultdict(list) for part in parts}
        count = 0
        for (body, condition, raw, source), task in tasks.items():
            if body != rig:
                continue
            if condition not in parts or any(task[m][metric] is None for m in MAIN):
                continue
            groups[condition][raw].append(task[method][metric])
            count += 1
        if not all(groups.values()):
            raise ValueError(f"No paired observations for {rig}/{setting}/{metric}")
        # Give clips in each file, files in each setting, and settings equal weight in turn.
        score = mean(mean(mean(clips) for clips in files.values()) for files in groups.values())
        rows.append(dict(zip(FIELDS, (table, rig, method, setting, metric, count, score))))
    return rows


def check(rows, path):
    def key(row):
        return tuple(str(row[name]) for name in FIELDS[:-2])

    expected = list(read_csv(path))
    reference = {key(row): row for row in expected}
    if len(reference) != len(expected) or set(reference) != {key(row) for row in rows}:
        raise ValueError("Reference table layout differs")
    for row in rows:
        ref = reference[key(row)]
        if (row["pairs"] != int(ref["pairs"]) or
                not math.isclose(row["score"], float(ref["score"]), abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f"Mismatch at {key(row)} for pairs or score")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="New run directory with source_gaps.csv and measurements.csv")
    parser.add_argument("--main-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check", type=Path, help="Verify against this reference CSV")
    parser.add_argument("--output", type=Path, help="Write computed cells to a new CSV")
    args = parser.parse_args()
    rows = compute(args.input_dir)
    if args.check:
        check(rows, args.check)
        print(f"Verified {len(rows)} scores and paired sample counts against {args.check.name}")
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} cells to {args.output}")
    elif not args.check:
        print(f"Computed {len(rows)} cells")


if __name__ == "__main__":
    main()
