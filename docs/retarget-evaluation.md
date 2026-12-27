# Retargeting evaluation

MoveAnyX Team · [中文](retarget-evaluation.zh-CN.md) · [Tutorials](README.md)

This run compares **HOI-Retarget → default MoveAnyX refinement** on the same 80 HiPHI clips with three robots. Contact thresholds are **≤15 mm for the source and ≤10 mm for the robot**.

| Setting | Robot | F1 ↑ | Ref (mm) ↓ | Depth (mm) ↓ |
| --- | --- | ---: | ---: | ---: |
| Original | G1 | 0.985 → **0.988** | 25.71 → **16.57** | 50.24 → **1.35** |
| Original | H2 Plus | 0.970 → **0.988** | 30.20 → **8.22** | 48.57 → **1.43** |
| Original | A3 Ultra | 0.968 → **0.988** | 30.05 → **8.73** | 45.37 → **1.97** |
| Scale | G1 | 0.985 → **0.988** | 28.76 → **16.24** | 50.55 → **1.44** |
| Scale | H2 Plus | 0.969 → **0.988** | 30.09 → **9.11** | 51.17 → **1.53** |
| Scale | A3 Ultra | 0.966 → **0.986** | 32.74 → **8.15** | 45.70 → **1.89** |
| Displacement | G1 | 0.985 → **0.989** | 27.73 → **19.87** | 45.31 → **1.44** |
| Displacement | H2 Plus | 0.974 → **0.988** | 30.14 → **7.99** | 40.39 → **1.72** |
| Displacement | A3 Ultra | 0.966 → **0.986** | 31.76 → **6.80** | 38.43 → **2.23** |

## Run from raw motion files

Use the MoveAnyX source checkout with licensed HiPHI and SMPL-X files, HOI-Retarget and [robot calibrations](contact-retargeting.md). Follow the [commands and input specification](../scripts/retarget_evaluation/README.md) with a new output directory.

1. Run `prepare_sources` to verify the 69 raw recordings and fit the [80 registered clips](../scripts/retarget_evaluation/sources.json) through the HiPHI adapter at 30 Hz.
2. Run `generate` on those inputs. For each of the [1,146 tasks](../scripts/retarget_evaluation/tasks.json), a single call to the standard backend produces the projection (`baseline`) and default refinement (`current`).
3. Run `evaluate --main-only` to score these pairs. The evaluator checks frame alignment and object transforms, then writes `task_metrics.csv`, `lineage.json` and, for the full run, `scores.csv`. Missing inputs stop scoring.

## Metrics

- **Contact F1.** For each hand and frame, measure the nearest distance to the object surface. The source uses fitted SMPL-X vertices whose largest skinning weight belongs to a wrist or finger. The source threshold was calibrated against reviewed labels on these same clips, independently of robot scores. The robot uses up to 1,024 evenly spaced vertex indices per hand. Pool both hands within each task and compute F1 = 2TP / (2TP + FP + FN).
- **Reference distance.** Select each hand’s source contact frame nearest transport onset, using the clip midpoint as the time reference if the transport phase is missing. Project the closest raw finger joint onto the object. Track the fixed surface point and take the 95th percentile of its distance to the robot hand surface over source contact frames.
- **Depth.** For closed convex object meshes, take the deepest vertex intrusion per hand and frame, then the 95th percentile across both hands and all frames.
- **Weighting.** Average clips within each recording, then weight recordings equally. Scale gives equal weight to 1.25× and 0.80×. Displacement gives equal weight to planar, upward and downward shifts.
