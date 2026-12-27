# Retargeting evaluation

MoveAnyX Team

[Scores and protocol](../../docs/retarget-evaluation.md) · [中文说明](../../docs/retarget-evaluation.zh-CN.md)

The [main results](expected.csv) compare the HOI-Retarget projection with the default MoveAnyX refinement. Each setting covers three robots and three metrics. The CSV contains 54 scores and the number of valid paired tasks for each score.

## Run the evaluation

Use Python 3.11 in the root of the MoveAnyX checkout. Follow the [contact retargeting setup](../../docs/contact-retargeting.md) to prepare licensed data, HOI-Retarget and matching static calibrations. Both methods come from a single call to the standard backend for each task.

1. Install the motion dependencies and check the registered inputs. Replace the example paths with local paths. The dataset root must contain `motions/<raw>/motion_actor.bvh`, `metadata.json` and `object_tracks/` in each motion directory, plus `object_meshes/` under the dataset root.

```bash
python -m pip install -e .
python -m pip install -r scripts/requirements-contact.txt
python -m scripts.retarget_evaluation.prepare_sources --hiphi ../HiPHI --model ../SMPLX_NEUTRAL.npz --check-only
python -m scripts.retarget_evaluation.prepare_sources --hiphi ../HiPHI --model ../SMPLX_NEUTRAL.npz --solver ../HOI-Retarget --output results/run01/sources
```

The source program checks the registered file hashes in `sources.json`, fits each time window through the HiPHI adapter with 120 iterations at 30 Hz and records the input and output identities. Use `--source Cause_motion-push_0072` on the last two commands for a single clip. Use a fresh run directory for a new fit.

2. Generate the compared motions from this run. Each task ID is `<source>__<rig>__<condition>`. Use the joint names in `rigs.json`. The conditions for each source are in `tasks.json`. Scale object vertices by `scale` about the local origin. Compensate vertical displacement to preserve the lowest world point. Add the world translation `delta` in metres, multiplied per frame by `envelope` when present. These are the paper's prescribed perturbations. Keep target geometry, object poses and frame times identical across methods.

```bash
python -m scripts.retarget_evaluation.generate --sources results/run01/sources --output results/run01/poses --model ../SMPLX_NEUTRAL.npz --solver ../HOI-Retarget --bindings ../MoveAnyX-Asset-Folders/retarget
```

Add `--task Cause_motion-push_0072__g1__original` to run the example pair. Use distinct task IDs to distribute the work. The generator preserves the calibration offset in the native outputs and removes it from both body and object in the scoring copy.

The evaluator reads `results/run01/poses/<method>/poses/<task-id>/poses.npz` for both `baseline` (HOI-Retarget) and `current` (default MoveAnyX refinement). The archives must load with `allow_pickle=False`.

| Key | Shape | Convention |
| --- | --- | --- |
| `names` | B | Unique Unicode bone names in world transform order |
| `world` | T × B × 10 | UE world positions in cm, quaternion XYZW and XYZ scale |
| `objects` | T × 10 | UE object transforms, unit scale, mesh scaled separately |
| `source_frames`, `blend_frames` | T | Both equal 0 through T−1 |
| `blend_alpha` | T | All zeros |

3. Supply the same registered hand skin for all methods through `profiles.json` or the legacy layout `<bindings>/<rig>/binding.json`. The standard [hand skin reader](../../moveanyx/retarget/hand_fit/bindings.py) maps `skin_bones[].name` to the pose. For each of `left` and `right`, provide `vertices`, `influences_per_vertex`, and paths to `influence_bones_file` (int32), `influence_weights_file` (float32), `influence_local_positions_file` (float32 XYZ in UE cm) and `triangles_file` (int32 triples). Buffer data is little-endian. Preserve vertex order because contact sampling uses evenly spaced vertex indices.

```bash
python -m scripts.retarget_evaluation.evaluate --sources results/run01/sources --poses results/run01/poses --model ../SMPLX_NEUTRAL.npz --bindings ../MoveAnyX-Asset-Folders/retarget --output results/run01/metrics --main-only
```

For a single pair, add `--task Cause_motion-push_0072__g1__original` to the evaluation command. The evaluator verifies the source receipt, frame mapping, object translation, rotation and scale. Missing or misaligned inputs stop scoring. Choose a new output directory.

The evaluation writes per-frame source distances, paired measurements, task metrics and input hashes to the local run directory. The full 1,146-task run also writes `scores.csv`. A single-task run skips aggregation.

## Check an evaluation run

To aggregate a complete run again, use the directory produced by the evaluator. The command requires only the Python standard library.

```bash
python scripts/retarget_evaluation/reproduce.py --input-dir results/run01/metrics --output results/run01/scores.csv
```

To verify both the scores and paired sample counts against the released reference, add `--check scripts/retarget_evaluation/expected.csv`. The comparison uses an absolute tolerance of 1e-12. A new fit, solver build or numerical environment can change the measured values.

## Tests

```bash
python -m unittest scripts.retarget_evaluation.test_geometry scripts.retarget_evaluation.test_evaluate
```
