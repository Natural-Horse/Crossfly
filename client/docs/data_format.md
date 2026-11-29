# Evaluation data contract

The public evaluator consumes already-prepared evaluation annotations. It does not expose a recording, annotation or training-data preparation workflow.

Each `trajectory.json` provides:

- `trajectory_id`, optional `scene`, and the full natural-language `instruction`.
- `waypoints`: ordered objects with `role` (`start`, `turn`, `move`), `position` in metres and `yaw_rad`. Turn entries must include `turn_end_yaw_rad`.
- `history_segment_lengths`: one positive integer per waypoint interval, preserving the benchmark's recorded segment alignment. Annotation history reads these fields directly; it never opens raw recording CSVs.
- `targets.grasp_object_position`, `targets.place_target_position`: evaluator GT coordinates.
- `targets.grasp_scene_object_name`: exact object identity in the scene; `targets.place_name`: semantic support description.

Coordinate convention is the benchmark observation/body frame in the USD world, with the fixed transform to actual X500 base supplied in the calibration file. The policy action chunk contains 36 x 6 metric pose waypoints relative to the common observation origin, not incremental deltas between consecutive rows.

`configs/source_manifest.example.json` describes one prepared scene and its host/container paths. Scene USD must retain task-object meshes and the environment mesh used for temporary depth exposure; RGB remains in its normal Gaussian-scene appearance. Evaluation bundles and runtime assets are distributed outside Git.

The small JSON fixtures in `tests/fixtures` are evaluation annotations used by contract tests, not a runnable full scene.
