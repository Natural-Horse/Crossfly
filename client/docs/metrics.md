# CrossFly evaluation metrics

Navigation uses teleport execution of predicted action waypoints. Aerial manipulation uses SO100+X500, GroundingPI, registered mesh depth, a surface-to-center residual predictor for pick, and cuRobo. Grasping uses the assisted attachment protocol rather than friction/contact success.

| Outcome | Definition |
|---|---|
| Pick navigation SR | At the first pick MANIP token, horizontal distance to the pick target is <=1 m and signed height offset is in [-0.2, +0.4] m. |
| Pick operation SR | Actual gripper TCP is within 0.035 m of the selected object's mesh geometry center immediately before attachment, and attachment is recorded. |
| Place navigation SR | At the first place MANIP token, the same position/height gate holds against the place target. |
| Place operation SR | After release, the object is detached and its mesh geometry center has horizontal distance <0.75 m to the annotated place target. |
| Full task SR | Both navigation gates, pick and place success, and a completed client manipulation sequence. |
| IRR_pick | Among pick-navigation successes, fraction whose yaw error toward the target is <=45 degrees at that first MANIP snapshot. |

Each stage SR is its explicit stage flag summed over all scheduled trajectories; it is not divided by successes at the preceding stage. Full task success uses the conjunction above. Missing later stages count as failure. Stage flags are retained independently; the summarizer does not silently reclassify navigation failures based on arm approach.

The episode/scoring CLI explicitly defaults to the revised 0.75 m placement threshold. The low-level `compute_relative_metrics` compatibility helper retains its earlier 0.50 m default for existing callers; public CLI callers pass 0.75 explicitly and save the threshold with every result. Old 0.50 m artifacts can be rescored without changing the original record.

Navigation is measured before freeze, grounding, correction and cuRobo/base approach. TCP, mesh center, USD root, rigid-body origin and camera optical center remain distinct. Grasp GT is the selected physical object's mesh geometry center; placement uses released mesh center XY. Ground-truth coordinates stay on the evaluator side.
