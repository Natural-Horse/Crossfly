# Evaluation metrics

Each stage is scored at its first MANIP token, using the actual native base pose converted into the training-body frame by the measured calibration. Later movement cannot change that snapshot.

- First-stage and second-stage SR: horizontal target distance ≤ 1 m and height offset in [-0.2, 0.4] m.
- IRR_pick: among first-stage successes, the fraction with heading error ≤ 45°.
- Full-task SR: both stages pass their position/height gates and the client completes the two-stage sequence.

Stage SRs and full-task SR divide by the scheduled split size. Missing episodes count as failures. IRR_pick divides by first-stage successes and is null if this denominator is zero. No downstream operation success is reported.
