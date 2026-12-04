# Navigation protocol

The policy receives initial, t-minus-10 and current RGB observations, language instructions, semantic targets and the navigation stage. Baseline compatibility retains the historical `operation` and `x500_state` fields as stage labels. They do not trigger robot operations.

The policy returns metric relative action horizons or a MANIP stop token. All retained points in one horizon share a captured observation origin. The navigation mailbox accepts only `capture_origin`, `navigate_body` and `mark_manipulation`. The last operation captures an evaluator-only native pose; its acknowledgement exposes no pose or target coordinates.

After the first stage's stop token, the client resets its RGB segment history and starts the second navigation stage. After the second stop token, navigation ends. Ground-truth trajectories, poses and scores never enter policy requests.
