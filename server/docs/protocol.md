# Policy server protocol

The client receives model metadata and sends MessagePack requests with a matching request ID. `obs.rgb_frames` contains `init_frame`, `history_frame` and `current_frame`. `task` contains the instruction, current subtask, semantic targets and navigation-stage labels.

Responses contain relative navigation actions or the historical MANIP route token. The navigation client treats that token as a stop signal. Action metadata defines horizon, dimensions, units and frame conventions. Scene ground truth and robot poses are evaluator-only.
