# CrossFly baseline protocol

The public examples use ordinary starVLA baselines: QwenOFT (`crossfly_qwenoft_router_v1`), QwenPI (`crossfly_qwenpi_router_v1`) and QwenFAST (`qwenfast_deal_router_v1`). A websocket connection starts with metadata, followed by msgpack-numpy requests/responses.

`obs.rgb_frames` contains segment initial, t-10 (clamped to segment start), and current RGB, with identities `[init_frame, history_frame, current_frame]`. The step unit is an executed retained action waypoint. Task inputs contain natural-language instruction/subtask and semantic object/support names. Client-side subtask completion uses evaluator annotations and actual pose; this assistance is part of the evaluation protocol, not scene-state input to the model.

The model returns an action/manipulation route and optional metric 36x6 horizon. Both `ego` and `ego_delta` names denote the recorded common-observation-origin pose contract here; `use_delta_action=false` prohibits interpreting rows as consecutive increments. The fixed robot calibration transforms these waypoints for teleport execution.

Manipulation uses independent GroundingPI bbox prediction, temporary mesh exposure for same-pose depth, a shared surface-to-center pick correction service and cuRobo. Place uses raw depth backprojection. First-MANIP navigation snapshots precede every manipulation/base approach. GT and runtime scene state are evaluator-only.
