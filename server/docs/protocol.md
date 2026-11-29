# Plain starVLA inference on CrossFly

The framework factory explicitly exposes QwenPI, QwenOFT, QwenFast and vanilla QwenGR00T. It does not auto-import training modules or private model extensions.

QwenOFT uses protocol `crossfly_qwenoft_router_v1`; QwenPI uses `crossfly_qwenpi_router_v1`; QwenFAST uses `qwenfast_deal_router_v1`. The server sends metadata on websocket connection, then processes msgpack-numpy requests.

The segment-history example provides `obs.rgb_frames` ordered as `init_frame`, `history_frame`, `current_frame`; `task` contains the instruction, current subtask text, semantic catch/place targets and holding state. Responses contain the same request ID, a navigation/manipulation route and optionally an unnormalized metric action chunk. The metadata defines horizon, dimension, image contract and frame convention.

Model architectures retain checkpoint parameter names. Inference configurations include architecture/token/prompt/input settings but no dataloader, trainer or optimization sections. The Qwen wrapper may receive a generated route continuation for action conditioning; it does not construct supervised labels or a loss.

Grounding and correction use independent HTTP services. They receive observed RGB, bbox, registered depth and constant camera calibration, with no scene GT or target pose. All manipulation scoring and scene state stay in the benchmark process.
