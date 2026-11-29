# Validation scope

On 2026-11-28 the exported package was installed in a separate environment and strictly loaded the real `qwen25_oft_easy20x20_padding_step3000` checkpoint. A second host running Isaac Sim sent actual `[initial, history, current]` observations over WebSocket; the server returned action chunks that the evaluator executed throughout a 20-inference navigation smoke episode.

The exported GroundingPI native wrapper and adapter also processed the actual pre-grasp RGB frame. The depth-residual correction service loaded the v4 checkpoint and returned a camera-optical target from actual aligned depth. These are deployment checks, not aggregate model accuracy measurements.

Additional checks cover compilation, private-path/training-import rejection, ordinary starVLA framework/server imports, three-frame request preprocessing and baseline action-head inference. QwenPI, QwenFAST and vanilla QwenGR00T have not each completed a new simulator episode in this deployment check.

External weights, FAST tokenizer assets, scene/robot assets and the ROS/Isaac Sim environment are required for full evaluation. The GroundingPI native server must use its isolated dependency environment and a generation budget of at least 256 tokens to match the adapter.
