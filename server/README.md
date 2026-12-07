# CrossFly server

starVLA policy servers for QwenPI, QwenOFT, QwenFAST and QwenGR00T. Start with the [installation guide](../README.md#server). Commands below run from `server/`.

## Install

Create `.venv-server` on the inference machine following the root README, then activate it before entering `server/`. No client package, ROS or simulator installation is required on this machine. Use Python 3.11 and an appropriate CUDA build of PyTorch:

```bash
python -m pip install -e .
python scripts/check_release.py
```

The reference dependency versions are PyTorch 2.6 and Transformers 4.57. The `starVLA` namespace is retained for checkpoint compatibility, but only inference architecture/methods are shipped. Upstream: https://github.com/starVLA/starVLA .

Weights and FAST tokenizer assets are external. CrossFly baseline weights: https://www.modelscope.cn/datasets/mikegoblin/crossweight . Use a matching Qwen2.5-VL or Qwen3-VL base model and normalization file. Do not mix architectures, checkpoint generations, token vocabularies or action statistics.

## QwenOFT example

The tested OFT archive is `qwen25_oft_easy20x20_padding_step3000`: use `checkpoints/steps_3000_pytorch_model.pt` with `norm_stats_ego_subtask.json`. This server requires `action_route_format: route_subtask` and `action_supervision: direct_l1`; the older `oft_continuous_subtask_input_only_step5000_20260925` uses `token` and is not compatible with this example.

Export its runtime config before starting:

```bash
python scripts/export_inference_config.py --source /path/to/weights/config.yaml --output configs/oft.model.local.yaml
```

Copy the server example to a local configuration, then edit its checkpoint, inference config, base VLM and normalization paths:

```bash
cp configs/qwenoft.server.example.yaml configs/oft.server.local.yaml
# Edit configs/oft.server.local.yaml before running the next command.
python -m crossfly_policies.serve_crossfly_qwenoft \
  --server_yaml configs/oft.server.local.yaml --preflight
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_crossfly_qwenoft \
  --server_yaml configs/oft.server.local.yaml --host 0.0.0.0 --port 8111
```

Use `--preflight` to validate paths, image contract and action shape before loading weights.

## QwenPI example

```bash
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_crossfly_qwen_action \
  --server_yaml configs/qwenpi.server.example.yaml --port 8113
```

QwenPI uses the layer-wise flow-matching action head. Its continuation prefix follows the matching checkpoint's route/action protocol. The same entrypoint accepts vanilla QwenGR00T with a matching server config.

## QwenFAST example

```bash
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_crossfly_qwenfast \
  --config_yaml weights/QWENFAST/config.yaml \
  --checkpoint weights/QWENFAST/pytorch_model.pt --port 8110
```

Configure the local FAST tokenizer path and action normalization path in the checkpoint's inference configuration. The included FAST code only loads/decodes an existing tokenizer; no tokenizer fitting or training data is provided.

## Benchmark connection

In CrossFly, use the corresponding websocket endpoint and `--history-mode segment_history` for checkpoints expecting `[init_frame, history_frame, current_frame]`. History offset is 10 executed retained action waypoints, clamped to the segment start. Match the checkpoint's own image protocol; the generic servers also expose metadata for other supported input layouts.

For a standalone request using real images:

```bash
python scripts/query_baseline.py --uri ws://127.0.0.1:8111 \
  --images initial.png history.png current.png \
  --instruction "Fly to the table and pick up the bottle." \
  --subtask "Fly to the table." --catch bottle --place table
```


## Optional fine-tuning

Follow [fine-tuning with upstream starVLA](../docs/finetuning.md) in a separate environment. The guide covers the standard training entrypoint, configuration choices and returning a compatible checkpoint to this evaluator.

## Distribution contents

- `src/starVLA/`: plain VL interfaces, baseline model architectures and inference action heads.
- `src/crossfly_policies/`: navigation policy servers and request/RGB orchestration.
- `configs/`: server deployment examples containing no training recipes.
- `scripts/`: inference-config export and publication checks.

`scripts/export_inference_config.py` removes dataset-construction and training/optimizer sections from local model configs. A separately published weight archive must also use that inference-only config. See [protocol](docs/protocol.md), [validation](docs/validation.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
