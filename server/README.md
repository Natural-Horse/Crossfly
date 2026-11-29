# CrossFly server

This is the inference component of the single CrossFly repository. See the [root README](../README.md) for the complete deployment. Commands below run from `server/`.

Inference-only **starVLA** framework and baseline servers for the CrossFly benchmark. QwenPI, QwenOFT, QwenFAST and vanilla QwenGR00T share model loading, RGB preprocessing, action decoding and websocket transport.

This source release does not contain private spatial-memory method extensions. Dataset collection, training code, training configurations and DAgger are excluded.

## Install

Use Python 3.11 and an appropriate CUDA build of PyTorch:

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

Edit `configs/qwenoft.server.example.yaml` to point to a baseline checkpoint, its inference config, base VLM and normalization file:

```bash
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_crossfly_qwenoft \
  --server_yaml configs/qwenoft.server.example.yaml --port 8111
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

## Shared manipulation services

For a complete fresh GroundingPI environment, pinned source revision and weight layout, follow [grounding setup](../docs/grounding_setup.md).

GroundingPI is installed separately from https://github.com/groundingpi/GroundingPI in its own environment (bundled Transformers 5.7.0). Set `GROUNDINGPI_ROOT`, start its native inference server on port 8136 and run:

```bash
CUDA_VISIBLE_DEVICES=0 python -m crossfly_policies.serve_groundingpi_native \
  --model weights/vlm --host 127.0.0.1 --port 8136 \
  --attn-implementation eager --max-new-tokens 256
# In a second shell with the same GROUNDINGPI_ROOT:
python -m crossfly_policies.serve_groundingpi_adapter
```

`--model` is relative to `GROUNDINGPI_ROOT`, as required by upstream. Install the weights at `$GROUNDINGPI_ROOT/weights/vlm` or choose another project-relative directory. The native server must run with the isolated GroundingPI Python; install this package there with `pip install --no-deps -e .` after installing upstream dependencies.

The adapter exposes phase-aware bbox prediction on port 8137. Pick correction and direct place backprojection are shared manipulation services, independent of the navigation model:

```bash
python -m crossfly_policies.correction.serve \
  --checkpoint weights/CORRECTION/checkpoint.pt --device cuda:0 --port 8138
```

Robot-specific cuRobo planning lives in CrossFly. Follow its README's cuRobo runtime section; the evaluator starts the ROS/mailbox bridge automatically.

## Distribution contents

- `src/starVLA/`: plain VL interfaces, baseline model architectures and inference action heads.
- `src/crossfly_policies/`: baseline servers, request/RGB orchestration, grounding/correction adapters.
- `configs/`: server deployment examples containing no training recipes.
- `scripts/`: inference-config export and publication checks.

`scripts/export_inference_config.py` removes dataset-construction and training/optimizer sections from local model configs. A separately published weight archive must also use that inference-only config. See [protocol](docs/protocol.md), [validation](docs/validation.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
