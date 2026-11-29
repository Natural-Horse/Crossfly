# GroundingPI and correction services

Run these on the CUDA server for aerial manipulation. Navigation-only evaluation does not need them. The native reference server avoids vLLM and uses GroundingPI's bundled Transformers 5.7.0 fork in a separate environment.

```bash
# From the CrossFly repository root:
mkdir -p deps
git clone https://github.com/groundingpi/GroundingPI.git deps/GroundingPI
git -C deps/GroundingPI checkout 98641f0b8ed94a091f1457e0e624c49c0ebf3876
mkdir -p deps/GroundingPI/vendor/transformers
tar -xzf deps/GroundingPI/third_party/transformers.tar.gz -C deps/GroundingPI/vendor/transformers
python3.11 -m venv .venv-grounding
.venv-grounding/bin/python -m pip install \
  torch==2.6.0 torchvision==0.21.0 qwen-vl-utils==0.0.14 \
  'Pillow>=10,<12' 'numpy>=1.26,<2' -e ./deps/GroundingPI/vendor/transformers
```

Install [GroundingPI weights](https://www.modelscope.ai/models/GroundingPI/GroundingPI) under `deps/GroundingPI/weights/vlm`. This directory must contain the model config, processor/tokenizer files and complete weight shards. Keep its referenced files together. The pinned native server rejects a symlink that escapes its project root; copy the weight directory into this location rather than linking it to an external directory. Then start the two services in separate shells, both from CrossFly's root:

```bash
export GROUNDINGPI_ROOT="$PWD/deps/GroundingPI"
export PYTHONPATH="$PWD/server/src"
CUDA_VISIBLE_DEVICES=0 .venv-grounding/bin/python -m crossfly_policies.serve_groundingpi_native \
  --model weights/vlm --host 127.0.0.1 --port 8136 \
  --attn-implementation eager --max-new-tokens 256
```

```bash
export GROUNDINGPI_ROOT="$PWD/deps/GroundingPI"
export PYTHONPATH="$PWD/server/src"
.venv-grounding/bin/python -m crossfly_policies.serve_groundingpi_adapter
```

The adapter exposes `http://127.0.0.1:8137/predict` and checks its native upstream at port 8136. Do not use a 128-token native limit with the adapter's 256-token request budget.

Correction uses the ordinary server environment and the published depth-residual checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-server/bin/python -m crossfly_policies.correction.serve \
  --checkpoint /path/to/correction/checkpoint.pt --device cuda:0 --port 8138
curl --fail http://127.0.0.1:8137/health
curl --fail http://127.0.0.1:8138/health
```

Grounding returns a pixel bbox. Correction consumes RGB, bbox, depth crop, camera intrinsics and semantic target identity. Evaluator GT and scene state are not supplied to these models. For place it returns the raw depth-backprojected support point without a learned residual.
