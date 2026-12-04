# Basic fine-tuning with upstream starVLA

Use the public [starVLA framework](https://github.com/starVLA/starVLA) for ordinary baseline fine-tuning. This guide describes training on an already available dataset. CrossFly's released `server/` is inference-only: it does not contain `starVLA.training` or a training dataloader. Run training in a separate upstream checkout and environment, not in `.venv-server`.

## 1. Install the training environment

```bash
git clone https://github.com/starVLA/starVLA.git starVLA-training
cd starVLA-training
python3.11 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
git rev-parse HEAD  # save this revision with the experiment
```

Follow that revision's installation instructions for PyTorch/CUDA and any attention dependencies. Keep its training dependencies separate from CrossFly's pinned inference environment. Upstream examples and configuration names can change between revisions; select a matching example from its README before editing a local training YAML.

## 2. Configure the baseline

Start from the upstream example for QwenOFT, QwenPI, QwenFAST or QwenGR00T and its supported dataset format. Set the base VLM, existing dataset location, output directory, batch size, learning rate and training steps. To initialize from an existing checkpoint, use the trainer's `pretrained_checkpoint` option where supported by your upstream revision. Loading weights for fine-tuning and resuming optimizer/scheduler state are different operations; use the revision's documented resume option for the latter.

For CrossFly, the trained model and inference server must agree on all of the following:

- Image order and count. The provided segment-history example uses `[init_frame, history_frame, current_frame]`.
- Full instruction, current subtask, catch/place names and holding-state prompt formatting.
- Route/MANIP token vocabulary and the architecture's action representation.
- Action dimension, horizon, coordinate convention and normalization statistics.

The tested CrossFly QwenOFT server expects `action_route_format: route_subtask` and `action_supervision: direct_l1`. A generic tabletop training example does not implement this CrossFly route protocol automatically. A CrossFly-specific run needs a compatible existing training dataset and training-side adapter; these are not included in this inference/evaluation release. Do not use evaluator `trajectory.json` files or split ID lists as if they were ready-to-train samples.

## 3. Launch standard training

For an upstream revision exposing `starVLA/training/train_starvla.py`, the usual command structure is:

```bash
# Run inside the upstream training checkout.
# training.local.yaml must be a complete config for that revision and dataset.
accelerate launch --num_processes 1 \
  starVLA/training/train_starvla.py \
  --config_yaml training.local.yaml
```

For multi-GPU training, use the upstream Accelerate/DeepSpeed configuration and change the process count to the number of GPUs. This is an upstream command template, not a bundled CrossFly training script. Start with a short run to check sample loading, image order, action shape and loss before scheduling the full run. Save the checkpoint, complete config, base-model/tokenizer identifiers and action normalization file together.

## 4. Evaluate the checkpoint in CrossFly

Return to the CrossFly inference environment. Export the model configuration using `server/scripts/export_inference_config.py`, then point the matching server YAML to the checkpoint, inference config, base VLM and normalization file, as shown in the [root README](../README.md#server).

Run a real-image request with `server/scripts/query_baseline.py`, then a navigation episode. After checking action shape/frame convention and recorded output, run the frozen evaluation split with the [evaluation workflow](evaluation.md). Use the same robot, camera calibration, history, inference budget and navigation metrics when comparing models.

