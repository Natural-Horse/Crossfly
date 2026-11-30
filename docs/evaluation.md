# Evaluation workflow

Run commands from the repository root unless a step says `client/`. Complete the [environment setup](../README.md) first. Navigation needs the VLA server; aerial manipulation additionally needs GroundingPI, correction and the container's cuRobo environment.

## 1. Verify the deployment

```bash
source .venv-client/bin/activate
python scripts/check_release.py
python -m unittest discover -s client/tests -v
source client/.env
source client/backend/ros1_env.sh
docker ps --filter name=isaac-sim-crossfly
```

On the inference host, activate `.venv-server`, run `python -m pip check`, and start the matching model server following the root README. Configure the actual server address or SSH forwarding before launching a client. GroundingPI uses a separate environment because its Transformers version differs.

## 2. Run one trajectory

Use the root README's navigation command first. Inspect `runtime/stage_status.json`, policy metadata, action arrays, RGB recording and `relative_metrics.json`. A model failure with complete metrics is a valid evaluated outcome. A startup or incomplete-result error must be fixed before counting the trajectory as a completed evaluation.

For full manipulation, use `--task aerialmanip`, the same SO100+X500 calibration, `--manipulation-approach calibrated_teleport`, grounding/correction endpoints and `--placement-threshold 0.75` as documented in the root README. Pick attachment uses the 3.5 cm TCP-to-mesh-center gate. Navigation is scored at the first MANIP snapshot, before arm/base approach.

## 3. Build and execute a campaign

Choose the appropriate IDs from `client/splits/`. Create a local copy of `client/configs/campaign.example.json` with one episode per selected ID. Resolve each ID to its external evaluation asset and supply the scene, source manifest, calibration, task and policy endpoint. Split ID files are selections; they are not episode manifests. Paths in the campaign resolve relative to the manifest file.

```bash
cd client
python scripts/run_campaign.py --manifest configs/campaign.local.json \
  --output results/campaign_001 --dry-run
python scripts/run_campaign.py --manifest configs/campaign.local.json \
  --output results/campaign_001
```

The runner groups episodes by scene and reuses one Isaac Sim session within each scene. It resets per-trajectory state, then stops the session when that scene is finished. Scored model failures continue to the next episode; infrastructure failures stop the campaign. Use a fresh output directory for a new run; existing attempts are not overwritten.

## 4. Score and summarize

From `client/`:

```bash
python scripts/score.py --episode results/episode_001 \
  --trajectory assets/evaluation/SCENE/TRAJECTORY/trajectory.json \
  --placement-threshold 0.75
python scripts/summarize.py \
  --episodes results/episode_001 results/episode_002 \
  --total 47 --output results/summary.json
```

Replace the episode list with the actual run directories. `--total` is the scheduled split size: use 47 only for a 47-trajectory evaluation. Missing later stages count as failure, and incomplete split results must be labelled partial. Report pick navigation, pick operation, place navigation, place operation and full-task SR over that same denominator. IRR_pick has its own conditional denominator; see [exact metric definitions](../client/docs/metrics.md).

Keep seen/unseen separate. Record the split, checkpoint, model config, inference steps, inference budget, history protocol, manipulation-service versions and placement threshold alongside the summary. Baseline comparisons must keep these evaluation settings fixed.

See [executed deployment validation](deployment_validation.md) for the scope of the fresh-install tests already performed.
