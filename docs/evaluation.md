# Navigation evaluation

Complete the root [installation guide](../README.md), start the selected policy server and select the matching scene and evaluation annotations. Run the navigation episode command from `client/` with `--task nav`. The client executes metric relative action horizons; the MANIP token is a navigation stop signal.

Only RGB, language, semantic object names and the documented history contract enter the policy request. Scene positions, native robot poses and scores stay in the evaluator. The first MANIP token in each stage captures the actual native body pose before advancing the navigation stage.

Use `configs/campaign.example.json` for campaigns. Paths in campaign records resolve relative to the manifest. Episodes in the same scene share one simulator session. Outputs must stay inside the mounted client root. Choose one attempt per trajectory and keep seen/unseen splits separate.

`scripts/score.py` writes `relative_metrics.json`. `scripts/summarize.py` aggregates first-stage navigation SR, second-stage navigation SR, full navigation SR and conditional IRR_pick. The scheduled split size is the SR denominator; missing episodes count as failures. Use the same calibration, policy checkpoint, history contract and inference budget for comparisons.
