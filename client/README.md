# CrossFly navigation client

Follow the root [installation and navigation guide](../README.md). This package runs RGB-only, two-stage teleport navigation with the X500 robot and a compatible policy server. A MANIP token records a navigation stop and advances from the first route to the second route. The robot executes no downstream operation.

Scene download, robot and RGB-camera assets are configured through `.env`; see [asset layout](assets/README.md). Evaluation annotations and their ground-truth positions remain evaluator-only. The policy receives RGB history, instructions and semantic target names. The supplied split IDs are in `splits/navigation/`.

From `client/`, run the episode and campaign commands in the root README. Campaigns group episodes by scene and reset the robot, target visibility and navigation controller between trajectories. Infrastructure failures stop the campaign.

Score episodes with `scripts/score.py`, aggregate with `scripts/summarize.py`, and consult [navigation metrics](docs/metrics.md). Run `python -m unittest discover -s tests -v` and `python scripts/check_release.py` to validate the client.
