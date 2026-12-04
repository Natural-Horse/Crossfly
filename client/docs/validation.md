# Navigation validation

The navigation-only revision passed 20 host tests, including first-MANIP scoring, measured calibration, RGB history, task-object visibility and CLI rejection of unsupported tasks. OpenUSD tests ran with `usd-core`.

Isaac Sim 5.1 native checks used the real X500 articulation and verified relative-action acknowledgements, first-stop snapshots for both navigation stages and controller replacement. A separate native scene check loaded the original robot and RGB sensor rig, ran physics, reset the same scene and verified the new initial native pose and unchanged target transform. These checks used a small scene fixture.

A complete real-checkpoint episode in a reconstructed scene was not rerun for this revision. Model accuracy and benchmark SR are not established by these tests.
