# CrossFly planner runtime dependency

This directory contains the Apache-2.0 cuRobo v2 runtime snapshot used by the SO100+X500 evaluator, with its existing generic runtime fixes. The identifier `0.0.0+archive.20260929.5c3a13e` is an archive version label, not an upstream checkout command. Upstream: https://github.com/NVlabs/curobo .

Only runtime sources and generic configurations are included. Upstream demos, example robot meshes, tests and generated caches are omitted. CrossFly supplies its SO100+X500 URDF separately. Existing fixes are already applied; do not reapply client/backend/*.patch. Preserve NVIDIA copyright notices, LICENSE and LICENSE_ASSETS.
