from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmark_common.io import write_json_atomic
from benchmark_common.schema import ResolvedScene

from benchmark_eval.catalog import EvalTrajectory, group_by_scene
from benchmark_eval.job import EvalSelection


@dataclass(frozen=True)
class SceneGroup:
    scene: ResolvedScene
    trajectories: tuple[EvalTrajectory, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    run_id: str
    selection: EvalSelection
    groups: tuple[SceneGroup, ...]


def build_execution_plan(selected: list[EvalTrajectory], selection: EvalSelection) -> ExecutionPlan:
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    return ExecutionPlan(
        run_id=run_id,
        selection=selection,
        groups=tuple(SceneGroup(scene=scene, trajectories=tuple(items)) for scene, items in group_by_scene(selected)),
    )


def execution_plan_dict(plan: ExecutionPlan) -> dict[str, Any]:
    return {
        "schema_version": "benchmark.eval.plan.v1",
        "run_id": plan.run_id,
        "selection": {
            "dimension": plan.selection.dimension,
            "target": plan.selection.target,
        },
        "groups": [
            {
                "scene": {
                    "name": group.trajectories[0].bundle.manifest.scene.name,
                    "variant": group.trajectories[0].bundle.manifest.scene.variant,
                    "usda": str(getattr(group.scene, "usda")),
                    "ply": str(getattr(group.scene, "ply")),
                },
                "trajectory_ids": [item.record.trajectory_id for item in group.trajectories],
                "evaluation_ids": [item.evaluation_id for item in group.trajectories],
            }
            for group in plan.groups
        ],
    }


def write_execution_plan(plan: ExecutionPlan, path: Path) -> None:
    write_json_atomic(path, execution_plan_dict(plan))
