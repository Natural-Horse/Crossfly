from __future__ import annotations

from dataclasses import dataclass
import copy
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from benchmark_common.io import load_yaml
from benchmark_common.schema import DIFFICULTIES, TRAJECTORY_TYPES


@dataclass(frozen=True)
class EvalSelection:
    dimension: Literal["difficulty", "trajectory_type"]
    target: str


@dataclass(frozen=True)
class EvalJob:
    input_roots: tuple[Path, ...]
    selection: EvalSelection
    exclude_bundle_globs: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalRuntime:
    python: Path
    scene_catalog_root: Path
    results_root: Path
    raw: dict[str, Any]


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return value


def _resolve(base: Path, value: Any, field: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{field} must be a non-empty path")
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def validate_selection(selection: EvalSelection) -> None:
    if selection.dimension == "difficulty":
        allowed = (*DIFFICULTIES, "all")
    elif selection.dimension == "trajectory_type":
        allowed = (*TRAJECTORY_TYPES, "all")
    else:
        raise ValueError("evaluation.dimension must be difficulty or trajectory_type")
    if selection.target not in allowed:
        raise ValueError(
            f"invalid target {selection.target!r} for {selection.dimension}; "
            f"expected one of {', '.join(allowed)}"
        )


def load_eval_job(path: Path) -> EvalJob:
    path = path.resolve()
    data = load_yaml(path)
    allowed = {"input_roots", "evaluation", "exclude_bundle_globs", "eval_options"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unsupported eval job fields: {', '.join(sorted(unknown))}")
    roots = data.get("input_roots")
    if not isinstance(roots, list) or not roots:
        raise ValueError("input_roots must be a non-empty list")
    exclude_bundle_globs = data.get("exclude_bundle_globs", [])
    if not isinstance(exclude_bundle_globs, list) or any(
        not isinstance(value, str) or not value.strip() for value in exclude_bundle_globs
    ):
        raise ValueError("exclude_bundle_globs must be a list of non-empty strings")
    evaluation = _mapping(data.get("evaluation"), "evaluation")
    unknown_evaluation = set(evaluation) - {"dimension", "target"}
    if unknown_evaluation:
        raise ValueError(
            f"unsupported evaluation fields: {', '.join(sorted(unknown_evaluation))}"
        )
    selection = EvalSelection(
        dimension=str(evaluation.get("dimension", "")),  # type: ignore[arg-type]
        target=str(evaluation.get("target", "")),
    )
    validate_selection(selection)
    return EvalJob(
        input_roots=tuple(_resolve(path.parent, value, "input_roots") for value in roots),
        selection=selection,
        exclude_bundle_globs=tuple(value.strip() for value in exclude_bundle_globs),
    )


def load_eval_runtime(path: Path) -> EvalRuntime:
    path = path.resolve()
    raw = copy.deepcopy(load_yaml(path))
    forbidden = {"scene", "scene_name", "scene_variant", "input_roots", "evaluation"} & set(raw)
    if forbidden:
        raise ValueError(
            f"runtime contains job/data-owned fields: {', '.join(sorted(forbidden))}"
        )
    base = path.parent
    tunnel = raw.get("tunnel")
    if isinstance(tunnel, dict) and tunnel.get("ssh_config"):
        tunnel["ssh_config"] = str(_resolve(base, tunnel["ssh_config"], "tunnel.ssh_config"))
    python_value = os.environ.get("BENCHMARK_PYTHON") or raw.get("python")
    if isinstance(python_value, str) and Path(python_value).parent == Path("."):
        executable = shutil.which(python_value)
        if executable is None:
            raise FileNotFoundError(f"runtime python executable was not found: {python_value}")
        python_value = executable
    python = _resolve(base, python_value, "python")
    if not python.is_file():
        raise FileNotFoundError(f"runtime python does not exist: {python}")
    if isinstance(tunnel, dict) and tunnel.get("enabled", True) and tunnel.get("ssh_config"):
        ssh_config = Path(str(tunnel["ssh_config"]))
        if not ssh_config.is_file():
            raise FileNotFoundError(f"tunnel ssh_config does not exist: {ssh_config}")
    return EvalRuntime(
        python=python,
        scene_catalog_root=_resolve(
            base, raw.get("scene_catalog_root"), "scene_catalog_root"
        ),
        results_root=_resolve(base, raw.get("results_root"), "results_root"),
        raw=raw,
    )
