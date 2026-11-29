from __future__ import annotations

import csv
import copy
import importlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from benchmark_eval.client.success_criteria import evaluate_interaction_readiness
from benchmark_eval.manipulation import validate_manipulation_mode

if TYPE_CHECKING:
    from benchmark_eval.job import EvalSelection


Position = tuple[float, float, float]
MetricFn = Callable[[dict[str, Any]], float | int | None]
METRIC_REGISTRY: dict[str, MetricFn] = {}


def register_metric(name: str) -> Callable[[MetricFn], MetricFn]:
    metric_name = str(name).strip().lower()
    if not metric_name:
        raise ValueError("metric name must not be empty")

    def decorator(func: MetricFn) -> MetricFn:
        METRIC_REGISTRY[metric_name] = func
        return func

    return decorator


def as_bool(value: Any, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def as_position(value: Any) -> Position | None:
    if value is None:
        return None
    if isinstance(value, dict):
        if "position" in value:
            return as_position(value["position"])
        if "pose" in value:
            return as_position(value["pose"])
        if all(key in value for key in ("x", "y", "z")):
            return (float(value["x"]), float(value["y"]), float(value["z"]))
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").replace(" ", ",").split(",") if part.strip()]
        if len(parts) >= 3:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
    return None


def as_positions(value: Any) -> list[Position]:
    if value in (None, ""):
        return []
    if isinstance(value, dict):
        for key in ("path", "positions", "trajectory", "poses", "trace"):
            if key in value:
                return as_positions(value[key])
        pos = as_position(value)
        return [pos] if pos else []
    if isinstance(value, (list, tuple)):
        positions = []
        for item in value:
            pos = as_position(item)
            if pos is not None:
                positions.append(pos)
        return positions
    return []


def as_pose_samples(value: Any) -> list[dict[str, Any]]:
    """Parse recorded pose samples while tolerating older position-only data."""
    if value in (None, ""):
        return []
    if isinstance(value, dict):
        for key in ("pose_path", "path_trace", "trace", "path", "poses"):
            if key in value:
                return as_pose_samples(value[key])
        position = as_position(value)
        if position is None:
            return []
        yaw = value.get("yaw_rad", value.get("yaw", value.get("current_yaw_rad")))
        return [
            {
                "position": position,
                "yaw_rad": None if yaw in (None, "") else float(yaw),
                "phase": value.get("phase"),
            }
        ]
    if isinstance(value, (list, tuple)):
        samples: list[dict[str, Any]] = []
        for item in value:
            if isinstance(item, dict):
                position = as_position(item)
                if position is None:
                    continue
                yaw = item.get("yaw_rad", item.get("yaw", item.get("current_yaw_rad")))
                samples.append(
                    {
                        "position": position,
                        "yaw_rad": None if yaw in (None, "") else float(yaw),
                        "phase": item.get("phase"),
                    }
                )
            else:
                position = as_position(item)
                if position is not None:
                    samples.append({"position": position, "yaw_rad": None, "phase": None})
        return samples
    return []


def distance(a: Position, b: Position) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def path_length(path: list[Position]) -> float:
    if len(path) < 2:
        return 0.0
    return sum(distance(path[index - 1], path[index]) for index in range(1, len(path)))


def downsample_path(path: list[Position], max_points: int) -> list[Position]:
    if max_points <= 0 or len(path) <= max_points:
        return path
    if max_points == 1:
        return [path[-1]]
    last = len(path) - 1
    indices = sorted({round(index * last / (max_points - 1)) for index in range(max_points)})
    return [path[int(index)] for index in indices]


def dtw_distance(path: list[Position], reference_path: list[Position]) -> float | None:
    if not path or not reference_path:
        return None
    previous = [math.inf] * (len(reference_path) + 1)
    previous[0] = 0.0
    for point in path:
        current = [math.inf] * (len(reference_path) + 1)
        for ref_index, ref_point in enumerate(reference_path, start=1):
            cost = distance(point, ref_point)
            current[ref_index] = cost + min(current[ref_index - 1], previous[ref_index], previous[ref_index - 1])
        previous = current
    return previous[-1] / max(len(path) + len(reference_path), 1)


def raw_dtw_distance(path: list[Position], reference_path: list[Position]) -> float | None:
    """Return the accumulated DTW cost used by the standard nDTW formula."""
    if not path or not reference_path:
        return None
    previous = [math.inf] * (len(reference_path) + 1)
    previous[0] = 0.0
    for point in path:
        current = [math.inf] * (len(reference_path) + 1)
        for ref_index, ref_point in enumerate(reference_path, start=1):
            cost = distance(point, ref_point)
            current[ref_index] = cost + min(
                current[ref_index - 1], previous[ref_index], previous[ref_index - 1]
            )
        previous = current
    return float(previous[-1])


def wrap_to_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def load_json_or_jsonl(path: Path) -> dict[str, Any]:
    if path.suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return {"path": rows, "source_file": str(path)}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data.setdefault("source_file", str(path))
        return data
    if isinstance(data, list):
        return {"path": data, "source_file": str(path)}
    raise ValueError(f"unsupported result JSON root: {path}")


def first_existing_result(metrics_cfg: dict[str, Any], results_dir: Path) -> tuple[dict[str, Any], str | None]:
    # A batch run owns one result directory. Do not fall back to paths embedded
    # in an old YAML, otherwise a previous trajectory can produce a false SR.
    candidates = [
        results_dir / "policy_result.json",
        results_dir / "trajectory_result.json",
        results_dir / "trajectory_trace.jsonl",
        results_dir / "pose_trace.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return load_json_or_jsonl(path), str(path)
    return {}, None


def _result_stage_success(result: dict[str, Any], *keys: str) -> bool | None:
    """Read a stage result while accepting names used by older clients."""
    stage_success = result.get("stage_success")
    for key in keys:
        if key in result and result.get(key) not in (None, ""):
            return as_bool(result.get(key))
        if isinstance(stage_success, dict) and key in stage_success:
            value = stage_success.get(key)
            if isinstance(value, dict):
                value = value.get("success")
            if value not in (None, ""):
                return as_bool(value)
    return None


def _task_success_config(metrics_cfg: dict[str, Any]) -> dict[str, Any]:
    config = metrics_cfg.get("task_success", {})
    return config if isinstance(config, dict) else {}


def _place_stop_status(
    result: dict[str, Any], target: Position | None, place_cfg: dict[str, Any]
) -> tuple[bool, float | None]:
    """Check the position and facing direction at a completed place token.

    The client writes the result immediately after accepting the place gate.
    The last result pose is therefore the token pose; no navigation history is
    used to turn a later failed manipulation into a successful stop.
    """
    if result.get("reason") != "place_completed" or target is None:
        return False, None
    position = as_position(result.get("final_position"))
    if position is None:
        return False, None
    distance_limit = float(place_cfg.get("xy_threshold_m", place_cfg.get("distance_threshold_m", 0.5)))
    use_3d = as_bool(place_cfg.get("use_3d_distance"), True)
    delta = [target[index] - position[index] for index in range(3)]
    horizontal = math.hypot(delta[0], delta[1])
    measured_distance = math.sqrt(sum(value * value for value in delta)) if use_3d else horizontal
    z_min = place_cfg.get("z_offset_min_m")
    z_max = place_cfg.get("z_offset_max_m")
    z_offset = position[2] - target[2]
    height_ok = (z_min is None and z_max is None) or (
        z_min is not None and z_max is not None and float(z_min) <= z_offset <= float(z_max)
    )
    if measured_distance > distance_limit or not height_ok:
        return False, None
    criteria = result.get("success_criteria") or {}
    yaw = criteria.get("current_yaw_rad") if isinstance(criteria, dict) else None
    if yaw in (None, ""):
        samples = as_pose_samples(result.get("pose_path"))
        yaw = samples[-1].get("yaw_rad") if samples else None
    if yaw in (None, ""):
        return True, None
    desired_yaw = float(yaw) if horizontal <= 1e-6 else math.atan2(delta[1], delta[0])
    return True, abs(wrap_to_pi(float(yaw) - desired_yaw))


def _pick_stop_status(
    result: dict[str, Any], target: Position | None, pick_cfg: dict[str, Any]
) -> tuple[bool, float | None, str | None]:
    """Check the pose paired with an accepted grasp manipulation token."""
    completion = result.get("stage_completion") or {}
    if not isinstance(completion, dict) or not as_bool(completion.get("grasp_operation_completed")):
        return False, None, None
    token_pose = result.get("pick_manipulation_pose")
    if token_pose is not None:
        gate = evaluate_interaction_readiness(
            [token_pose],
            target_position=target,
            distance_threshold_m=float(pick_cfg.get("xy_threshold_m", pick_cfg.get("distance_threshold_m", 0.5))),
            yaw_threshold_rad=float(pick_cfg.get("yaw_threshold_rad", math.pi / 4.0)),
            expected_phase="pick",
            use_3d_distance=as_bool(pick_cfg.get("use_3d_distance"), True),
            z_offset_min_m=pick_cfg.get("z_offset_min_m"),
            z_offset_max_m=pick_cfg.get("z_offset_max_m"),
        )
        return gate.success, gate.best_yaw_error_rad if gate.success else None, "token_pose"
    # Older QwenFast results prove the gate passed, but odometry could update
    # this sample while the visibility command was still in flight.
    if result.get("policy_protocol") != "qwenfast":
        return False, None, None
    criteria = result.get("success_criteria") or {}
    grasp = criteria.get("grasp") if isinstance(criteria, dict) else None
    if (
        not isinstance(grasp, dict)
        or not as_bool(grasp.get("success"))
        or grasp.get("matched_sample_count") != 1
    ):
        return False, None, None
    return True, None, "legacy_gate_unverified"


def load_plugins(names: list[str]) -> None:
    for name in names:
        if name:
            importlib.import_module(name)


def build_metric_state(config: dict[str, Any], results_dir: Path, returncode: int) -> dict[str, Any]:
    metrics_cfg = dict(config.get("metrics", {}))
    result, source_file = first_existing_result(metrics_cfg, results_dir)
    manipulation = result.get("manipulation", {})
    if not isinstance(manipulation, dict):
        raise ValueError("result.manipulation must be a mapping")
    manipulation_mode = validate_manipulation_mode(
        config.get("manipulation_mode", manipulation.get("mode", "none"))
    )
    trajectory_cfg = config.get("trajectory", {})
    if not isinstance(trajectory_cfg, dict):
        trajectory_cfg = {}
    goal = as_position(result.get("goal_position")) or as_position(result.get("goal")) or as_position(metrics_cfg.get("goal_position"))
    start = as_position(result.get("start_position")) or as_position(result.get("start")) or as_position(metrics_cfg.get("start_position"))
    path = as_positions(result.get("path")) or as_positions(result.get("trajectory")) or as_positions(result.get("poses"))
    pose_samples = as_pose_samples(result.get("pose_path") or result.get("path_trace") or result.get("trajectory_trace"))
    if not path and pose_samples:
        path = [sample["position"] for sample in pose_samples]
    final = as_position(result.get("final_position")) or as_position(result.get("final")) or (path[-1] if path else None)
    reference_path = as_positions(metrics_cfg.get("reference_path"))
    shortest = result.get("shortest_path_length_m", result.get("shortest_path_length"))
    if shortest in (None, ""):
        shortest = path_length(reference_path) if len(reference_path) >= 2 else None
    if shortest in (None, "") and start and goal:
        shortest = distance(start, goal)
    actual_path_length = result.get("path_length_m", result.get("path_length"))
    if actual_path_length in (None, ""):
        actual_path_length = path_length(path) if len(path) >= 2 else None
    readiness_cfg = metrics_cfg.get("interaction_readiness", {})
    if not isinstance(readiness_cfg, dict):
        readiness_cfg = {}
    pick_position = (
        as_position(readiness_cfg.get("pick_position"))
        or as_position(trajectory_cfg.get("grasp_object_position"))
        or as_position(metrics_cfg.get("grasp_object_position"))
    )
    place_position = (
        as_position(readiness_cfg.get("place_position"))
        or as_position(trajectory_cfg.get("place_target_position"))
        or as_position(metrics_cfg.get("place_target_position"))
    )
    task_success_cfg = _task_success_config(metrics_cfg)
    success_pick_position = (
        as_position(task_success_cfg.get("pick_position"))
        or as_position(task_success_cfg.get("grasp_object_position"))
        or as_position(trajectory_cfg.get("grasp_object_position"))
        or as_position(metrics_cfg.get("grasp_object_position"))
    )
    success_place_position = (
        as_position(task_success_cfg.get("place_position"))
        or as_position(task_success_cfg.get("place_target_position"))
        or as_position(trajectory_cfg.get("place_target_position"))
        or as_position(metrics_cfg.get("place_target_position"))
    )
    threshold = float(metrics_cfg.get("success_threshold_m", result.get("success_threshold_m", 0.4)))
    ne = result.get("navigation_error_m", result.get("navigation_error"))
    if ne in (None, "") and final and goal:
        ne = distance(final, goal)
    interaction_distance = float(
        task_success_cfg.get("xy_threshold_m", task_success_cfg.get("distance_threshold_m", 0.5))
    )
    interaction_yaw = float(task_success_cfg.get("yaw_threshold_rad", math.pi / 4.0))
    interaction_use_3d = as_bool(task_success_cfg.get("use_3d_distance"), True)
    task_z_min = task_success_cfg.get("z_offset_min_m")
    task_z_max = task_success_cfg.get("z_offset_max_m")
    pick_result = evaluate_interaction_readiness(
        pose_samples,
        target_position=success_pick_position,
        distance_threshold_m=interaction_distance,
        yaw_threshold_rad=interaction_yaw,
        expected_phase="pick",
        use_3d_distance=interaction_use_3d,
        z_offset_min_m=task_z_min,
        z_offset_max_m=task_z_max,
    )
    place_result = evaluate_interaction_readiness(
        pose_samples,
        target_position=success_place_position,
        distance_threshold_m=interaction_distance,
        yaw_threshold_rad=interaction_yaw,
        expected_phase="place",
        use_3d_distance=interaction_use_3d,
        z_offset_min_m=task_z_min,
        z_offset_max_m=task_z_max,
    )
    grasp_success = _result_stage_success(result, "grasp_success", "pick_success")
    if grasp_success is None and pick_result.available:
        grasp_success = pick_result.success
    place_success = _result_stage_success(result, "place_success", "put_success")
    if place_success is None and place_result.available:
        place_success = place_result.success
    task_success = None
    if grasp_success is not None and place_success is not None:
        task_success = bool(grasp_success and place_success)
    place_stop_in_range, place_stop_yaw_error = _place_stop_status(result, place_position, readiness_cfg)
    pick_stop_in_range, pick_stop_yaw_error, pick_stop_pose_source = _pick_stop_status(
        result, pick_position, readiness_cfg
    )
    oracle_success = result.get("oracle_success", result.get("osr"))
    if oracle_success in (None, "") and path and goal:
        oracle_success = min(distance(pos, goal) for pos in path) <= threshold
    max_similarity_points = int(metrics_cfg.get("similarity_max_points", 500))
    sampled_path = downsample_path(path, max_similarity_points)
    sampled_reference_path = downsample_path(reference_path, max_similarity_points)
    reference_path_length = path_length(reference_path) if len(reference_path) >= 2 else None
    raw_dtw = raw_dtw_distance(sampled_path, sampled_reference_path)
    dtw = dtw_distance(sampled_path, sampled_reference_path)
    similarity_scale = metrics_cfg.get("similarity_scale_m")
    if similarity_scale in (None, ""):
        similarity_scale = reference_path_length or (distance(start, goal) if start and goal else 1.0)
    result_valid = bool(source_file) and not (result.get("mode") == "noop" and not as_bool(metrics_cfg.get("allow_synthetic", False)))
    evaluation_mode = str(trajectory_cfg.get("evaluation_mode", "full_task"))
    if evaluation_mode not in {"full_task", "navigation_only", "grasp_segment", "place_segment"}:
        raise ValueError(f"unsupported evaluation_mode {evaluation_mode!r}")
    if evaluation_mode == "grasp_segment":
        task_success = bool(grasp_success and result.get("stage_completion", {}).get("grasp_operation_completed"))
    elif evaluation_mode == "place_segment":
        completion = result.get("stage_completion", {})
        task_success = bool(place_success and completion.get("place_operation_completed")
                            and completion.get("place_target_recognized"))
    if manipulation_mode != "none":
        # Physical placement accuracy has no agreed criterion yet. Preserve
        # explicit execution failure, without converting a navigation gate or
        # a completed release into a successful physical placement.
        grasp_success = result.get("grasp_success")
        place_success = result.get("place_success")
        task_success = (
            False if returncode != 0 or grasp_success is False or result.get("success") is False
            else result.get("task_success")
        )
    navigation_success = None
    if evaluation_mode == "navigation_only":
        # Navigation-only success is intentionally independent of grasp/place
        # fields.  A missing error is not success, even if an old client wrote
        # a top-level ``success`` flag.
        navigation_success = bool(
            result_valid
            and returncode == 0
            and ne not in (None, "")
            and float(ne) <= threshold
        )
    irr_distance = float(readiness_cfg.get("xy_threshold_m", readiness_cfg.get("distance_threshold_m", 0.6)))
    irr_yaw = float(readiness_cfg.get("yaw_threshold_rad", math.radians(30.0)))
    irr_yaw_threshold = float(readiness_cfg.get("irr_yaw_threshold_rad", math.pi / 4.0))
    if not math.isfinite(irr_yaw_threshold) or not 0.0 <= irr_yaw_threshold <= math.pi:
        raise ValueError("metrics.interaction_readiness.irr_yaw_threshold_rad must be in [0, pi]")
    use_3d_distance = as_bool(readiness_cfg.get("use_3d_distance"), True)
    readiness_z_min = readiness_cfg.get("z_offset_min_m")
    readiness_z_max = readiness_cfg.get("z_offset_max_m")
    ndtw_scale = float(metrics_cfg.get("ndtw_distance_scale_m", threshold))
    return {
        "config": config,
        "metrics_cfg": metrics_cfg,
        "evaluation_mode": evaluation_mode,
        "manipulation_mode": manipulation_mode,
        "robot_kind": config.get("robot_kind", "x500_so100"),
        # Expose raw operation responses, including final-object and target
        # coordinates, to registered metric plugins without inventing a score.
        "manipulation": copy.deepcopy(manipulation),
        "task_completed": result.get("task_completed"),
        "result": result,
        "result_source_file": source_file,
        "result_valid": result_valid,
        "sr_excluded": as_bool(result.get("sr_excluded"), False),
        "failure_reason": result.get("reason"),
        "failure_details": result.get("failure_details"),
        "returncode": returncode,
        "start_position": start,
        "goal_position": goal,
        "final_position": final,
        "path": path,
        "pose_samples": pose_samples,
        "reference_path": reference_path,
        "reference_path_length_m": reference_path_length,
        "dtw_distance_m": dtw,
        "raw_dtw_distance_m": raw_dtw,
        "ndtw_distance_scale_m": max(ndtw_scale, 1e-9),
        "similarity_scale_m": max(float(similarity_scale or 1.0), 1e-9),
        "success_threshold_m": threshold,
        "navigation_error_m": None if ne in (None, "") else float(ne),
        "shortest_path_length_m": None if shortest in (None, "") else float(shortest),
        "path_length_m": None if actual_path_length in (None, "") else float(actual_path_length),
        "grasp_success": grasp_success,
        "place_success": place_success,
        "task_success": task_success,
        "pick_stop_in_range": pick_stop_in_range,
        "pick_stop_yaw_error_rad": pick_stop_yaw_error,
        "pick_stop_pose_source": pick_stop_pose_source,
        "place_stop_in_range": place_stop_in_range,
        "place_stop_yaw_error_rad": place_stop_yaw_error,
        "navigation_success": navigation_success,
        "oracle_success": None if oracle_success in (None, "") else as_bool(oracle_success),
        "task_success_criteria": {
            "distance_threshold_m": max(interaction_distance, 0.0),
            "yaw_threshold_rad": max(interaction_yaw, 0.0),
            "use_3d_distance": interaction_use_3d,
            "z_offset_min_m": task_z_min,
            "z_offset_max_m": task_z_max,
            "grasp": pick_result.as_dict(),
            "place": place_result.as_dict(),
        },
        "interaction_readiness": {
            "enabled": as_bool(readiness_cfg.get("enabled"), True),
            "distance_threshold_m": max(irr_distance, 0.0),
            "yaw_threshold_rad": max(irr_yaw, 0.0),
            "use_3d_distance": use_3d_distance,
            "irr_yaw_threshold_rad": irr_yaw_threshold,
            "z_offset_min_m": readiness_z_min,
            "z_offset_max_m": readiness_z_max,
            "pick_position": pick_position,
            "place_position": place_position,
        },
    }


@register_metric("sr")
def metric_sr(state: dict[str, Any]) -> float | None:
    # SR is the full interaction task metric.  Navigation-only trajectories
    # deliberately do not expose an object-task success value.
    if state.get("evaluation_mode") == "navigation_only" and state.get("manipulation_mode", "none") == "none":
        return None
    if not state.get("result_valid"):
        return 0.0
    if state.get("returncode", 0) != 0:
        return 0.0
    if state.get("manipulation_mode", "none") != "none":
        if state.get("grasp_success") is False or state.get("task_success") is False:
            return 0.0
        return None
    if state.get("evaluation_mode") in {"full_task", "place_segment"}:
        return 1.0 if state.get("place_stop_in_range") else 0.0
    success = state.get("task_success")
    if success is None:
        return 0.0
    return 1.0 if success else 0.0


@register_metric("ne")
def metric_ne(state: dict[str, Any]) -> float | None:
    return state.get("navigation_error_m")


@register_metric("osr")
def metric_osr(state: dict[str, Any]) -> float | None:
    if not state.get("result_valid"):
        return 0.0
    if state.get("returncode", 0) != 0:
        return 0.0
    if state.get("evaluation_mode") == "navigation_only":
        navigation_success = state.get("navigation_success")
        return 0.0 if navigation_success is None else (1.0 if navigation_success else 0.0)
    oracle_success = state.get("oracle_success")
    if oracle_success is None:
        return metric_sr(state)
    return 1.0 if oracle_success else 0.0


@register_metric("spl")
def metric_spl(state: dict[str, Any]) -> float | None:
    if state.get("evaluation_mode") == "navigation_only":
        sr = state.get("navigation_success")
        if sr is None:
            sr = 0.0
    else:
        sr = metric_sr(state)
    shortest = state.get("shortest_path_length_m")
    actual = state.get("path_length_m")
    if sr is None or shortest is None:
        return None
    if actual is None:
        return None
    denom = max(float(shortest), float(actual), 1e-9)
    return float(sr) * float(shortest) / denom


@register_metric("dtw_distance")
def metric_dtw_distance(state: dict[str, Any]) -> float | None:
    return state.get("dtw_distance_m")


@register_metric("path_similarity")
def metric_path_similarity(state: dict[str, Any]) -> float | None:
    dtw = state.get("dtw_distance_m")
    if dtw is None:
        return None
    scale = float(state.get("similarity_scale_m") or 1.0)
    return 1.0 / (1.0 + float(dtw) / max(scale, 1e-9))


@register_metric("similarity")
def metric_similarity(state: dict[str, Any]) -> float | None:
    return metric_path_similarity(state)


@register_metric("ndtw")
def metric_ndtw(state: dict[str, Any]) -> float | None:
    """Normalized Dynamic Time Warping, in [0, 1], higher is better."""
    raw = state.get("raw_dtw_distance_m")
    reference_path = state.get("reference_path") or []
    scale = float(state.get("ndtw_distance_scale_m") or 1.0)
    if raw is None or not reference_path:
        return None
    denominator = max(scale * len(reference_path), 1e-9)
    return float(math.exp(-float(raw) / denominator))


@register_metric("irr_pick")
def metric_irr_pick(state: dict[str, Any]) -> float | None:
    # Only successful grasp stops enter the denominator. No successful stops
    # gives an undefined ratio rather than a misleading zero.
    if not state.get("result_valid") or not state.get("pick_stop_in_range"):
        return None
    if state.get("pick_stop_pose_source") != "token_pose":
        return None
    yaw_error = state.get("pick_stop_yaw_error_rad")
    if yaw_error is None:
        return 0.0
    cfg = state.get("interaction_readiness", {})
    if not cfg.get("enabled", True):
        return None
    return 1.0 if yaw_error <= float(cfg.get("irr_yaw_threshold_rad", math.pi / 4.0)) else 0.0


def evaluate_metrics(config: dict[str, Any], results_dir: Path, *, returncode: int = 0) -> dict[str, Any]:
    metrics_cfg = dict(config.get("metrics", {}))
    if not as_bool(metrics_cfg.get("enabled", True), True):
        return {}
    load_plugins([str(item) for item in metrics_cfg.get("plugins", [])])
    state = build_metric_state(config, results_dir, returncode)
    names = [str(item).strip().lower() for item in metrics_cfg.get("names", ["sr", "ne", "osr", "spl", "ndtw", "irr_pick"])]
    names = [name for name in names if name != "irr_place"]
    if state.get("evaluation_mode") == "navigation_only" and state.get("manipulation_mode", "none") == "none":
        names = [name for name in names if name in {"ne", "osr", "spl", "ndtw"}]
    elif state.get("evaluation_mode") == "place_segment":
        names = [name for name in names if name != "irr_pick"]
    values: dict[str, float | int | None] = {}
    for name in names:
        func = METRIC_REGISTRY.get(name)
        if func is None:
            raise KeyError(f"metric is not registered: {name}")
        values[name] = func(state)
    trajectory = config.get("trajectory", {})
    scene = {
        "name": trajectory.get("scene_name", ""),
        "variant": trajectory.get("scene_variant", ""),
    }
    evaluation_mode = str(state.get("evaluation_mode", "full_task"))
    physical_mode = state.get("manipulation_mode", "none") != "none"
    details = {
        "success_threshold_m": state.get("success_threshold_m"),
        "evaluation_mode": evaluation_mode,
        "manipulation_mode": state.get("manipulation_mode"),
        "robot_kind": state.get("robot_kind"),
        "manipulation": state.get("manipulation"),
        "task_completed": state.get("task_completed"),
        "grasp_success": state.get("grasp_success") if physical_mode or evaluation_mode not in {"navigation_only", "place_segment"} else None,
        "place_success": state.get("place_success") if physical_mode or evaluation_mode not in {"navigation_only", "grasp_segment"} else None,
        "task_success": state.get("task_success") if physical_mode or evaluation_mode != "navigation_only" else None,
        "pick_stop_in_range": state.get("pick_stop_in_range") if evaluation_mode not in {"navigation_only", "place_segment"} else None,
        "pick_stop_yaw_error_rad": state.get("pick_stop_yaw_error_rad") if evaluation_mode not in {"navigation_only", "place_segment"} else None,
        "pick_stop_pose_source": state.get("pick_stop_pose_source") if evaluation_mode not in {"navigation_only", "place_segment"} else None,
        "place_stop_in_range": state.get("place_stop_in_range") if evaluation_mode != "navigation_only" else None,
        "place_stop_yaw_error_rad": state.get("place_stop_yaw_error_rad") if evaluation_mode != "navigation_only" else None,
        "task_success_criteria": state.get("task_success_criteria") if evaluation_mode != "navigation_only" else None,
        "navigation_error_m": state.get("navigation_error_m"),
        "path_length_m": state.get("path_length_m"),
        "shortest_path_length_m": state.get("shortest_path_length_m"),
        "reference_path_length_m": state.get("reference_path_length_m"),
        "dtw_distance_m": state.get("dtw_distance_m"),
        "raw_dtw_distance_m": state.get("raw_dtw_distance_m"),
        "ndtw_distance_scale_m": state.get("ndtw_distance_scale_m"),
        "interaction_readiness": state.get("interaction_readiness") if evaluation_mode != "navigation_only" else None,
        "similarity_scale_m": state.get("similarity_scale_m"),
        "result_source_file": state.get("result_source_file"),
        "result_valid": state.get("result_valid"),
        "sr_excluded": state.get("sr_excluded"),
        "failure_reason": state.get("failure_reason"),
        "failure_details": state.get("failure_details"),
    }
    return {
        "trajectory_id": trajectory.get("trajectory_id", ""),
        "bundle_id": trajectory.get("bundle_id", ""),
        "scene": scene,
        "difficulty": trajectory.get("difficulty", ""),
        "trajectory_type": trajectory.get("trajectory_type", ""),
        "returncode": returncode,
        "metrics": values,
        "details": details,
    }


def write_metrics(config: dict[str, Any], results_dir: Path, *, returncode: int = 0) -> dict[str, Any]:
    metrics = evaluate_metrics(config, results_dir, returncode=returncode)
    if metrics:
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return metrics


def aggregate_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[float]] = {}
    for item in items:
        for key, value in dict(item.get("metrics", {})).items():
            if value is None:
                continue
            buckets.setdefault(key, []).append(float(value))
    averages = {key: (sum(values) / len(values) if values else None) for key, values in buckets.items()}
    sr_eligible_count = len(buckets.get("sr", []))
    return {
        "count": len(items),
        "sr_eligible_count": sr_eligible_count,
        "sr_excluded_count": len(items) - sr_eligible_count,
        "averages": averages,
        "items": items,
    }


def aggregate_by_dimension(
    items: list[dict[str, Any]], selection: "EvalSelection"
) -> dict[str, Any]:
    from benchmark_common.schema import DIFFICULTIES, TRAJECTORY_TYPES

    labels = DIFFICULTIES if selection.dimension == "difficulty" else TRAJECTORY_TYPES
    groups: dict[str, Any] = {}
    for label in labels:
        selected = [item for item in items if item.get(selection.dimension) == label]
        groups[label] = aggregate_metrics(selected)
    result: dict[str, Any] = {
        "dimension": selection.dimension,
        "target": selection.target,
        "groups": groups,
    }
    overall = aggregate_metrics(items)
    if selection.dimension == "difficulty" and selection.target == "all":
        groups["All"] = overall
    elif selection.dimension == "trajectory_type" and selection.target == "all":
        result["overall"] = overall
    elif selection.target != "all":
        result["overall"] = overall
    return result


def write_metrics_summary(
    items: list[dict[str, Any]],
    output_dir: Path,
    selection: "EvalSelection | None" = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = aggregate_metrics(items) if selection is None else aggregate_by_dimension(items, selection)
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    preferred_metrics = ["sr", "ne", "osr", "spl", "ndtw", "irr_pick"]
    present_metrics = {name for item in items for name in dict(item.get("metrics", {}))}
    metric_names = [name for name in preferred_metrics if name in present_metrics]
    metric_names.extend(sorted(present_metrics - set(metric_names)))
    metadata_names = [
        "trajectory_id",
        "bundle_id",
        "scene_name",
        "scene_variant",
        "difficulty",
        "trajectory_type",
        "returncode",
        "failure_reason",
        "sr_excluded",
    ]
    with (output_dir / "metrics_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*metadata_names, *metric_names])
        writer.writeheader()
        for item in items:
            scene = item.get("scene", {})
            if not isinstance(scene, dict):
                scene = {}
            row = {
                "trajectory_id": item.get("trajectory_id", ""),
                "bundle_id": item.get("bundle_id", ""),
                "scene_name": scene.get("name", ""),
                "scene_variant": scene.get("variant", ""),
                "difficulty": item.get("difficulty", ""),
                "trajectory_type": item.get("trajectory_type", ""),
                "returncode": item.get("returncode", ""),
                "failure_reason": (item.get("details") or {}).get("failure_reason", ""),
                "sr_excluded": (item.get("details") or {}).get("sr_excluded", False),
            }
            row.update(dict(item.get("metrics", {})))
            writer.writerow(row)
    return summary
