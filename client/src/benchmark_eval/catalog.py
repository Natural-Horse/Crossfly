from __future__ import annotations

from dataclasses import dataclass, replace
import fnmatch
import random
from pathlib import Path

from benchmark_common.io import load_json, read_jsonl, resolve_inside
from benchmark_common.scene_catalog import resolve_scene
from benchmark_common.schema import (
    BundleManifest,
    ResolvedScene,
    TrajectoryIndexRecord,
    normalize_difficulty,
)

from benchmark_eval.job import EvalSelection


@dataclass(frozen=True)
class BundleRef:
    root: Path
    manifest: BundleManifest


@dataclass(frozen=True)
class EvalTrajectory:
    bundle: BundleRef
    record: TrajectoryIndexRecord
    spec_path: Path
    scene: ResolvedScene
    task_id: str | None = None

    @property
    def evaluation_id(self) -> str:
        """Globally unique, filesystem-safe id for one evaluation result."""
        value = f"{self.bundle.root.name}__{self.record.trajectory_id}"
        if value in {".", ".."} or Path(value).name != value or "/" in value or "\\" in value:
            raise ValueError(f"bundle/trajectory ids cannot form a safe evaluation id: {value!r}")
        return value


def _load_manifest(path: Path) -> BundleManifest:
    data = load_json(path)
    expected_keys = {"schema_version", "bundle_id", "scene", "state", "index"}
    if set(data) != expected_keys:
        raise ValueError(
            f"bundle manifest fields must be exactly {sorted(expected_keys)}: {path}"
        )
    if data.get("schema_version") != "benchmark.bundle.v1":
        raise ValueError(f"unsupported bundle schema: {path}")
    scene = data.get("scene")
    if not isinstance(scene, dict):
        raise ValueError(f"bundle scene must be a mapping: {path}")
    if set(scene) != {"name", "variant"}:
        raise ValueError(f"bundle scene fields must be exactly ['name', 'variant']: {path}")
    manifest = BundleManifest.from_dict(data)
    if manifest.state not in {"open", "finalized"}:
        raise ValueError(f"unsupported bundle state {manifest.state!r}: {path.parent}")
    return manifest


def discover_bundles(
    input_roots: tuple[Path, ...], *, exclude_bundle_globs: tuple[str, ...] = ()
) -> list[BundleRef]:
    manifests: list[Path] = []
    for root in input_roots:
        if not root.exists():
            raise FileNotFoundError(f"input root does not exist: {root}")
        direct = root / "bundle.json"
        if root.is_dir() and direct.is_file():
            manifests.append(direct)
        elif root.is_dir():
            manifests.extend(root.rglob("bundle.json"))
        else:
            raise ValueError(f"input root must be a bundle directory or parent: {root}")
    refs: list[BundleRef] = []
    seen_paths: set[Path] = set()
    for path in sorted(manifests):
        path = path.resolve()
        if path in seen_paths:
            continue
        seen_paths.add(path)
        if any(fnmatch.fnmatch(path.parent.name, pattern) for pattern in exclude_bundle_globs):
            continue
        manifest = _load_manifest(path)
        refs.append(BundleRef(root=path.parent, manifest=manifest))
    return refs


def _planned_task_metadata(bundle: BundleRef) -> dict[str, tuple[str, str, str]]:
    """Reconstruct annotation-group ownership for old and new collect bundles."""
    planned_path = bundle.root / "planned_index.jsonl"
    annotation_path = bundle.root / "annotation.json"
    if not (planned_path.is_file() and annotation_path.is_file()):
        return {}

    planned = read_jsonl(planned_path)
    annotation = load_json(annotation_path)
    groups = annotation.get("groups")
    if not isinstance(groups, list):
        raise ValueError(f"invalid task metadata in bundle: {bundle.root}")

    task_metadata: dict[str, tuple[str, str, str]] = {}

    def position(mapping: object) -> tuple[float, float, float] | None:
        if not isinstance(mapping, dict):
            return None
        try:
            return (float(mapping["x"]), float(mapping["y"]), float(mapping["z"]))
        except (KeyError, TypeError, ValueError):
            return None

    def list_position(value: object) -> tuple[float, float, float] | None:
        if not isinstance(value, list) or len(value) != 3:
            return None
        try:
            return tuple(float(item) for item in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None

    for row in planned:
        trajectory_id = str(row.get("trajectory_id", ""))
        spec_relpath = row.get("spec")
        if not trajectory_id or not isinstance(spec_relpath, str) or trajectory_id in task_metadata:
            raise ValueError(f"invalid or duplicate trajectory record in {planned_path}")
        spec_path = resolve_inside(bundle.root, spec_relpath, must_exist=False)
        if not spec_path.is_file():
            continue
        spec = load_json(spec_path)
        metadata = spec.get("metadata")
        source_group_index = metadata.get("source_group_index") if isinstance(metadata, dict) else None
        if source_group_index is not None:
            group_index = int(source_group_index)
            if group_index < 0 or group_index >= len(groups):
                raise ValueError(f"invalid source_group_index in {spec_relpath}")
            group = groups[group_index]
            if not isinstance(group, dict):
                raise ValueError(f"annotation group {group_index} must be an object: {annotation_path}")
            task_metadata[trajectory_id] = (
                f"{bundle.root.name}:group_{group_index:04d}",
                str(group.get("difficulty", row.get("difficulty", ""))),
                str(group.get("trajectory_type", row.get("trajectory_type", ""))),
            )
            continue

        targets = spec.get("targets")
        if not isinstance(targets, dict):
            raise ValueError(f"planned spec has no targets: {spec_relpath}")
        grasp_position = list_position(targets.get("grasp_object_position"))
        place_position = list_position(targets.get("place_target_position"))
        candidates: list[int] = []
        for group_index, group in enumerate(groups):
            if not isinstance(group, dict):
                raise ValueError(f"annotation group {group_index} must be an object: {annotation_path}")
            if str(group.get("delete_name", "")) != str(targets.get("delete_name", "")):
                continue
            if position(group.get("grasp_object_pose")) != grasp_position:
                continue
            if position(group.get("place_pose")) != place_position:
                continue
            candidates.append(group_index)
        if len(candidates) > 1:
            typed = [
                index
                for index in candidates
                if str(groups[index].get("difficulty", "")) == str(row.get("difficulty", ""))
                and str(groups[index].get("trajectory_type", "")) == str(row.get("trajectory_type", ""))
            ]
            if typed:
                candidates = typed
        if len(candidates) > 1:
            instruction = str(spec.get("instruction", ""))
            exact = [
                index
                for index in candidates
                if str(groups[index].get("instruction_template", "")) == instruction
            ]
            candidates = exact
        if len(candidates) != 1:
            raise ValueError(
                f"cannot uniquely map {trajectory_id} to one annotation task; "
                f"matches={candidates}: {bundle.root}"
            )
        group_index = candidates[0]
        group = groups[group_index]
        task_metadata[trajectory_id] = (
            f"{bundle.root.name}:group_{group_index:04d}",
            str(group.get("difficulty", row.get("difficulty", ""))),
            str(group.get("trajectory_type", row.get("trajectory_type", ""))),
        )
    return task_metadata


def _open_bundle_records(bundle: BundleRef) -> list[TrajectoryIndexRecord]:
    planned_path = bundle.root / "planned_index.jsonl"
    if not planned_path.is_file():
        return []
    records: list[TrajectoryIndexRecord] = []
    for row in read_jsonl(planned_path):
        planned = TrajectoryIndexRecord.from_dict(row)
        trajectory_dir = bundle.root / "trajectories" / planned.trajectory_id
        status_path = trajectory_dir / "collect_status.json"
        if not status_path.is_file():
            continue
        status = load_json(status_path)
        if status.get("trajectory_id") != planned.trajectory_id:
            raise ValueError(f"collect status trajectory id mismatch: {status_path}")
        if int(status.get("returncode", 1)) != 0:
            continue
        final_path = trajectory_dir / "trajectory.json"
        if not final_path.is_file():
            raise FileNotFoundError(f"successful trajectory is missing final spec: {final_path}")
        records.append(
            TrajectoryIndexRecord(
                trajectory_id=planned.trajectory_id,
                difficulty=planned.difficulty,
                trajectory_type=planned.trajectory_type,
                spec_relpath=final_path.relative_to(bundle.root).as_posix(),
            )
        )
    return records


def load_bundle_trajectories(bundle: BundleRef, scene_catalog_root: Path) -> list[EvalTrajectory]:
    task_metadata = _planned_task_metadata(bundle)
    scene = resolve_scene(scene_catalog_root, bundle.manifest.scene)
    trajectories: list[EvalTrajectory] = []
    if bundle.manifest.state == "finalized":
        index_path = resolve_inside(bundle.root, bundle.manifest.index_relpath)
        rows = read_jsonl(index_path)
        expected_keys = {"trajectory_id", "difficulty", "trajectory_type", "spec"}
        for row in rows:
            if set(row) != expected_keys:
                raise ValueError(
                    f"trajectory index fields must be exactly {sorted(expected_keys)}: {index_path}"
                )
        records = [TrajectoryIndexRecord.from_dict(row) for row in rows]
    else:
        records = _open_bundle_records(bundle)
    for record in records:
        metadata = task_metadata.get(record.trajectory_id)
        if metadata is not None:
            task_id, difficulty, trajectory_type = metadata
            record = TrajectoryIndexRecord(
                trajectory_id=record.trajectory_id,
                difficulty=difficulty,
                trajectory_type=trajectory_type,
                spec_relpath=record.spec_relpath,
            )
        else:
            task_id = None
        trajectories.append(
            EvalTrajectory(
                bundle=bundle,
                record=record,
                spec_path=resolve_inside(bundle.root, record.spec_relpath),
                scene=scene,
                task_id=task_id,
            )
        )
    return trajectories


def build_catalog(
    input_roots: tuple[Path, ...],
    scene_catalog_root: Path,
    *,
    exclude_bundle_globs: tuple[str, ...] = (),
    bundle_names: tuple[str, ...] = (),
) -> list[EvalTrajectory]:
    """Build the trajectory catalog, optionally restricted to named bundles.

    A user-facing bundle name normally means the bundle directory name (for
    example ``HUZHOU_xyx_01``).  Matching the manifest ``bundle_id`` as well
    keeps the filter useful for bundles whose directory was renamed after
    finalization.  Both matches are exact and case-sensitive; glob matching
    remains available separately through ``exclude_bundle_globs``.
    """
    requested_names = tuple(dict.fromkeys(name.strip() for name in bundle_names if name.strip()))
    requested = set(requested_names)
    matched_names: set[str] = set()
    catalog: list[EvalTrajectory] = []
    seen_ids: set[str] = set()
    for bundle in discover_bundles(input_roots, exclude_bundle_globs=exclude_bundle_globs):
        if requested and not (
            bundle.root.name in requested or bundle.manifest.bundle_id in requested
        ):
            continue
        if requested:
            matched_names.update((bundle.root.name, bundle.manifest.bundle_id))
        for trajectory in load_bundle_trajectories(bundle, scene_catalog_root):
            key = trajectory.evaluation_id
            if key in seen_ids:
                raise ValueError(f"duplicate evaluation id: {key}")
            seen_ids.add(key)
            catalog.append(trajectory)
    unknown_names = sorted(requested - matched_names)
    if unknown_names:
        available = sorted(
            {
                name
                for bundle in discover_bundles(input_roots, exclude_bundle_globs=exclude_bundle_globs)
                for name in (bundle.root.name, bundle.manifest.bundle_id)
            }
        )
        preview = ", ".join(available[:20]) or "<none>"
        raise ValueError(
            "unknown bundle name(s): "
            f"{', '.join(unknown_names)}; available: {preview}"
        )
    if requested and not catalog:
        raise ValueError(
            "bundle selection matched no successfully collected trajectories: "
            f"{', '.join(requested_names)}"
        )
    return catalog


def select_trajectories(catalog: list[EvalTrajectory], selection: EvalSelection) -> list[EvalTrajectory]:
    if selection.target == "all":
        selected = list(catalog)
    else:
        selected = [
            item
            for item in catalog
            if getattr(item.record, selection.dimension) == selection.target
        ]
    if not selected:
        raise ValueError(
            f"selection is empty: {selection.dimension}={selection.target}"
        )
    return selected


def select_tasks_from_json(
    catalog: list[EvalTrajectory], path: Path, *, default_n_traj: int | None, seed: int
) -> list[EvalTrajectory]:
    """Sample successfully collected trajectories for the tasks listed in JSON."""
    manifest = load_json(path)
    if not {"schema_version", "tasks"} <= set(manifest) or set(manifest) - {
        "schema_version", "tasks", "exclude_trajectory_ids_file"
    }:
        raise ValueError(f"task selection JSON must contain schema_version and tasks: {path}")
    if manifest["schema_version"] != "benchmark.eval.task_selection.v1":
        raise ValueError(f"unsupported task selection schema: {path}")
    rows = manifest["tasks"]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"task selection must contain a non-empty tasks list: {path}")
    excluded: set[str] = set()
    if manifest.get("exclude_trajectory_ids_file"):
        source = (path.parent / str(manifest["exclude_trajectory_ids_file"])).resolve()
        source_data = load_json(source)
        ids = source_data.get("trajectory_ids") if isinstance(source_data, dict) else None
        if not isinstance(ids, list) or any(not isinstance(value, str) for value in ids):
            raise ValueError(f"exclude_trajectory_ids_file must contain trajectory_ids: {source}")
        excluded = set(ids)

    available: dict[str, list[EvalTrajectory]] = {}
    for item in catalog:
        if item.task_id is not None:
            available.setdefault(item.task_id, []).append(item)
    requested: dict[str, tuple[str, int, list[str] | None, str | None]] = {}
    for index, row in enumerate(rows, start=1):
        if (
            not isinstance(row, dict)
            or not {"scene", "bundle", "task_id"} <= row.keys()
            or set(row) - {"scene", "bundle", "task_id", "n_traj", "trajectory_ids", "difficulty_override"}
        ):
            raise ValueError(
                f"task selection entry {index} must contain scene, bundle, task_id and optional n_traj/trajectory_ids: {path}"
            )
        if any(
            not isinstance(row[key], str) or not row[key] or row[key] != row[key].strip()
            for key in ("scene", "bundle", "task_id")
        ):
            raise ValueError(f"task selection entry {index} has an invalid name: {path}")
        count = row.get("n_traj", -1)
        if isinstance(count, bool) or not isinstance(count, int) or count < -1:
            raise ValueError(
                f"task selection entry {index}.n_traj must be -1, 0 or a positive integer: {path}"
            )
        task_id = f"{row['bundle']}:{row['task_id']}"
        if task_id in requested:
            raise ValueError(f"duplicate task selection entry {index}: {task_id!r}")
        if count == -1:
            if default_n_traj is None:
                raise ValueError(
                    f"task selection entry {index} needs --n-traj because n_traj is missing or -1: {path}"
                )
            count = default_n_traj
        exact_ids = row.get("trajectory_ids")
        if "trajectory_ids" in row:
            if (
                not isinstance(exact_ids, list)
                or any(not isinstance(value, str) or not value for value in exact_ids)
                or len(set(exact_ids)) != len(exact_ids)
                or len(exact_ids) != count
            ):
                raise ValueError(
                    f"task selection entry {index}.trajectory_ids must be unique evaluation IDs "
                    f"(bundle__trajectory), with length equal to resolved n_traj={count}: {path}"
                )
        difficulty_override = row.get("difficulty_override")
        if difficulty_override is not None:
            if not isinstance(difficulty_override, str):
                raise ValueError(
                    f"task selection entry {index}.difficulty_override must be Easy, Medium or Hard: {path}"
                )
            try:
                difficulty_override = normalize_difficulty(difficulty_override)
            except ValueError as exc:
                raise ValueError(
                    f"task selection entry {index}.difficulty_override must be Easy, Medium or Hard: {path}"
                ) from exc
        requested[task_id] = (row["scene"], count, exact_ids, difficulty_override)

    rng = random.Random(seed)
    selected: list[EvalTrajectory] = []
    for task_id in sorted(requested):
        scene, count, exact_ids, difficulty_override = requested[task_id]
        if count == 0:
            continue
        candidates = sorted(
            (item for item in available.get(task_id, []) if item.evaluation_id not in excluded),
            key=lambda item: item.evaluation_id,
        )
        if not candidates:
            raise ValueError(f"task selection {task_id!r} has no successfully collected trajectories: {path}")
        actual_scene = candidates[0].bundle.manifest.scene.name
        if scene != actual_scene:
            raise ValueError(f"task selection {task_id!r} has scene={scene!r}; expected {actual_scene!r}")
        if exact_ids is not None:
            by_id = {item.evaluation_id: item for item in candidates}
            missing = sorted(set(exact_ids) - by_id.keys())
            if missing:
                raise ValueError(
                    f"task selection {task_id!r} has unavailable, excluded or wrong-task "
                    f"trajectory_ids: {missing}: {path}"
                )
            candidates = [by_id[value] for value in exact_ids]
        elif len(candidates) > count:
            candidates = rng.sample(candidates, count)
        if difficulty_override is not None:
            candidates = [
                replace(item, record=replace(item.record, difficulty=difficulty_override))
                for item in candidates
            ]
        selected.extend(candidates)
    if not selected:
        raise ValueError(f"task selection JSON skipped every task: {path}")
    selected.sort(key=lambda item: item.evaluation_id)
    return selected


def sample_trajectories_per_task(
    selected: list[EvalTrajectory], n_traj: int, *, seed: int
) -> list[EvalTrajectory]:
    if n_traj < 1:
        raise ValueError("n_traj must be >= 1")
    missing = sorted(item.evaluation_id for item in selected if item.task_id is None)
    if missing:
        preview = ", ".join(missing[:3])
        raise ValueError(
            "--n-traj requires annotation task metadata; unavailable for "
            f"{len(missing)} trajectories (for example: {preview})"
        )
    grouped: dict[str, list[EvalTrajectory]] = {}
    for item in selected:
        assert item.task_id is not None
        grouped.setdefault(item.task_id, []).append(item)
    rng = random.Random(seed)
    sampled: list[EvalTrajectory] = []
    for task_id in sorted(grouped):
        candidates = sorted(grouped[task_id], key=lambda item: item.evaluation_id)
        if len(candidates) > n_traj:
            candidates = rng.sample(candidates, n_traj)
        sampled.extend(candidates)
    sampled.sort(key=lambda item: item.evaluation_id)
    return sampled


def group_by_scene(selected: list[EvalTrajectory]) -> list[tuple[ResolvedScene, list[EvalTrajectory]]]:
    grouped: dict[tuple[str, str], tuple[ResolvedScene, list[EvalTrajectory]]] = {}
    for item in selected:
        key = (item.bundle.manifest.scene.name, item.bundle.manifest.scene.variant)
        grouped.setdefault(key, (item.scene, []))[1].append(item)
    groups = list(grouped.values())
    for _scene, trajectories in groups:
        trajectories.sort(key=lambda item: (item.record.trajectory_id, item.evaluation_id))
    groups.sort(
        key=lambda pair: (
            pair[1][0].bundle.manifest.scene.name,
            str(getattr(pair[0], "ply")),
            pair[1][0].bundle.manifest.scene.variant,
            pair[1][0].evaluation_id,
        )
    )
    return groups
