from __future__ import annotations

from pathlib import Path

from .io import resolve_inside
from .schema import ResolvedScene, SceneRef


_DEFAULT_VARIANT = "default"
_OBJECT_ROOTS = ("/World/gauss",)
_SCENE_GAUSS_ROTATIONS = {
    "HUZHOU": "90.0,180.0,0.0",
    "ladison_hotel": "-90.0,0.0,90.0",
    "liangzhu_hxt": "-90.0,0.0,90.0",
    "liangzhu_lab": "90.0,180.0,0.0",
    "yingzhouyuan_delete_float": "0.0,0.0,0.0",
    "yinluyuan_delete_float": "0.0,0.0,180.0",
    "zju_marxism": "90.0,180.0,-90.0",
}


def _normalize_rotation(value: str) -> str:
    parts = [part.strip() for part in str(value).replace(";", ",").split(",")]
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError(f"SCENE_GAUSS_ROTATE must contain three comma-separated values: {value!r}")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"SCENE_GAUSS_ROTATE contains a non-numeric value: {value!r}") from exc
    return ",".join(f"{number:.1f}" for number in numbers)


def resolve_scene_gauss_rotate(scene_name: str, configured: object = None) -> str | None:
    """Return and validate the canonical outer Gaussian rotation for a scene."""
    canonical = _SCENE_GAUSS_ROTATIONS.get(str(scene_name).strip())
    raw = "" if configured is None else str(configured).strip()
    if not raw:
        return canonical
    normalized = _normalize_rotation(raw)
    if canonical is not None and normalized != canonical:
        raise ValueError(
            f"SCENE_GAUSS_ROTATE={normalized!r} conflicts with scene {scene_name!r}; "
            f"expected {canonical!r}"
        )
    return normalized


def _reject_runtime_or_backup_path(relpath: str, field: str) -> None:
    for part in Path(relpath).parts:
        lowered = part.casefold()
        if lowered.startswith((".runtime_sanitized_", ".benchmark_runtime_")):
            raise ValueError(f"{field} must not reference a runtime file: {relpath!r}")
        if ".bak" in lowered:
            raise ValueError(f"{field} must not reference a backup file: {relpath!r}")


def resolve_scene(dataset_root: Path, scene: SceneRef) -> ResolvedScene:
    if scene.variant != _DEFAULT_VARIANT:
        raise ValueError(
            f"scene variant {scene.variant!r} is unsupported for {scene.name!r}; "
            f"only {_DEFAULT_VARIANT!r} is supported"
        )

    scene_root = resolve_inside(dataset_root, scene.name)
    if not scene_root.is_dir():
        raise ValueError(f"scene root is not a directory: {scene_root}")

    usda = resolve_inside(scene_root, f"{scene.name}.usda")
    ply = resolve_inside(scene_root, "3dgs.ply")
    props = resolve_inside(scene_root, "props")
    resolved = ResolvedScene(
        ref=scene,
        root=scene_root,
        usda=usda,
        ply=ply,
        props=props,
        object_roots=_OBJECT_ROOTS,
    )
    _validate_asset_types(resolved)
    return resolved


def _validate_asset_types(scene: ResolvedScene) -> None:
    if not scene.usda.is_file():
        raise ValueError(f"USDA is not a file: {scene.usda}")
    if not scene.ply.is_file():
        raise ValueError(f"PLY is not a file: {scene.ply}")
    if not scene.props.is_dir():
        raise ValueError(f"props is not a directory: {scene.props}")


def validate_scene_assets(scene: ResolvedScene) -> None:
    _validate_asset_types(scene)
    for field, path in (("USDA", scene.usda), ("PLY", scene.ply), ("props", scene.props)):
        if not path.resolve().is_relative_to(scene.root.resolve()):
            raise ValueError(f"{field} path escapes scene root: {path}")
    _reject_runtime_or_backup_path(scene.usda.relative_to(scene.root).as_posix(), "USDA")

    try:
        from pxr import Usd, UsdUtils
    except ImportError as exc:
        raise RuntimeError("pxr is required to validate USD scene assets") from exc

    stage = Usd.Stage.Open(str(scene.usda))
    if stage is None:
        raise ValueError(f"USD Stage cannot be opened: {scene.usda}")
    _layers, _assets, unresolved = UsdUtils.ComputeAllDependencies(str(scene.usda))
    if unresolved:
        unresolved_text = ", ".join(sorted(str(item) for item in unresolved))
        raise ValueError(f"USD scene has unresolved dependencies: {unresolved_text}")
