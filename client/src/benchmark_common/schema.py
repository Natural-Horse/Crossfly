from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any, Mapping


DIFFICULTIES: tuple[str, ...] = ("Easy", "Medium", "Hard")
TRAJECTORY_TYPES: tuple[str, ...] = (
    "Indoor",
    "Outdoor",
    "Indoor_to_Outdoor",
    "Outdoor_to_Indoor",
)


def _require_nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _require_safe_id(value: object, field: str) -> str:
    text = _require_nonempty_string(value, field)
    if text in {".", ".."} or _SAFE_ID.fullmatch(text) is None:
        raise ValueError(
            f"{field} must be one safe path segment containing only "
            "letters, digits, '.', '_' or '-'"
        )
    return text


def normalize_difficulty(value: str) -> str:
    normalized = _require_nonempty_string(value, "difficulty").casefold()
    choices = {choice.casefold(): choice for choice in DIFFICULTIES}
    try:
        return choices[normalized]
    except KeyError as exc:
        raise ValueError(
            f"difficulty must be one of {DIFFICULTIES}, got {value!r}"
        ) from exc


def normalize_trajectory_type(value: str) -> str:
    normalized = _require_nonempty_string(value, "trajectory_type")
    normalized = "_".join(normalized.replace("-", " ").split()).casefold()
    choices = {choice.casefold(): choice for choice in TRAJECTORY_TYPES}
    try:
        return choices[normalized]
    except KeyError as exc:
        raise ValueError(
            f"trajectory_type must be one of {TRAJECTORY_TYPES}, got {value!r}"
        ) from exc


def validate_relative_path(value: str, field: str) -> str:
    path_value = _require_nonempty_string(value, field)
    if "\\" in path_value:
        raise ValueError(f"{field} must use POSIX separators: {value!r}")

    posix_path = PurePosixPath(path_value)
    windows_path = PureWindowsPath(path_value)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise ValueError(f"{field} must be relative: {value!r}")
    if any(part in {"", ".", ".."} for part in posix_path.parts):
        raise ValueError(f"{field} must be a normalized relative path: {value!r}")
    return posix_path.as_posix()


@dataclass(frozen=True)
class SceneRef:
    name: str
    variant: str = "default"

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_nonempty_string(self.name, "scene.name"))
        object.__setattr__(
            self, "variant", _require_nonempty_string(self.variant, "scene.variant")
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SceneRef":
        return cls(name=value["name"], variant=value.get("variant", "default"))

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "variant": self.variant}


@dataclass(frozen=True)
class ResolvedScene:
    ref: SceneRef
    root: "Path"
    usda: "Path"
    ply: "Path"
    props: "Path"
    object_roots: tuple[str, ...] = ()


@dataclass(frozen=True)
class BundleManifest:
    schema_version: str
    bundle_id: str
    scene: SceneRef
    state: str
    index_relpath: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "schema_version",
            _require_nonempty_string(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self, "bundle_id", _require_nonempty_string(self.bundle_id, "bundle_id")
        )
        object.__setattr__(self, "state", _require_nonempty_string(self.state, "state"))
        object.__setattr__(
            self,
            "index_relpath",
            validate_relative_path(self.index_relpath, "index_relpath"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "BundleManifest":
        scene = value["scene"]
        if not isinstance(scene, Mapping):
            raise ValueError("scene must be an object")
        return cls(
            schema_version=value["schema_version"],
            bundle_id=value["bundle_id"],
            scene=SceneRef.from_dict(scene),
            state=value["state"],
            index_relpath=value["index"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_id": self.bundle_id,
            "scene": self.scene.to_dict(),
            "state": self.state,
            "index": self.index_relpath,
        }


@dataclass(frozen=True)
class TrajectoryIndexRecord:
    trajectory_id: str
    difficulty: str
    trajectory_type: str
    spec_relpath: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "trajectory_id",
            _require_safe_id(self.trajectory_id, "trajectory_id"),
        )
        object.__setattr__(self, "difficulty", normalize_difficulty(self.difficulty))
        object.__setattr__(
            self,
            "trajectory_type",
            normalize_trajectory_type(self.trajectory_type),
        )
        object.__setattr__(
            self,
            "spec_relpath",
            validate_relative_path(self.spec_relpath, "spec_relpath"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrajectoryIndexRecord":
        return cls(
            trajectory_id=value["trajectory_id"],
            difficulty=value["difficulty"],
            trajectory_type=value["trajectory_type"],
            spec_relpath=value["spec"],
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "trajectory_id": self.trajectory_id,
            "difficulty": self.difficulty,
            "trajectory_type": self.trajectory_type,
            "spec": self.spec_relpath,
        }
