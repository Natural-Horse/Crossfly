from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import yaml

from .schema import validate_relative_path


def _require_mapping(value: object, path: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object at the document root")
    return value


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return _require_mapping(json.load(stream), path)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return _require_mapping(yaml.safe_load(stream), path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank JSONL record")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            values.append(_require_mapping(value, Path(f"{path}:{line_number}")))
    return values


def _write_atomic(path: Path, writer: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    def write(stream: Any) -> None:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")

    _write_atomic(path, write)


def write_jsonl_atomic(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    def write(stream: Any) -> None:
        for value in values:
            if not isinstance(value, Mapping):
                raise ValueError("each JSONL record must be an object")
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True))
            stream.write("\n")

    _write_atomic(path, write)


def write_yaml_atomic(path: Path, value: Mapping[str, Any]) -> None:
    def write(stream: Any) -> None:
        yaml.safe_dump(
            dict(value),
            stream,
            allow_unicode=True,
            sort_keys=False,
        )

    _write_atomic(path, write)


def resolve_inside(root: Path, relpath: str, *, must_exist: bool = True) -> Path:
    normalized = validate_relative_path(relpath, "relpath")
    resolved_root = root.resolve(strict=must_exist)
    resolved = (resolved_root / normalized).resolve(strict=must_exist)
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"path escapes root {resolved_root}: {relpath!r}")
    return resolved
