from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from benchmark_common import DIFFICULTIES, ResolvedScene, SceneRef, resolve_scene


PLACEHOLDER_RE = re.compile(r"{([A-Za-z_][A-Za-z0-9_]*)}")


class MissingFormat(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_double:
            escaped = True
            continue
        if char == "'" and not in_double:
            in_single = not in_single
            continue
        if char == '"' and not in_single:
            in_double = not in_double
            continue
        if char == "#" and not in_single and not in_double:
            return line[:index]
    return line


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return ""
    if text in ("true", "True"):
        return True
    if text in ("false", "False"):
        return False
    if text in ("null", "Null", "NULL", "~"):
        return None
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
        return ast.literal_eval(text)
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return ast.literal_eval(text)
    if re.fullmatch(r"[-+]?\d+", text):
        return int(text)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][-+]?\d+)?", text):
        return float(text)
    return text


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        line = _strip_comment(raw_line).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if stripped.startswith("- "):
            raise ValueError(f"{path}:{lineno}: block lists need PyYAML installed")
        key, sep, value = stripped.partition(":")
        if not sep:
            raise ValueError(f"{path}:{lineno}: expected 'key: value'")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f"{path}:{lineno}: invalid indentation")
        parent = stack[-1][1]
        key = key.strip()
        if value.strip() == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def load_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except Exception:
        stripped = text.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            data = json.loads(text)
            if not isinstance(data, dict):
                raise ValueError(f"config root must be a mapping: {path}")
            return data
        return _load_simple_yaml(path)
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    return data


def dump_yaml(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import yaml  # type: ignore
    except Exception:
        path.write_text(_dump_simple_yaml(data), encoding="utf-8")
        return
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def _quote_yaml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _format_yaml_scalar(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_format_yaml_scalar(item) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        return "{" + ", ".join(f"{key}: {_format_yaml_scalar(item)}" for key, item in value.items()) + "}"
    return _quote_yaml_string(str(value))


def _dump_simple_yaml(data: dict[str, Any]) -> str:
    lines: list[str] = []

    def emit_mapping(mapping: dict[str, Any], indent: int) -> None:
        prefix = " " * indent
        for key, value in mapping.items():
            if isinstance(value, dict) and value:
                lines.append(f"{prefix}{key}:")
                emit_mapping(value, indent + 2)
            else:
                lines.append(f"{prefix}{key}: {_format_yaml_scalar(value)}")

    emit_mapping(data, 0)
    return "\n".join(lines) + "\n"


def render_template(value: str, context: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return context.get(key, "{" + key + "}")

    previous = None
    rendered = value
    for _ in range(10):
        if rendered == previous:
            break
        previous = rendered
        rendered = PLACEHOLDER_RE.sub(replace, rendered)
    return rendered


def render_value(value: Any, context: dict[str, str]) -> Any:
    if isinstance(value, str):
        return render_template(value, context)
    if isinstance(value, list):
        return [render_value(item, context) for item in value]
    if isinstance(value, dict):
        return {key: render_value(item, context) for key, item in value.items()}
    return value


def stringify(value: Any) -> str:
    if value is True:
        return "1"
    if value is False:
        return "0"
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)


def _context_key(value: Any) -> str:
    key = re.sub(r"[^A-Za-z0-9_]+", "_", str(value)).strip("_")
    return key.lower()


def flatten_context(value: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(value, dict):
        flattened: dict[str, str] = {}
        for key, item in value.items():
            key_part = _context_key(key)
            if not key_part:
                continue
            child_prefix = f"{prefix}_{key_part}" if prefix else key_part
            flattened.update(flatten_context(item, child_prefix))
        return flattened
    if prefix:
        return {prefix: stringify(value)}
    return {}


def unresolved_placeholders(value: Any) -> set[str]:
    if isinstance(value, str):
        return set(PLACEHOLDER_RE.findall(value))
    if isinstance(value, list):
        missing: set[str] = set()
        for item in value:
            missing.update(unresolved_placeholders(item))
        return missing
    if isinstance(value, dict):
        missing: set[str] = set()
        for item in value.values():
            missing.update(unresolved_placeholders(item))
        return missing
    return set()


def load_rendered_config(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    raw = load_yaml(path)
    context = {key: stringify(value) for key, value in dict(raw.get("vars", {})).items()}
    for _ in range(10):
        changed = False
        rendered_config = render_value(raw, context)
        for key, value in flatten_context(rendered_config).items():
            if context.get(key) != value:
                context[key] = value
                changed = True
        for key, value in list(context.items()):
            rendered = render_template(value, context)
            if rendered != value:
                context[key] = rendered
                changed = True
        if not changed:
            break
    rendered = render_value(raw, context)
    missing = unresolved_placeholders(rendered)
    if missing:
        names = ", ".join(sorted(missing))
        raise KeyError(f"unresolved placeholders in {path}: {names}")
    return rendered, context

