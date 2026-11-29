"""Bounded file-protocol client for per-trajectory scene visibility.

The Isaac-side controller consumes one JSON command and writes an acknowledgement
for it.  This module deliberately stops after the first failed command so a dead
Kit process cannot cost ``timeout * object_count`` seconds for every trajectory.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Iterable


def _clean_names(values: Iterable[Any]) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        name = str(value or "").strip()
        if name and name not in seen:
            seen.add(name)
            result.append(name)
    return tuple(result)


def target_name_from_spec(spec: dict[str, Any]) -> str:
    """Get the authored Kit object name, with compatibility fallbacks."""
    targets = spec.get("targets", {})
    if isinstance(targets, dict):
        for key in ("grasp_scene_object_name", "delete_name", "grasp_name"):
            name = str(targets.get(key, "") or "").strip()
            if name:
                return name
    # Older planned specs stored only CSV-shaped runtime_tasks.  Keep the
    # visibility feature useful when rerunning an existing batch generated
    # before the explicit targets block was introduced.
    runtime_tasks = spec.get("runtime_tasks", [])
    if isinstance(runtime_tasks, list):
        for task in runtime_tasks:
            if not isinstance(task, dict):
                continue
            for key in ("DeleteName", "delete_name"):
                name = str(task.get(key, "") or "").strip()
                if name:
                    return name
    return ""


def target_names_from_specs(specs: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    return _clean_names(target_name_from_spec(spec) for spec in specs)


class SceneObjectVisibilityClient:
    """Send bounded ``show``/``hide`` requests to the Kit controller."""

    def __init__(
        self,
        command_file: Path,
        state_file: Path,
        *,
        timeout_s: float = 10.0,
        poll_s: float = 0.1,
        strict: bool = False,
    ) -> None:
        self.command_file = command_file.expanduser()
        self.state_file = state_file.expanduser()
        self.timeout_s = max(float(timeout_s), 0.0)
        self.poll_s = max(float(poll_s), 0.01)
        self.strict = strict

    def _send_one(
        self,
        action: str,
        name: str,
        *,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        name = str(name or "").strip()
        if not name:
            return {"ok": True, "action": action, "name": name, "skipped": "empty_name"}
        command_id = f"benchmark-{os.getpid()}-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        payload = {"command_id": command_id, "action": action, "name": name}
        if extra_payload:
            payload.update(extra_payload)
        self.command_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.command_file.with_name(f".{self.command_file.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.command_file)
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            try:
                state = json.loads(self.state_file.read_text(encoding="utf-8"))
            except (FileNotFoundError, OSError, json.JSONDecodeError):
                state = None
            if isinstance(state, dict) and str(state.get("command_id", "")) == command_id:
                status = str(state.get("status", "")).strip().lower()
                if status in {"success", "error", "failed"}:
                    result = {
                        "ok": status == "success",
                        "action": action,
                        "name": name,
                        "status": status,
                        "message": str(state.get("message", "")),
                        "error": str(state.get("error", "")),
                    }
                    details = state.get("details")
                    if isinstance(details, dict):
                        result["details"] = details
                    return result
            time.sleep(min(self.poll_s, max(deadline - time.monotonic(), 0.01)))
        return {
            "ok": False,
            "action": action,
            "name": name,
            "status": "timeout",
            "error": f"timed out after {self.timeout_s:.1f}s",
        }

    def isolate(self, name: str, object_roots: Iterable[str]) -> dict[str, Any]:
        """Make one target visible and every other object in the scene scope invisible."""
        roots = _clean_names(object_roots)
        if not roots:
            raise ValueError("scene object_roots is empty; cannot isolate trajectory target")
        return self._send_one("isolate", name, extra_payload={"object_roots": list(roots)})

    def hide_all(self, object_roots: Iterable[str]) -> dict[str, Any]:
        """Hide every authored task object in the scene scope in one command."""
        roots = _clean_names(object_roots)
        if not roots:
            raise ValueError("scene object_roots is empty; cannot hide task objects")
        return self._send_one("hide_all", "*", extra_payload={"object_roots": list(roots)})

    def set_visible(self, names: Iterable[str], visible: bool) -> list[dict[str, Any]]:
        action = "show" if visible else "hide"
        clean_names = _clean_names(names)
        results: list[dict[str, Any]] = []
        for index, name in enumerate(clean_names):
            result = self._send_one(action, name)
            results.append(result)
            if not result.get("ok"):
                # Preserve a complete audit trail, but do not wait once per
                # remaining object when the controller is unavailable.
                results.extend(
                    {
                        "ok": False,
                        "action": action,
                        "name": skipped,
                        "status": "skipped",
                        "error": "previous visibility command failed",
                    }
                    for skipped in clean_names[index + 1 :]
                )
                break
        failures = [item for item in results if not item.get("ok")]
        if failures and self.strict:
            summary = "; ".join(
                f"{item['name']}: {item.get('error') or item.get('status')}" for item in failures
            )
            raise RuntimeError(f"scene object visibility command failed: {summary}")
        return results


def prepare_trajectory_visibility(
    client: SceneObjectVisibilityClient,
    *,
    all_target_names: Iterable[str],
    current_target_name: str,
) -> list[dict[str, Any]]:
    """Show known targets, then hide all known targets except this one."""
    all_names = _clean_names(all_target_names)
    current = _clean_names((current_target_name,))
    if not all_names:
        # An incomplete/legacy plan must never turn into "hide everything".
        return []
    results = client.set_visible(all_names, True)
    if any(not item.get("ok") for item in results):
        return results
    # A legacy spec may not identify a Kit object.  Restoring known objects is
    # safe; hiding all objects (including when the current name is unknown)
    # would make the scene unusable.
    if not current or not any(name in all_names for name in current):
        return results
    results.extend(client.set_visible((name for name in all_names if name not in current), False))
    return results
