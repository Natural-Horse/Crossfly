"""Strict client/Kit mailbox for the independent manipulation evaluator.

The TCP's frame and units are a deployment contract, deliberately absent from
individual requests.  Parsing these messages never guesses or converts them.
Object identity and trajectory ground truth are not operation parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import uuid
from typing import Any


SCHEMA_VERSION = "benchmark.manipulation.v1"
OPERATIONS = frozenset({"pick", "place", "prepare_pick_tcp", "prepare_pick_grounded", "freeze_base", "pick_base", "place_base", "release_base"})
REQUEST_FIELDS = frozenset({"schema_version", "request_id", "operation", "tcp_position"})
PREPARATION_FIELDS = REQUEST_FIELDS - {'tcp_position'}


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", value):
        raise ValueError("manipulation request_id must be a nonempty safe identifier")
    return value


def finite_position(value: Any, label: str = "TCP position") -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(label + " must contain exactly three finite numeric coordinates")
    if any(isinstance(item, bool) or not isinstance(item, (float, int))
           or not math.isfinite(item) for item in value):
        raise ValueError(label + " must contain exactly three finite numeric coordinates")
    return tuple(float(item) for item in value)


@dataclass(frozen=True)
class ManipulationRequest:
    request_id: str
    operation: str
    tcp_position: tuple[float, float, float] | None = None

    @classmethod
    def parse(cls, value: Any) -> "ManipulationRequest":
        if not isinstance(value, dict):
            raise ValueError('manipulation request must be an object')
        expected = PREPARATION_FIELDS if value.get('operation') in {'prepare_pick_tcp', 'freeze_base', 'release_base'} else REQUEST_FIELDS
        if set(value) != expected:
            raise ValueError('manipulation request accepts only its exact operation envelope')
        if value["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported manipulation schema_version")
        if not isinstance(value["operation"], str) or value["operation"] not in OPERATIONS:
            raise ValueError("unsupported manipulation operation")
        return cls(_identifier(value["request_id"]), value["operation"],
                   None if value['operation'] in {'prepare_pick_tcp', 'freeze_base', 'release_base'} else finite_position(value["tcp_position"]))

    def payload(self) -> dict[str, Any]:
        value = {"schema_version": SCHEMA_VERSION, "request_id": self.request_id, "operation": self.operation}
        if self.tcp_position is not None:
            value['tcp_position'] = list(self.tcp_position)
        return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Publish one complete JSON document without exposing a partial write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def receipt(request: ManipulationRequest, status: str, *, records: dict[str, Any],
            grasp_verified: bool | None = None, error: str | None = None) -> dict[str, Any]:
    if status not in {"running", "success", "error"}:
        raise ValueError("invalid manipulation receipt status")
    if not isinstance(records, dict):
        raise ValueError("manipulation records must be a JSON object")
    # Validate the complete record before replacing any previous receipt.
    json.dumps(records, allow_nan=False)
    if grasp_verified is not None and type(grasp_verified) is not bool:
        raise ValueError("grasp_verified must be boolean")
    if status == "success" and request.operation == "pick" and grasp_verified is not True:
        raise ValueError("successful pickup requires measured verified grasp")
    if status == 'success' and request.operation in {'prepare_pick_tcp', 'prepare_pick_grounded'}:
        finite_position(records.get('selected_tcp_position_world_m'), 'prepared TCP')
        if records.get('frame') != 'world' or records.get('units') != 'm' or records.get('generation') != request.request_id:
            raise ValueError('prepared TCP requires its exact generation and world/metre contract')
    if status == "error" and (not isinstance(error, str) or not error.strip()):
        raise ValueError("failed manipulation requires an explicit error")
    result = {"schema_version": SCHEMA_VERSION, "request_id": request.request_id,
              "operation": request.operation, "status": status, "records": records}
    if grasp_verified is not None:
        result["grasp_verified"] = grasp_verified
    if error is not None:
        result["error"] = error
    return result


class ManipulationMailbox:
    """One exclusive operation at a time; completed IDs cannot be replayed."""

    def __init__(self, request_file: str | Path, response_file: str | Path):
        self.request_file = Path(request_file)
        self.response_file = Path(response_file)
        if self.request_file.resolve() == self.response_file.resolve():
            raise ValueError("manipulation request and response paths must differ")
        self.active: ManipulationRequest | None = None
        self.completed_requests: dict[str, ManipulationRequest] = {}

    def poll(self) -> ManipulationRequest | None:
        if not self.request_file.is_file():
            return None
        with self.request_file.open(encoding="utf-8") as stream:
            request = ManipulationRequest.parse(json.load(stream))
        if self.active is not None:
            if request != self.active:
                raise RuntimeError("a manipulation operation is already controlling the robot")
            return None
        if request.request_id in self.completed_requests:
            if self.completed_requests[request.request_id] != request:
                raise RuntimeError("completed manipulation request_id was reused for a different target or operation")
            return None
        self.active = request
        return request

    def publish(self, status: str, *, records: dict[str, Any],
                grasp_verified: bool | None = None, error: str | None = None) -> dict[str, Any]:
        if self.active is None:
            raise RuntimeError("no manipulation request owns the robot")
        result = receipt(self.active, status, records=records,
                         grasp_verified=grasp_verified, error=error)
        atomic_json(self.response_file, result)
        if status != "running":
            self.completed_requests[self.active.request_id] = self.active
            self.active = None
        return result
