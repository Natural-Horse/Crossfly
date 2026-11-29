"""Strict file transport for acknowledged physical manipulation operations."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import tempfile
import time
import uuid

SCHEMA_VERSION = "benchmark.manipulation.v1"

def parse_manipulation_mode(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in {"none", "pick", "manip"}:
        raise ValueError("BENCHMARK_EVAL_MANIPULATION_MODE must be none, pick or manip")
    return mode


def tcp_coordinates(value) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("Standardized manipulation TCP must contain exactly three coordinates")
    if any(isinstance(item, bool) for item in value):
        raise ValueError("Manipulation TCP coordinates must be finite numbers")
    coordinates = [float(item) for item in value]
    if not all(math.isfinite(item) for item in coordinates):
        raise ValueError("Manipulation TCP coordinates must be finite numbers")
    return coordinates


def prepared_pick_tcp(response: dict) -> list[float]:
    """Accept only the selected anchor from this completed demo search."""
    records = response.get("records")
    if not isinstance(records, dict):
        raise ValueError("Prepared pickup TCP requires a records object")
    if records.get("frame") != "world" or records.get("units") != "m":
        raise ValueError("Prepared pickup TCP must use world coordinates in metres")
    if not response.get("request_id") or records.get("generation") != response["request_id"]:
        raise ValueError("Prepared pickup TCP generation must match its request")
    value = records.get("selected_tcp_position_world_m")
    if not isinstance(value, list) or any(type(item) not in (int, float) for item in value):
        raise ValueError("Prepared pickup TCP must contain three finite numeric coordinates")
    return tcp_coordinates(value)


class ManipulationService:
    def __init__(self, request_file: str, response_file: str, timeout_s: float):
        if not request_file or not response_file:
            raise ValueError("Physical manipulation requires explicit request and response file paths")
        self.request_file = Path(request_file).expanduser()
        self.response_file = Path(response_file).expanduser()
        if self.request_file.resolve() == self.response_file.resolve():
            raise ValueError("Manipulation request and response files must differ")
        self.timeout_s = float(timeout_s)
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("Manipulation timeout must be positive and finite")

    async def execute(self, operation: str, tcp_position, *, record: dict, cancelled=lambda: False) -> dict:
        if operation not in {"pick", "place"}:
            raise ValueError(f"Unsupported manipulation operation: {operation}")
        request = {"schema_version": SCHEMA_VERSION, "request_id": uuid.uuid4().hex, "operation": operation,
                   "tcp_position": tcp_coordinates(tcp_position)}
        return await self._exchange(request, record=record, cancelled=cancelled)

    async def prepare_pick_tcp(self, *, record: dict, cancelled=lambda: False) -> list[float]:
        request = {"schema_version": SCHEMA_VERSION, "request_id": uuid.uuid4().hex,
                   "operation": "prepare_pick_tcp"}
        response = await self._exchange(request, record=record, cancelled=cancelled)
        return prepared_pick_tcp(response)

    async def prepare_pick_grounded(self, point, *, record: dict, cancelled=lambda: False) -> list[float]:
        request = {"schema_version": SCHEMA_VERSION, "request_id": uuid.uuid4().hex,
                   "operation": "prepare_pick_grounded", "tcp_position": tcp_coordinates(point)}
        response = await self._exchange(request, record=record, cancelled=cancelled)
        selected = prepared_pick_tcp(response)
        if selected != request["tcp_position"]:
            raise ValueError("backend changed the grounded point")
        return selected

    async def _exchange(self, request: dict, *, record: dict, cancelled) -> dict:
        operation = request["operation"]
        if cancelled():
            raise RuntimeError("Physical manipulation interrupted before request publication")
        record.update(request, status="pending", started_at=time.time())
        self.request_file.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{self.request_file.name}.", dir=self.request_file.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(request, output, allow_nan=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.request_file)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        deadline = time.monotonic() + self.timeout_s
        while not cancelled():
            if self.response_file.exists():
                response = json.loads(self.response_file.read_text(encoding="utf-8"))
                if not isinstance(response, dict):
                    raise ValueError("Manipulation response must be a JSON object")
                if response.get("request_id") == request["request_id"]:
                    if response.get("schema_version") != SCHEMA_VERSION:
                        raise ValueError("Manipulation response schema version mismatch")
                    if response.get("operation") != operation:
                        raise ValueError("Manipulation response operation mismatch")
                    status = response.get("status")
                    if status not in {"running", "success", "error"}:
                        raise ValueError(f"Invalid manipulation response status: {status!r}")
                    record.update(status=status, response=response)
                    if status == "error":
                        raise RuntimeError(str(response.get("error") or "Physical manipulation failed"))
                    if status == "success":
                        try:
                            if not isinstance(response.get("records"), dict):
                                raise ValueError("Successful manipulation response requires a records object")
                            if operation == "pick" and response.get("grasp_verified") is not True:
                                raise RuntimeError("Pickup response lacks verified grasp evidence")
                            if operation in {"prepare_pick_tcp", "prepare_pick_grounded"}:
                                prepared_pick_tcp(response)
                        except (ValueError, RuntimeError) as exc:
                            record.update(status="error", error=str(exc), completed_at=time.time())
                            raise
                        record["completed_at"] = time.time()
                        return response
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Physical {operation} acknowledgement timed out")
            await asyncio.sleep(0.05)
        raise RuntimeError("Physical manipulation interrupted before acknowledgement")
