"""Kit-side operation ownership and receipts, independent of TCP conventions.

An operation driver owns physical movement; this module owns transaction
boundaries only.  The driver must return native measurements, not an endpoint
distance score.  It is intentionally usable without importing Isaac or CuRobo.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from x500_eval_manipulation_protocol import ManipulationMailbox, ManipulationRequest


@dataclass(frozen=True)
class OperationOutcome:
    """Execution completion is separate from the future placement metric."""

    completed: bool
    records: dict[str, Any]
    grasp_verified: bool | None = None
    error: str | None = None

    def __post_init__(self):
        if type(self.completed) is not bool or not isinstance(self.records, dict):
            raise ValueError("operation outcome requires boolean completion and native records")
        if not self.completed and (not isinstance(self.error, str) or not self.error.strip()):
            raise ValueError("operation failure requires an explicit error")


class OperationDriver(Protocol):
    def start_operation(self, request: ManipulationRequest) -> None: ...
    def step(self, dt: float) -> None: ...
    def operation_outcome(self) -> OperationOutcome | None: ...
    def snapshot(self) -> dict[str, Any]: ...


class ManipulationRuntime:
    """Poll once per physics callback and never transfer ownership on failure.

    ``set_owner`` changes control routing, not robot state. ``on_failure`` must
    stop the physical controller/simulation through its existing failure path.
    The previous successful pick continues to be monitored by the driver even
    while there is no active client transaction.
    """

    def __init__(self, mailbox: ManipulationMailbox, driver: OperationDriver, *,
                 set_owner: Callable[[str], None], on_failure: Callable[[str], None]):
        self.mailbox, self.driver = mailbox, driver
        self.set_owner, self.on_failure = set_owner, on_failure
        self.owner = "navigation"
        self._before: dict[str, Any] | None = None
        self.failed = False

    def _records(self, after: dict[str, Any]) -> dict[str, Any]:
        request = self.mailbox.active
        if request is None:
            raise RuntimeError("operation lost its active transaction")
        result = {"before": copy.deepcopy(self._before), "after": copy.deepcopy(after)}
        if request.tcp_position is not None:
            result['tcp_command'] = list(request.tcp_position)
        return result

    def step(self, dt: float) -> None:
        if self.failed:
            return
        try:
            request = self.mailbox.poll()
            if request is not None:
                self.owner = "manipulation"
                self.set_owner(self.owner)
                self._before = copy.deepcopy(self.driver.snapshot())
                self.mailbox.publish("running", records=self._records(self._before))
                self.driver.start_operation(request)
            self.driver.step(dt)
            if self.mailbox.active is None:
                return
            outcome = self.driver.operation_outcome()
            if outcome is None:
                return
            if not outcome.completed:
                self._fail(outcome.error, records=outcome.records)
                return
            result = self._records(self.driver.snapshot())
            result["execution"] = copy.deepcopy(outcome.records)
            preparing = self.mailbox.active.operation in {'prepare_pick_tcp', 'prepare_pick_grounded'}
            if preparing:
                result.update(copy.deepcopy(outcome.records))
            self.mailbox.publish("success", records=result,
                                 grasp_verified=outcome.grasp_verified)
            self._before = None
            self.owner = "manipulation" if preparing else "navigation"
            self.set_owner(self.owner)
        except Exception as exc:
            self._fail(str(exc) or type(exc).__name__)

    def _fail(self, error: str, *, records: dict[str, Any] | None = None) -> None:
        self.failed = True
        self.owner = "failed"
        self.set_owner(self.owner)
        try:
            if self.mailbox.active is not None:
                # If a getter itself failed, keep the last valid actual data.
                # Do not fabricate a replacement robot/object pose.
                failure_records = {"before": copy.deepcopy(self._before),
                                   "execution": copy.deepcopy(records or {})}
                if self.mailbox.active.tcp_position is not None:
                    failure_records['tcp_command'] = list(self.mailbox.active.tcp_position)
                self.mailbox.publish("error", records=failure_records, error=error)
        finally:
            self.on_failure(error)

    def abort(self, error: str, *, records: dict[str, Any] | None = None) -> None:
        """Close an active transaction when an outer physical audit fails."""
        if not self.failed:
            self._fail(error, records=records)
