"""verified_v2 execution activity clock, explicitly excluding policy/feature compute."""
from contextlib import contextmanager
import time
import threading


class ProtocolTiming:
    def __init__(self, monotonic=None):
        self._now = monotonic or time.monotonic
        self._lock = threading.RLock()
        self.started_at = self._now()
        self._totals = {"feature_compute": 0., "policy_compute": 0.}
        self._active_kind = None
        self._active_started_at = None

    def begin_compute(self, kind):
        with self._lock:
            if kind not in self._totals:
                raise ValueError("Unknown verified_v2 compute section: " + str(kind))
            if self._active_kind is not None:
                raise RuntimeError("Compute timing sections must not overlap")
            self._active_kind = kind
            self._active_started_at = self._now()

    def end_compute(self, kind):
        with self._lock:
            if self._active_kind != kind:
                raise RuntimeError("Compute timing section was not active: " + str(kind))
            self._totals[kind] += self._now() - self._active_started_at
            self._active_kind = self._active_started_at = None

    @contextmanager
    def compute(self, kind):
        self.begin_compute(kind)
        try:
            yield
        finally:
            self.end_compute(kind)

    def stats(self):
        with self._lock:
            now = self._now()
            totals = dict(self._totals)
            if self._active_kind is not None:
                totals[self._active_kind] += now - self._active_started_at
            wall = now - self.started_at
            return {"protocol": "verified_v2", "wall_s": wall,
                    "feature_compute_s": totals["feature_compute"],
                    "policy_compute_s": totals["policy_compute"],
                    "execution_observation_activity_s": wall - sum(totals.values())}

    def activity_now(self):
        return self.started_at + self.stats()["execution_observation_activity_s"]
