"""Explicit eval process lifetimes.

The simulator launcher is deliberately invoked with one of two scopes:
``infra`` owns ROS master/bridge/PLY, while ``stage`` owns one USDA stage.
Keeping that distinction here makes PLY reuse an observable lifecycle rule,
instead of relying on process ordering hidden in the batch runner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable


Process = Any
StartSimulator = Callable[..., Process]
StartRviz = Callable[..., Process]
StopProcess = Callable[[Process | None], None]


class SceneSession:
    """Own the infra/stage processes for a sequence of scene groups."""

    def __init__(
        self,
        *,
        start_simulator: StartSimulator,
        start_rviz: StartRviz,
        stop_process: StopProcess,
        dry_run: bool,
    ) -> None:
        self._start_simulator = start_simulator
        self._start_rviz = start_rviz
        self._stop_process = stop_process
        self.dry_run = dry_run
        self.infrastructure: Process | None = None
        self.variant: Process | None = None
        self.rviz: Process | None = None
        self.ply_path: Path | None = None
        self._infrastructure_active = False

    @staticmethod
    def _resolved_ply(config: dict[str, Any]) -> Path:
        value = config.get("common_env", {}).get("BENCHMARK_PLY_PATH")
        if not value:
            raise ValueError("effective eval config has no BENCHMARK_PLY_PATH")
        return Path(str(value)).expanduser().resolve()

    def ensure_infrastructure(self, config: dict[str, Any], logs: Path) -> bool:
        """Ensure ROS/bridge/PLY infra matches *config*; return whether started."""
        ply_path = self._resolved_ply(config)
        simulator = config.get("simulator", {})
        simulator_disabled = isinstance(simulator, dict) and simulator.get("enabled") is False
        if ply_path == self.ply_path and (
            self._infrastructure_active or simulator_disabled
        ):
            return False
        # A stage must be stopped before changing the map publisher.
        self.stop_variant()
        if self.infrastructure is not None:
            self._stop_process(self.infrastructure)
            self.infrastructure = None
        self.infrastructure = self._start_simulator(
            config, logs, self.dry_run, scope="infra"
        )
        self.ply_path = ply_path
        self._infrastructure_active = True
        return True

    def start_variant(self, config: dict[str, Any], logs: Path) -> None:
        """Load exactly one USDA variant, after the matching infra is ready."""
        self.stop_variant()
        self.variant = self._start_simulator(
            config, logs, self.dry_run, scope="stage"
        )
        self.rviz = self._start_rviz(config, logs, self.dry_run)

    def stop_variant(self) -> None:
        self._stop_process(self.rviz)
        self._stop_process(self.variant)
        self.rviz = None
        self.variant = None

    def close(self) -> None:
        """Best-effort normal cleanup; callers still own error reporting."""
        self.stop_variant()
        self._stop_process(self.infrastructure)
        self.infrastructure = None
        self.ply_path = None
        self._infrastructure_active = False


class RunSession:
    """Run-level facade, currently one SceneSession plus its tunnel owner."""

    def __init__(
        self,
        *,
        start_simulator: StartSimulator,
        start_rviz: StartRviz,
        stop_process: StopProcess,
        dry_run: bool,
    ) -> None:
        self.scene = SceneSession(
            start_simulator=start_simulator,
            start_rviz=start_rviz,
            stop_process=stop_process,
            dry_run=dry_run,
        )

    def close(self) -> None:
        self.scene.close()
