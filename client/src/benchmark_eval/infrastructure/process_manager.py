from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from benchmark_eval.infrastructure.config import stringify


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    command: list[str]
    workdir: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    log_path: Path | None = None
    terminal_title: str | None = None
    scope: str = "collection"


@dataclass
class ManagedProcess:
    spec: ProcessSpec
    process: subprocess.Popen[Any]
    log_handle: TextIO
    pid: int
    pgid: int
    proc_start_ticks: int
    command_summary: str
    terminal: subprocess.Popen[Any] | None = None
    done_file: Path | None = None

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def log_path(self) -> Path:
        if self.spec.log_path is None:
            raise RuntimeError(f"{self.name}: log path was not resolved")
        return self.spec.log_path


def _proc_identity(pid: int) -> tuple[int, str] | None:
    """Return Linux process start ticks and a digest of its current cmdline."""
    try:
        stat_text = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
        # comm is parenthesized and may itself contain spaces; fields after
        # the final ')' begin at process state (field 3).
        stat_fields = stat_text[stat_text.rfind(")") + 2 :].split()
        start_ticks = int(stat_fields[19])
        cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except (OSError, ValueError, IndexError):
        return None
    return start_ticks, hashlib.sha256(cmdline).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _update_manifest(path: Path, update: Any) -> None:
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                payload = {"schema_version": "benchmark.process_manifest.v1", "processes": []}
            update(payload)
            payload["updated_at"] = time.time()
            _atomic_json(path, payload)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def cleanup_owned_processes(manifest_path: Path, *, timeout_s: float = 3.0) -> list[int]:
    """Stop only processes whose PID, start ticks and cmdline digest still match."""
    path = manifest_path.expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        print(f"warning: ignoring invalid process manifest: {path}")
        return []
    candidates: list[tuple[int, int, str]] = []
    for entry in reversed(payload.get("processes", [])):
        try:
            candidates.append((int(entry["pid"]), int(entry["proc_start_ticks"]), str(entry["command_summary"])))
        except (KeyError, TypeError, ValueError):
            continue
    owned: list[int] = []
    for pid, start_ticks, command_summary in candidates:
        if pid == os.getpid():
            continue
        identity = _proc_identity(pid)
        if identity != (start_ticks, command_summary):
            continue
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            owned.append(pid)
        except (ProcessLookupError, PermissionError):
            continue
    deadline = time.monotonic() + max(timeout_s, 0.0)
    while time.monotonic() < deadline and any(_proc_identity(pid) is not None for pid in owned):
        time.sleep(0.05)
    expected_by_pid = {pid: (ticks, summary) for pid, ticks, summary in candidates}
    for pid in owned:
        identity = _proc_identity(pid)
        if identity is None or identity != expected_by_pid.get(pid):
            continue
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    _atomic_json(
        path,
        {
            "schema_version": "benchmark.process_manifest.v1",
            "processes": [],
            "updated_at": time.time(),
            "cleanup": {"stopped_pids": owned},
        },
    )
    return owned


def cleanup_owned_processes_under(output_base: Path, *, timeout_s: float = 3.0) -> dict[str, list[int]]:
    """Clean verified benchmark processes recorded below one output directory.

    Collection bundles have independent manifests.  Looking only at the
    selected bundle leaves services from an interrupted sibling bundle alive,
    while matching processes by command name would risk killing unrelated ROS
    or RViz sessions.  Reuse the full PID/start-time/cmdline identity check for
    every manifest below the configured benchmark output base instead.
    """
    base = output_base.expanduser().resolve()
    if not base.is_dir():
        return {}
    cleaned: dict[str, list[int]] = {}
    for manifest in sorted(base.glob("*/runtime/process_manifest.json")):
        try:
            manifest.resolve().relative_to(base)
        except ValueError:
            continue
        stopped = cleanup_owned_processes(manifest, timeout_s=timeout_s)
        if stopped:
            cleaned[str(manifest)] = stopped
    return cleaned


class ProcessManager:
    def __init__(
        self,
        log_dir: Path,
        base_env: dict[str, Any] | None = None,
        *,
        manifest_path: Path | None = None,
        presentation: str = "log",
        terminal_program: str = "gnome-terminal",
        terminal_fallback_to_log: bool = True,
        keep_terminal_on_failure: bool = True,
    ) -> None:
        self.log_dir = log_dir.expanduser().resolve()
        self.manifest_path = (manifest_path or self.log_dir.parent / "process_manifest.json").expanduser().resolve()
        self.base_env = os.environ.copy()
        self.base_env.update({str(key): stringify(value) for key, value in (base_env or {}).items()})
        self.presentation = str(presentation)
        if self.presentation not in {"log", "terminal"}:
            raise ValueError("processes.presentation must be terminal or log")
        self.terminal_program = terminal_program
        self.terminal_fallback_to_log = bool(terminal_fallback_to_log)
        self.keep_terminal_on_failure = bool(keep_terminal_on_failure)
        self.processes: list[ManagedProcess] = []
        self._terminal_warning_emitted = False

    def _resolved_spec(self, spec: ProcessSpec) -> ProcessSpec:
        log_path = spec.log_path or self.log_dir / f"{spec.name}.log"
        return ProcessSpec(
            name=spec.name,
            command=[str(item) for item in spec.command],
            workdir=spec.workdir,
            env={str(key): stringify(value) for key, value in spec.env.items()},
            log_path=log_path.expanduser().resolve(),
            terminal_title=spec.terminal_title,
            scope=spec.scope,
        )

    def _record_start(self, managed: ManagedProcess) -> None:
        entry = {
            "name": managed.name,
            "pid": managed.pid,
            "pgid": managed.pgid,
            "proc_start_ticks": managed.proc_start_ticks,
            "command_summary": managed.command_summary,
            "command": managed.spec.command,
            "scope": managed.spec.scope,
            "log_path": str(managed.log_path),
            "started_at": time.time(),
        }

        def add(payload: dict[str, Any]) -> None:
            processes = [item for item in payload.setdefault("processes", []) if item.get("pid") != managed.pid]
            processes.append(entry)
            payload["processes"] = processes

        _update_manifest(self.manifest_path, add)

    def _record_stop(self, managed: ManagedProcess, returncode: int | None) -> None:
        def remove(payload: dict[str, Any]) -> None:
            payload["processes"] = [
                item
                for item in payload.setdefault("processes", [])
                if not (item.get("pid") == managed.pid and item.get("proc_start_ticks") == managed.proc_start_ticks)
            ]
            payload.setdefault("completed", []).append(
                {"name": managed.name, "pid": managed.pid, "returncode": returncode, "finished_at": time.time()}
            )
            payload["completed"] = payload["completed"][-100:]

        _update_manifest(self.manifest_path, remove)

    def _warn_terminal_fallback(self, reason: str) -> None:
        if not self._terminal_warning_emitted:
            print(f"warning: terminal presentation unavailable ({reason}); using log files")
            self._terminal_warning_emitted = True

    def _start_terminal(self, managed: ManagedProcess) -> subprocess.Popen[Any] | None:
        if self.presentation != "terminal":
            return None
        reason = ""
        if not os.environ.get("DISPLAY"):
            reason = "DISPLAY is not set"
        elif shutil.which(self.terminal_program) is None:
            reason = f"{self.terminal_program} was not found"
        if reason:
            if self.terminal_fallback_to_log:
                self._warn_terminal_fallback(reason)
                return None
            raise RuntimeError(reason)
        title = managed.spec.terminal_title or managed.name
        viewer = [
            sys.executable,
            "-m",
            "benchmark_eval.infrastructure.log_viewer",
            str(managed.log_path),
            "--done-file",
            str(managed.done_file),
        ]
        if self.keep_terminal_on_failure:
            viewer.append("--keep-on-failure")
        try:
            return subprocess.Popen(
                [self.terminal_program, "--title", title, "--", *viewer],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=self.base_env.copy(),
                start_new_session=True,
            )
        except OSError as exc:
            if not self.terminal_fallback_to_log:
                raise
            self._warn_terminal_fallback(str(exc))
            return None

    def start(
        self,
        spec_or_name: ProcessSpec | str,
        command: list[str] | None = None,
        *,
        workdir: str | Path | None = None,
        env: dict[str, Any] | None = None,
        startup_wait_s: float = 0.0,
    ) -> ManagedProcess:
        if isinstance(spec_or_name, ProcessSpec):
            if command is not None:
                raise TypeError("command must not be supplied with ProcessSpec")
            spec = spec_or_name
        else:
            spec = ProcessSpec(
                name=spec_or_name,
                command=list(command or []),
                workdir=Path(workdir).expanduser().resolve() if workdir else None,
                env={str(key): stringify(value) for key, value in (env or {}).items()},
            )
        spec = self._resolved_spec(spec)
        if not spec.command:
            raise ValueError(f"{spec.name}: command is empty")
        assert spec.log_path is not None
        spec.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = spec.log_path.open("w", encoding="utf-8")
        process_env = self.base_env.copy()
        process_env.update(spec.env)
        try:
            process = subprocess.Popen(
                spec.command,
                cwd=str(spec.workdir) if spec.workdir else None,
                env=process_env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log_handle.close()
            raise
        identity = _proc_identity(process.pid)
        if identity is None:
            process.terminate()
            log_handle.close()
            raise RuntimeError(f"{spec.name}: could not read process identity")
        done_file = spec.log_path.with_suffix(spec.log_path.suffix + ".done.json")
        done_file.unlink(missing_ok=True)
        managed = ManagedProcess(
            spec=spec,
            process=process,
            log_handle=log_handle,
            pid=process.pid,
            pgid=os.getpgid(process.pid),
            proc_start_ticks=identity[0],
            command_summary=identity[1],
            done_file=done_file,
        )
        self.processes.append(managed)
        self._record_start(managed)
        try:
            managed.terminal = self._start_terminal(managed)
            if startup_wait_s > 0:
                time.sleep(startup_wait_s)
            self.require_alive(managed)
        except BaseException:
            self.stop(managed)
            raise
        print(f"started {managed.name}: pid={managed.pid}, scope={spec.scope}, log={managed.log_path}")
        return managed

    @staticmethod
    def require_alive(managed: ManagedProcess) -> None:
        returncode = managed.process.poll()
        if returncode is not None:
            raise RuntimeError(
                f"{managed.name} exited during startup, returncode={returncode}; see {managed.log_path}"
            )

    @staticmethod
    def wait(managed: ManagedProcess, timeout_s: float | None = None) -> int:
        return managed.process.wait(timeout=timeout_s)

    def stop(self, managed: ManagedProcess, *, timeout_s: float = 8.0) -> None:
        process = managed.process
        was_running = process.poll() is None
        if was_running:
            try:
                os.killpg(managed.pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(managed.pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        returncode = process.poll()
        failed = not was_running and returncode not in (0, None)
        managed.log_handle.close()
        if managed.done_file is not None:
            _atomic_json(managed.done_file, {"returncode": returncode, "failed": failed})
        if managed.terminal is not None and not (self.keep_terminal_on_failure and failed):
            if managed.terminal.poll() is None:
                managed.terminal.terminate()
        self._record_stop(managed, returncode)
        if managed in self.processes:
            self.processes.remove(managed)

    def stop_all(self) -> None:
        for managed in reversed(self.processes.copy()):
            self.stop(managed)
