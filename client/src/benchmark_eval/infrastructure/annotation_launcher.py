from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_CONTAINER_PROJECT_ROOT = "/workspace/CrossFly"
DEFAULT_SOCKET_PORT = 8226


class IsaacSimUnresponsiveError(RuntimeError):
    """The Code Editor port accepted a connection but Kit did not answer it."""


def run(
    command: list[str],
    *,
    check: bool = True,
    capture: bool = False,
    log: bool = True,
) -> subprocess.CompletedProcess[str]:
    if log:
        print("+ " + " ".join(shlex.quote(item) for item in command))
    return subprocess.run(
        command,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def docker_container_exists(name: str) -> bool:
    proc = run(["docker", "ps", "-a", "--format", "{{.Names}}"], check=False, capture=True)
    return name in (proc.stdout or "").splitlines()


def docker_container_running(name: str) -> bool:
    proc = run(["docker", "ps", "--format", "{{.Names}}"], check=False, capture=True)
    return name in (proc.stdout or "").splitlines()


def ensure_isaac_sim_running(container: str, *, dry_run: bool) -> None:
    if dry_run:
        print(f"dry-run: would ensure docker container is running: {container}")
        return
    if not docker_container_exists(container):
        raise RuntimeError(f"找不到 Docker 容器: {container}")
    if not docker_container_running(container):
        run(["docker", "start", container])


def _kit_pids(container: str) -> list[int]:
    """Return only real Kit PIDs, never the shell used for the probe.

    The executable path is intentionally exact.  This is used by stale-app
    recovery, so matching a broad ``isaac-sim`` command could terminate a
    bridge, a helper, or an unrelated process in the shared container.
    """
    proc = run(
        ["docker", "exec", container, "bash", "-lc", "ps -eo pid=,args="],
        check=False,
        capture=True,
        log=False,
    )
    pids: list[int] = []
    for line in (proc.stdout or "").splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2:
            continue
        try:
            pid = int(fields[0])
        except ValueError:
            continue
        executable = fields[1].split(None, 1)[0]
        if executable == "/isaac-sim/kit/kit":
            pids.append(pid)
    return pids


def start_isaac_sim_app(container: str, *, dry_run: bool, headless: bool = False) -> None:
    # Use the same exact executable matcher as stale-app recovery.  This
    # avoids treating a helper shell/python process as a healthy Kit app.
    active_pids = [] if dry_run else _kit_pids(container)
    if active_pids:
        print("Isaac Sim App already running: Kit pid(s)", active_pids)
        return
    headless_arg = "--headless " if headless else ""
    socket_port = int(os.environ.get("BENCHMARK_ISAACSIM_SOCKET_PORT", DEFAULT_SOCKET_PORT))
    command = (
        f"cd /isaac-sim && exec nohup ./isaac-sim.sh --allow-root {headless_arg}"
        "--enable isaacsim.code_editor.vscode "
        f'--/exts/isaacsim.code_editor.vscode/host="127.0.0.1" --/exts/isaacsim.code_editor.vscode/port={socket_port} '
        "> /tmp/benchmark_collect_isaacsim.log 2>&1"
    )
    if dry_run:
        print(f"dry-run: docker exec -d {container} bash -lc {command!r}")
        return
    run(["docker", "exec", "-d", container, "bash", "-lc", command])


def stop_isaac_sim_app(container: str, *, timeout_s: float = 8.0, dry_run: bool = False) -> None:
    """Stop exact Kit processes after an explicit unresponsive-app probe.

    This function is deliberately not called during normal cleanup: an eval
    run must not stop an Isaac App owned by another session.  Its caller has
    already established the stronger condition that the Code Editor socket is
    connectable but Kit cannot execute code.
    """
    if dry_run:
        print(f"dry-run: would stop exact Kit processes in {container}")
        return
    pids = _kit_pids(container)
    if not pids:
        print(f"Isaac Sim stale-app recovery: no exact Kit process found in {container}")
        return
    print(f"Isaac Sim stale-app recovery: terminating Kit pid(s) {pids}")
    for pid in pids:
        run(["docker", "exec", container, "kill", "-TERM", str(pid)], check=False)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        remaining = _kit_pids(container)
        if not remaining:
            return
        time.sleep(0.5)

    remaining = _kit_pids(container)
    if remaining:
        print(f"Isaac Sim stale-app recovery: force-killing exact Kit pid(s) {remaining}")
        for pid in remaining:
            run(["docker", "exec", container, "kill", "-KILL", str(pid)], check=False)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and _kit_pids(container):
            time.sleep(0.25)
    remaining = _kit_pids(container)
    if remaining:
        raise RuntimeError(f"failed to stop stale Isaac Sim Kit process(es): {remaining}")


def restart_isaac_sim_app(
    container: str,
    port: int,
    socket_ready_timeout_s: float,
    *,
    dry_run: bool,
    headless: bool = False,
) -> None:
    """Recover one stale Kit instance and wait for its fresh socket."""
    stop_isaac_sim_app(container, dry_run=dry_run)
    start_isaac_sim_app(container, dry_run=dry_run, headless=headless)
    wait_for_socket(container, port, socket_ready_timeout_s, dry_run=dry_run)


def pin_kit_latency_threads(container: str, cpu_list: str, *, dry_run: bool) -> list[int]:
    """Keep the Kit app and asynchronous render threads on selected CPUs."""
    selected = str(cpu_list).strip()
    if not selected:
        return []
    if dry_run:
        print(f"dry-run: would pin Kit latency threads in {container} to CPU(s) {selected}")
        return []
    pinned: list[int] = []
    for pid in _kit_pids(container):
        proc = run(
            ["docker", "exec", container, "ps", "-T", "-p", str(pid), "-o", "spid=,comm="],
            check=False,
            capture=True,
            log=False,
        )
        for line in (proc.stdout or "").splitlines():
            fields = line.strip().split(None, 1)
            if not fields:
                continue
            try:
                tid = int(fields[0])
            except ValueError:
                continue
            name = fields[1].strip() if len(fields) > 1 else ""
            if tid != pid and "Render Async" not in name:
                continue
            result = run(
                ["docker", "exec", container, "taskset", "-pc", selected, str(tid)],
                check=False,
                capture=True,
            )
            if result.returncode == 0:
                pinned.append(tid)
    print(f"Kit latency thread affinity: cpu={selected}, tid(s)={pinned}")
    return pinned


def wait_for_socket(container: str, port: int, timeout_s: float, *, dry_run: bool) -> None:
    if dry_run:
        print(f"dry-run: would wait for Isaac Sim socket 127.0.0.1:{port} in {container}")
        return
    deadline = time.time() + timeout_s
    consecutive_successes = 0
    while time.time() < deadline:
        proc = run(
            ["docker", "exec", container, "bash", "-lc", f": > /dev/tcp/127.0.0.1/{port}"],
            check=False,
            capture=True,
        )
        if proc.returncode == 0:
            consecutive_successes += 1
            # The Code Editor listener can briefly accept connections while
            # Kit is still starting and then be recreated. Require a stable
            # listener before injecting stage code.
            if consecutive_successes >= 3:
                return
        else:
            consecutive_successes = 0
        time.sleep(1)
    diagnostic = run(
        ["docker", "exec", container, "bash", "-lc", "tail -n 80 /tmp/benchmark_collect_isaacsim.log 2>/dev/null || true"],
        check=False,
        capture=True,
    )
    raise TimeoutError(
        f"Isaac Sim Code Editor socket 未就绪: 127.0.0.1:{port}\n"
        f"最近 Isaac Sim 日志:\n{(diagnostic.stdout or '').strip()}"
    )


def run_code_via_socket_stdin(container: str, port: int, source: str, timeout_s: float, *, dry_run: bool) -> None:
    if dry_run:
        print("dry-run: would execute source in Isaac Sim socket:")
        print(source)
        return
    payload = json.dumps(source)
    script = f"""
import json
import socket
import sys

source = json.loads({payload!r})
port = int({port})
timeout = float({timeout_s})

with socket.create_connection(("127.0.0.1", port), timeout=10.0) as sock:
    sock.settimeout(timeout)
    sock.sendall(source.encode("utf-8"))
    chunks = []
    while True:
        data = sock.recv(65536)
        if not data:
            break
        chunks.append(data)
reply_raw = b"".join(chunks).decode("utf-8")
print(reply_raw)
reply = json.loads(reply_raw) if reply_raw else {{}}
sys.exit(0 if reply.get("status") == "ok" else 1)
"""
    print(f"+ docker exec -i {container} /isaac-sim/python.sh -")
    proc = subprocess.run(
        ["docker", "exec", "-i", container, "bash", "-lc", f"/usr/bin/timeout {int(timeout_s) + 5}s /isaac-sim/python.sh -"],
        input=script,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(proc.stdout or "")
    if proc.returncode != 0:
        output = proc.stdout or ""
        if proc.returncode == 124 or "TimeoutError" in output or "timed out" in output.lower():
            raise IsaacSimUnresponsiveError(
                "Isaac Sim Code Editor port is connectable, but Kit did not "
                f"respond within {timeout_s:.1f}s on {container}:{port}; "
                "the Isaac App may be stale or hung. Stop/restart the Isaac "
                "App manually before retrying; no automatic kill was performed."
            )
        raise subprocess.CalledProcessError(proc.returncode, "docker exec /isaac-sim/python.sh")


def to_container_path(raw_path: str, project_root: Path, container_project_root: str) -> str:
    if not raw_path:
        return ""
    if raw_path.startswith(container_project_root + "/"):
        return raw_path
    if raw_path.startswith(("omniverse://", "http://", "https://", "file:")):
        return raw_path
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (project_root / path).resolve()
    else:
        path = path.resolve()
    project_root = project_root.resolve()
    try:
        rel = path.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"路径不在项目目录内，无法转换到容器路径: {path}") from exc
    return f"{container_project_root}/{rel.as_posix()}"















