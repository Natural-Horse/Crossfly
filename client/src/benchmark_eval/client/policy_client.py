from __future__ import annotations

import json
import os
import signal
import shlex
import subprocess
import time
from pathlib import Path


def _parse_position(raw: str) -> list[float] | None:
    parts = [part.strip() for part in raw.replace(";", ",").replace(" ", ",").split(",") if part.strip()]
    if len(parts) < 3:
        return None
    return [float(parts[0]), float(parts[1]), float(parts[2])]


def _write_noop_result() -> None:
    result_path = os.environ.get("BENCHMARK_EVAL_RESULT_PATH", "").strip()
    if not result_path:
        return
    start = _parse_position(os.environ.get("BENCHMARK_EVAL_START_POSITION", ""))
    goal = _parse_position(os.environ.get("BENCHMARK_EVAL_GOAL_POSITION", ""))
    final = _parse_position(os.environ.get("BENCHMARK_EVAL_FINAL_POSITION", "")) or goal or start
    path = [item for item in (start, final) if item is not None]
    payload = {
        "mode": "noop",
        "success": True if goal is not None and final is not None else None,
        "start_position": start,
        "goal_position": goal,
        "final_position": final,
        "path": path,
        "instruction": os.environ.get("STARVLA_INSTRUCTION", ""),
        "run_id": os.environ.get("BENCHMARK_EVAL_RUN_ID", ""),
    }
    path_obj = Path(result_path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    path_obj.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote no-op policy result: {path_obj}")


def _timeout_s() -> float:
    raw = os.environ.get("BENCHMARK_POLICY_CLIENT_TIMEOUT_S", "0").strip()
    if not raw:
        return 0.0
    value = float(raw)
    if value < 0:
        raise ValueError("BENCHMARK_POLICY_CLIENT_TIMEOUT_S must be >= 0")
    return value


def _run_external_command(command_text: str) -> int:
    command = shlex.split(command_text)
    timeout_s = _timeout_s()
    print(f"running external policy client: {command_text}")
    if timeout_s <= 0:
        return subprocess.run(command).returncode

    proc = subprocess.Popen(command, start_new_session=True)
    deadline = time.monotonic() + timeout_s
    while proc.poll() is None:
        if time.monotonic() >= deadline:
            print(f"external policy client timed out after {timeout_s:.1f}s; terminating process group")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
                return 124
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                return 124
        time.sleep(0.2)
    return int(proc.returncode or 0)


def main() -> int:
    external_command = os.environ.get("BENCHMARK_POLICY_CLIENT_COMMAND", "").strip()
    if external_command:
        return _run_external_command(external_command)

    if os.environ.get("BENCHMARK_EVAL_NOOP_CLIENT", "0").lower() in ("1", "true", "yes", "on"):
        print("BENCHMARK_EVAL_NOOP_CLIENT=1; policy client no-op")
        print(f"instruction: {os.environ.get('STARVLA_INSTRUCTION', '')}")
        _write_noop_result()
        return 0

    print("BENCHMARK_POLICY_CLIENT_COMMAND is empty; starting automated centroid-compatible client")
    if os.environ.get("BENCHMARK_POLICY_PROTOCOL", "").strip().lower() == "qwenfast":
        from benchmark_eval.client.qwenfast_policy_client import main as navigation_main
    else:
        from benchmark_eval.client.automated_policy_client import main as navigation_main

    return navigation_main()


if __name__ == "__main__":
    raise SystemExit(main())
