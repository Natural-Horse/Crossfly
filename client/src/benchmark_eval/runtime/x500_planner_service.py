"""Run the existing X500 planner transport with explicit two-repository paths.

The operation mailbox belongs to the evaluation, while native planner source
and assets stay in the X500 repository. Neither repository is copied or patched.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import signal
import sys
import threading


def _within(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class EvaluationPaths:
    def __init__(self, project_root, backend_root, container_project_root, container_backend_root, model_state_file):
        self.project_root = Path(project_root).resolve()
        self.host_root = Path(backend_root).resolve()
        self.project_container_root = Path(container_project_root)
        self.container_root = Path(container_backend_root)
        if not all(p.is_absolute() for p in (self.project_container_root, self.container_root)):
            raise ValueError("container mount paths must be absolute")
        self.runtime = self.to_host(model_state_file).parent
        if not _within(self.runtime, self.project_root):
            raise ValueError("evaluation runtime must stay inside its project")
        self.allowed_runtime = self.runtime
        self.eval_assisted_enabled = True

    def to_host(self, value):
        path = Path(value)
        if not path.is_absolute():
            raise ValueError("native planner paths must be absolute")
        for container, host in ((self.container_root, self.host_root), (self.project_container_root, self.project_root)):
            if _within(path, container):
                path = host / path.relative_to(container)
                break
        path = path.resolve()
        if not any(_within(path, root) for root in (self.project_root, self.host_root)):
            raise ValueError(f"path escapes the configured repositories: {path}")
        return path

    def require_runtime(self, path):
        path = Path(path).resolve()
        if not _within(path, self.allowed_runtime):
            raise ValueError("native planner protocol paths must stay inside the evaluation runtime")
        return path

    def runtime_path(self, value):
        return self.require_runtime(self.to_host(value))

    def to_container(self, path):
        path = Path(path).resolve()
        for host, container in ((self.host_root, self.container_root), (self.project_root, self.project_container_root)):
            if _within(path, host):
                return str(container / path.relative_to(host))
        raise ValueError(f"path escapes the configured repositories: {path}")


class ArmOnlyPublisher:
    def publish(self, payload):
        raise RuntimeError('EGO goals are disabled in relative-navigation arm-only service')

    def close(self):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "backend-root", "container-project-root", "container-backend-root", "model-state-file", "container", "planner-python"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument('--arm-only', action='store_true')
    args = parser.parse_args(argv)
    paths = EvaluationPaths(args.project_root, args.backend_root, args.container_project_root, args.container_backend_root, args.model_state_file)
    paths.runtime.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(paths.host_root / "backend"))
    bridge = importlib.import_module("x500_grasp_service")
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    import fcntl
    import rospy
    with (paths.runtime / ".x500_grasp_service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rospy.init_node("benchmark_x500_planner", anonymous=True, disable_signals=True)
        publisher = ArmOnlyPublisher() if args.arm_only else bridge.EgoPublisher(paths, stop)
        service = bridge.GraspService(paths, publisher, stop, args.container, args.planner_python)
        try:
            service.run()
        finally:
            try:
                service.stop_worker()
            finally:
                publisher.close()
                rospy.signal_shutdown("evaluation X500 planner stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
