"""Independent X500 render-video wiring and strict native-video verification."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import time

from benchmark_common.io import write_json_atomic


def _incomplete_reason(receipt):
    return str(receipt.get("error") or {
        "complete": receipt.get("complete"), "resources_closed": receipt.get("resources_closed"),
        "encoded_frames": receipt.get("encoded_frames"),
        "paired_sim_time_frames": receipt.get("paired_sim_time_frames"),
    })


def video_enabled(value) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError("BENCHMARK_EVAL_RECORD_VIDEO must be a boolean")


def video_output_paths(project, container_project, runtime, environment, *, require_fresh=True):
    """Map only the project mount or one explicitly configured video mount."""
    project, container_project = Path(project).resolve(), Path(container_project)
    raw = environment.get("BENCHMARK_EVAL_RECORD_VIDEO_OUTPUT_DIR", str(Path(runtime)/"eval_video"))
    output = Path(raw).expanduser()
    if not output.is_absolute():
        raise ValueError("Video output directory must be absolute")
    output = output.resolve()
    host_root = environment.get("BENCHMARK_EVAL_VIDEO_HOST_ROOT", "")
    container_root = environment.get("BENCHMARK_EVAL_VIDEO_CONTAINER_ROOT", "")
    if bool(host_root) != bool(container_root):
        raise ValueError("Video host/container allowlist roots must be provided together")
    mounts = []
    if host_root:
        host, container = Path(host_root).expanduser(), Path(container_root)
        if not host.is_absolute() or not container.is_absolute():
            raise ValueError("Video allowlist roots must be absolute")
        mounts.append((host.resolve(), container))
    mounts.append((project, container_project))
    for host, container in mounts:
        try:
            relative = output.relative_to(host)
        except ValueError:
            continue
        if not relative.parts:
            raise ValueError("Video output must be a fresh subdirectory of its allowed root")
        if require_fresh and output.exists():
            raise FileExistsError("Use a fresh video output directory: "+str(output))
        return output, container/relative
    raise ValueError("Video output is outside the project and explicitly allowed video root")


def verify_x500_video_recording(output_dir, *, ffprobe="ffprobe", ffmpeg="ffmpeg"):
    """Decode every actual video frame and compare its PTS to render metadata."""
    output = Path(output_dir)
    receipt = json.loads((output/"recording_receipt.json").read_text())
    if receipt.get("complete") is not True or receipt.get("resources_closed") is not True:
        raise RuntimeError("Native video recording did not finalize: "+_incomplete_reason(receipt))
    if receipt.get("storage_format") != "mp4" or receipt.get("mode") != "actual_sim_time_vfr":
        raise ValueError("Expected native actual-SIM-time MP4 recording")
    rows = {name: [] for name in ("rear", "grasp")}
    with (output/"frames.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("view") not in rows:
                raise ValueError("Unexpected native recording view")
            rows[row["view"]].append(row)
    verified = {}
    for name, frames in rows.items():
        if not frames or len(frames) != receipt["encoded_frames"][name]:
            raise ValueError("Encoded video frame count differs from native render manifest: "+name)
        last_pts, last_reference = None, None
        expected_times = []
        for index, frame in enumerate(frames):
            pts = int(frame["pts"])
            base = Fraction(*frame["time_base"])
            reference = Fraction(*frame["reference_time"])
            stamp = float(frame["sim_time_s"])
            if (frame["frame_index"] != index or base <= 0 or not math.isfinite(stamp)
                    or (last_pts is not None and pts <= last_pts)
                    or (last_reference is not None and reference <= last_reference)):
                raise ValueError("Native render references/PTS must strictly increase: "+name)
            if abs(float(pts*base)-(stamp-float(receipt["epoch_sim_time_s"]))) > float(base)+1e-9:
                raise ValueError("Video PTS differs from the actual render SIM timestamp: "+name)
            expected_times.append(float(pts*base))
            last_pts, last_reference = pts, reference
        path = output/(name+".mp4")
        probe = subprocess.run([
            ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_frames",
            "-show_entries", "stream=codec_name,width,height,nb_read_frames,time_base:frame=best_effort_timestamp_time",
            "-of", "json", str(path),
        ], check=True, capture_output=True, text=True, timeout=300)
        data = json.loads(probe.stdout)
        if len(data.get("streams", [])) != 1:
            raise ValueError("Video must contain one readable video stream: "+name)
        info = data["streams"][0]
        actual_times = [float(frame["best_effort_timestamp_time"]) for frame in data.get("frames", [])]
        if (int(info["nb_read_frames"]) != len(frames) or len(actual_times) != len(frames)
                or [int(info["width"]), int(info["height"])] != receipt["resolution"]):
            raise ValueError("Decoded video dimensions/frame count mismatch: "+name)
        tolerance = max(1e-6, float(Fraction(info["time_base"])))+1e-9
        if any(not math.isfinite(actual) or abs(actual-expected)>tolerance
               for actual, expected in zip(actual_times, expected_times)):
            raise ValueError("Encoded video timestamps differ from actual render samples: "+name)
        subprocess.run([ffmpeg, "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
                       check=True, capture_output=True, text=True, timeout=300)
        verified[name] = {"path": str(path), "decoded_frames": len(frames), "codec": info["codec_name"],
                          "first_pts_s": actual_times[0], "last_pts_s": actual_times[-1],
                          "actual_phases": sorted({frame["phase"] for frame in frames})}
    result = {"complete": True, "source": "native_render_reference_time_and_sim_time",
              "frame_duplication": False, "views": verified, "native_receipt": receipt}
    write_json_atomic(output/"video_verification.json", result)
    return result


def finish_x500_video_recording(runtime_dir, output_dir, *, timeout_s=90., outer_exit_code=0,
                                ffprobe="ffprobe", ffmpeg="ffmpeg"):
    """Request a flush while Kit is alive, then validate files on the real host mount."""
    runtime, output = Path(runtime_dir), Path(output_dir)
    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("Video finalization timeout must be finite and nonnegative")
    write_json_atomic(runtime/"x500_demo_recording_stop.json", {"outer_exit_code": int(outer_exit_code)})
    deadline = time.monotonic()+timeout_s
    receipt_path = output/"recording_receipt.json"
    while True:
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("resources_closed") is not True or receipt.get("complete") is not True:
                raise RuntimeError("Independent X500 video recording failed: "+_incomplete_reason(receipt))
            return verify_x500_video_recording(output, ffprobe=ffprobe, ffmpeg=ffmpeg)
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for independent X500 video flush")
        time.sleep(.1)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("finish", "verify"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--runtime-dir")
    parser.add_argument("--timeout-s", type=float, default=90.)
    parser.add_argument("--outer-exit-code", type=int, default=0)
    args = parser.parse_args()
    if args.operation == "finish":
        if not args.runtime_dir:
            parser.error("finish requires --runtime-dir while Kit remains alive")
        result = finish_x500_video_recording(args.runtime_dir, args.output_dir,
                                            timeout_s=args.timeout_s, outer_exit_code=args.outer_exit_code)
    else:
        result = verify_x500_video_recording(args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
