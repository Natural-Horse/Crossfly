"""Bounded JPEG image sequences from the two actual demo render products.

Shares the tested acquisition, timestamp pairing and failure/cleanup protocol
with the optional video recorder. No online video encoding or PyAV dependency.
All actual new paired rendered samples are kept unless the bounded writer
queue is full; dropped samples are counted and are never duplicated.
"""
from __future__ import annotations

import json
import queue
import shutil
import threading
from pathlib import Path

import numpy as np

from x500_demo_recorder import TIME_BASE, X500DemoRecorder


class _ImageWorker:
    def __init__(self, output_dir, quality, queue_frames, max_bytes, reserve_bytes):
        self.output_dir, self.quality = Path(output_dir), int(quality)
        self.max_bytes, self.reserve_bytes = max_bytes, reserve_bytes
        self.queue = queue.Queue(maxsize=queue_frames)
        self.error = None
        self.encoded = {"rear": 0, "grasp": 0}  # Shared lifecycle's completed-output counters.
        self.bytes_written = 0
        self.intervals = {name: {"first_sim_s": None, "last_sim_s": None} for name in self.encoded}
        for name in self.encoded:
            (self.output_dir / name).mkdir()
        self.thread = threading.Thread(target=self._run, name="x500-demo-images", daemon=True)
        self.thread.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError("Demo JPEG image writing failed") from self.error

    def submit_group(self, samples):
        self.check()
        try:
            self.queue.put_nowait(samples)
            return True
        except queue.Full:
            return False

    def submit(self, name, sample):
        return self.submit_group([(name, sample)])

    def _run(self):
        metadata = None
        try:
            import cv2
            metadata = (self.output_dir / "frames.jsonl").open("x", encoding="utf-8")
            while True:
                group = self.queue.get()
                if group is None:
                    break
                encoded_group, rows = [], []
                for name, sample in group:
                    success, jpeg = cv2.imencode(".jpg", np.ascontiguousarray(sample["rgb"][:, :, ::-1]),
                                                [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    if not success:
                        raise RuntimeError("JPEG encoder rejected actual rendered RGB")
                    filename = "%s/%08d.jpg" % (name, self.encoded[name])
                    data = jpeg.tobytes()
                    reference = sample["reference"]
                    rows.append({"view": name, "frame_index": self.encoded[name], "image_path": filename,
                        "image_bytes": len(data), "sim_time_s": sample["sim_time_s"], "pts": sample["pts"],
                        "time_base": [TIME_BASE.numerator, TIME_BASE.denominator],
                        "reference_time": [reference.numerator, reference.denominator],
                        "received_wall_time_ns": sample["received_wall_time_ns"], "phase": sample["phase"]})
                    encoded_group.append((filename, data, name, sample["sim_time_s"]))
                manifest = "".join(json.dumps(row) + "\n" for row in rows)
                next_bytes = sum(len(data) for _, data, _, _ in encoded_group) + len(manifest.encode("utf-8"))
                if self.bytes_written + next_bytes > self.max_bytes:
                    raise RuntimeError("Demo JPEG recording reached its configured disk limit")
                if shutil.disk_usage(self.output_dir).free - next_bytes < self.reserve_bytes:
                    raise RuntimeError("Demo JPEG recording would consume the reserved free disk space")
                for filename, data, name, stamp in encoded_group:
                    path = self.output_dir / filename
                    with path.open("xb") as image:
                        image.write(data)
                    self.encoded[name] += 1
                    interval = self.intervals[name]
                    if interval["first_sim_s"] is None:
                        interval["first_sim_s"] = stamp
                    interval["last_sim_s"] = stamp
                metadata.write(manifest)
                metadata.flush()
                self.bytes_written += next_bytes
        except BaseException as exc:
            self.error = exc
        finally:
            if metadata is not None:
                metadata.close()

    def close(self):
        while self.thread.is_alive():
            self.check()
            try:
                self.queue.put(None, timeout=0.5)
                break
            except queue.Full:
                continue
        self.thread.join(timeout=60)
        if self.thread.is_alive():
            raise RuntimeError("Demo image writer did not finalize within 60 seconds")
        self.check()


class X500DemoImageRecorder(X500DemoRecorder):
    _minimum_pair_interval_us = 0  # Every actual new paired rendered sample.

    def __init__(self, output_dir, enabled=False, quality=95, queue_frames=4,
                 max_output_bytes=8_000_000_000, reserve_free_bytes=4_000_000_000,
                 max_sim_duration_s=3600.0):
        if not isinstance(quality, int) or quality < 1 or quality > 100 or reserve_free_bytes < 0:
            raise ValueError("JPEG quality must be 1..100 and the disk reserve nonnegative")
        super().__init__(output_dir, enabled=enabled, record_grasp_all=True,
            queue_frames=queue_frames, max_output_bytes=max_output_bytes,
            max_sim_duration_s=max_sim_duration_s)
        self.quality, self.reserve_free_bytes = quality, reserve_free_bytes

    def _validate_dependencies(self):
        import cv2
        if not cv2.haveImageWriter(".jpg"):
            raise RuntimeError("This runtime has no JPEG image encoder")

    def _create_worker(self):
        return _ImageWorker(self.output_dir, self.quality, self.queue_frames,
                            self.max_output_bytes, self.reserve_free_bytes)

    def _check_storage_budget(self):
        if self._worker.bytes_written >= self.max_output_bytes:
            raise RuntimeError("Demo JPEG recording reached its configured disk limit")
        if shutil.disk_usage(self.output_dir).free < self.reserve_free_bytes:
            raise RuntimeError("Demo JPEG recording reached its reserved free disk space")

    def _encoding_receipt_fields(self):
        written = dict(self._worker.encoded) if self._worker is not None else {"rear": 0, "grasp": 0}
        intervals = self._worker.intervals if self._worker is not None else {}
        return {"mode": "actual_render_paired_images", "encoder": "cpu_jpeg", "storage_format": "jpeg",
            "jpeg_quality": self.quality, "capture_policy": "every_actual_new_paired_render_sample",
            "written_images": written, "image_directories": {name: str(self.output_dir / name) for name in written},
            "captured_images": dict(self._captured), "accepted_images": dict(self._accepted),
            "queue_dropped_images": dict(self._dropped), "unpaired_images": dict(self._unpaired),
            "manifest_path": str(self.output_dir / "frames.jsonl"), "actual_sim_intervals": intervals,
            "bytes_written": self._worker.bytes_written if self._worker is not None else 0,
            "max_output_bytes": self.max_output_bytes, "reserve_free_bytes": self.reserve_free_bytes,
            "online_video_encoding": False, "minimum_pair_interval_us": self._minimum_pair_interval_us,
            "bitrate_per_view": None}
