"""Bounded, optional recording of two fixed RTX/NuRec demo render products.

Camera poses are owned by x500_demo_cameras. Call configure once, poll from the
Kit update loop, and close on mission completion/failure. PyAV is needed only
when enabled. Images receive their actual SDK rendering SIM time as VFR PTS;
the 30 Hz setting is a sampling ceiling, never an invented frame rate.
"""
from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import queue
import stat
import threading
import time
from fractions import Fraction

import numpy as np

from x500_demo_cameras import GRASP, REAR, RESOLUTION, TARGET_FPS

TIME_BASE = Fraction(1, 1_000_000)


def recording_output_owner(value):
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"uid", "gid"}
            or any(type(value[key]) is not int or not 0 <= value[key] < 2**32-1
                   for key in ("uid", "gid"))):
        raise ValueError("Recording output owner must contain nonnegative integer uid/gid")
    return dict(value)


def assign_recording_output_owner(output_dir, owner):
    """Own only this video leaf and its closed regular files, never linked data."""
    owner = recording_output_owner(owner)
    if owner is None:
        return
    expected = owner["uid"], owner["gid"]
    directory = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in os.listdir(directory):
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Video output must contain only unlinked regular files: " + name)
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                current = os.fstat(descriptor)
                if not stat.S_ISREG(current.st_mode) or current.st_nlink != 1:
                    raise ValueError("Video output file changed type or gained a hard link: " + name)
                if (current.st_uid, current.st_gid) != expected:
                    os.fchown(descriptor, *expected)
                actual = os.fstat(descriptor)
                if (actual.st_uid, actual.st_gid) != expected or not actual.st_mode & stat.S_IWUSR:
                    raise PermissionError("Host must own and be able to write video output: " + name)
            finally:
                os.close(descriptor)
        current = os.fstat(directory)
        if (current.st_uid, current.st_gid) != expected:
            os.fchown(directory, *expected)
        actual = os.fstat(directory)
        required = stat.S_IWUSR | stat.S_IXUSR
        if (actual.st_uid, actual.st_gid) != expected or actual.st_mode & required != required:
            raise PermissionError("Host must own and be able to write the video output directory")
    finally:
        os.close(directory)


def reference_key(reference):
    if not isinstance(reference, dict):
        raise ValueError("Camera has no rendered ReferenceTime")
    numerator = int(reference["referenceTimeNumerator"])
    denominator = int(reference["referenceTimeDenominator"])
    if denominator <= 0 or numerator < 0:
        raise ValueError("Invalid rendered ReferenceTime")
    return Fraction(numerator, denominator)


class FrameTimeline:
    """Validate actual renderer samples and produce monotonically increasing PTS."""
    def __init__(self, epoch_sim_s, target_fps=TARGET_FPS):
        if not math.isfinite(epoch_sim_s) or target_fps <= 0:
            raise ValueError("Recording epoch and sampling rate must be valid")
        self.epoch = float(epoch_sim_s)
        self.period = 1.0 / target_fps
        self.last_reference = None
        self.last_sim_s = None
        self.last_pts = None

    def inspect(self, frame, enforce_sampling_rate=True):
        reference = reference_key(frame["rendering_frame"])
        stamp = float(frame["rendering_time"])
        if not math.isfinite(stamp) or stamp < self.epoch:
            raise ValueError("Rendered SIM time precedes the recording epoch")
        if self.last_reference is not None and reference <= self.last_reference:
            return None
        if self.last_sim_s is not None and stamp < self.last_sim_s:
            raise ValueError("Rendered SIM time moved backwards")
        if enforce_sampling_rate and self.last_sim_s is not None and stamp - self.last_sim_s < self.period - 1e-9:
            return None
        rgb = np.asarray(frame["rgb"])
        if rgb.dtype != np.uint8 or rgb.shape not in (
                (RESOLUTION[1], RESOLUTION[0], 3), (RESOLUTION[1], RESOLUTION[0], 4)):
            raise ValueError("Rendered RGB must be actual uint8 1280x720 RGB/RGBA; got "
                             + str(rgb.shape) + " " + str(rgb.dtype))
        pts = round((stamp - self.epoch) / float(TIME_BASE))
        if self.last_pts is not None and pts <= self.last_pts:
            return None
        return {"reference": reference, "sim_time_s": stamp, "pts": pts,
                "rgb": np.ascontiguousarray(rgb[:, :, :3]).copy()}

    def commit(self, sample):
        self.last_reference = sample["reference"]
        self.last_sim_s = sample["sim_time_s"]
        self.last_pts = sample["pts"]


class _RenderedCameraFrame:
    """The installed Isaac Camera SDK acquisition protocol without its xform wrapper.

    Camera's BaseSensor resets xform ops by default, so it must not wrap the
    demo manager's matrix-op cameras. Only annotators on the existing product
    are owned here. See isaacsim.sensors.camera.Camera._data_acquisition_callback.
    """
    def __init__(self, render_product_path):
        import omni.graph.core as og
        import omni.replicator.core as rep
        import omni.usd
        from omni.syntheticdata import _syntheticdata
        from isaacsim.core.nodes.bindings import _isaacsim_core_nodes

        self.path = render_product_path
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.reference = rep.AnnotatorRegistry.get_annotator("ReferenceTime")
        self.rgb.attach([self.path])
        self.reference.attach([self.path])
        self._controller = og.Controller()
        self._pipeline = self._controller.graph("/Render/PostProcess/SDGPipeline")
        self._sdg = _syntheticdata.acquire_syntheticdata_interface()
        self._clock = _isaacsim_core_nodes.acquire_interface()
        self._frame = {}
        self._error = None
        self._subscription = omni.usd.get_context().get_rendering_event_stream().create_subscription_to_pop_by_type(
            int(omni.usd.StageRenderingEventType.NEW_FRAME), self._acquire,
            name="x500.demo.rendered_frame:" + str(self.path), order=1000)

    def _acquire(self, event):
        try:
            parsed = self._sdg.parse_rendered_simulation_event(
                event.payload["product_path_handle"], event.payload["results"])
            if parsed[0] != self.path:
                return
            self._controller.evaluate_sync(graph_id=self._pipeline)
            reference = self.reference.get_data()
            rgb = self.rgb.get_data()
            # An attached SDG annotator initially exposes an empty array while
            # paused/before its first produced image. It is not a rendered frame.
            if np.asarray(rgb).size == 0 and not self._frame:
                return
            if np.asarray(rgb).size == 0:
                raise ValueError('Demo RGB became empty after its first rendered image')
            sim_time = self._clock.get_sim_time_at_time(
                (reference["referenceTimeNumerator"], reference["referenceTimeDenominator"]))
            self._frame = {"rendering_frame": dict(reference), "rendering_time": float(sim_time),
                           "rgb": rgb, "received_wall_time_ns": time.time_ns()}
        except BaseException as exc:
            self._error = exc

    def get_current_frame(self):
        if self._error is not None:
            raise RuntimeError("Demo render-product acquisition failed: " + str(self.path)) from self._error
        return self._frame

    def pause(self):
        self._subscription = None

    def destroy(self):
        self.pause()
        self.rgb.detach([self.path])
        self.reference.detach([self.path])


class _RawRGBWriter:
    """Lossless, sampled copies of the very same accepted SDK RGB pixels."""
    def __init__(self, output_dir, interval_s):
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("Raw RGB sampling interval must be finite and positive")
        self.output_dir, self.interval_s = Path(output_dir), float(interval_s)
        self.saved = {"rear": 0, "grasp": 0}
        self.last_sim_s = {name: None for name in self.saved}

    def write(self, name, sample):
        stamp = sample['sim_time_s']
        last = self.last_sim_s[name]
        if last is not None and stamp-last < self.interval_s-1e-9:
            return {}
        import av
        rgb = sample['rgb']
        filename = '%s_rgb_%06d.png' % (name, self.saved[name])
        codec=av.CodecContext.create('png','w')
        codec.width,codec.height=rgb.shape[1],rgb.shape[0]
        codec.pix_fmt='rgb24'
        codec.time_base=TIME_BASE
        codec.options={'compression_level':'1'}
        frame=av.VideoFrame.from_ndarray(rgb,format='rgb24')
        frame.pts=0
        packets=list(codec.encode(frame))+list(codec.encode(None))
        if len(packets)!=1:
            raise RuntimeError('Expected one complete lossless PNG packet per RGB sample')
        with (self.output_dir/filename).open('xb') as stream:
            stream.write(bytes(packets[0]))
        self.saved[name] += 1
        self.last_sim_s[name] = stamp
        return {'rgb_png_filename': filename, 'source_rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
                'source_rgb_format': 'uint8_rgb24', 'source_rgb_shape': list(rgb.shape)}


class _VideoWorker:
    def __init__(self, output_dir, bitrate, queue_frames, record_rgb=False, rgb_interval_s=.2):
        self.output_dir = output_dir
        self.bitrate = bitrate
        self.queue = queue.Queue(maxsize=queue_frames)
        self.error = None
        self.encoded = {"rear": 0, "grasp": 0}
        self.rgb_writer = _RawRGBWriter(output_dir, rgb_interval_s) if record_rgb else None
        self.thread = threading.Thread(target=self._run, name="x500-demo-video", daemon=True)
        self.thread.start()

    def submit(self, name, sample):
        return self.submit_group([(name, sample)])

    def submit_group(self, samples):
        """A paired group is accepted or dropped together; no one-sided queue admission."""
        self.check()
        try:
            self.queue.put_nowait(samples)
            return True
        except queue.Full:
            return False

    def check(self):
        if self.error is not None:
            raise RuntimeError("Demo video encoding failed") from self.error

    def _run(self):
        containers, streams = {}, {}
        metadata = None
        try:
            import av
            metadata = (self.output_dir / "frames.jsonl").open("x", encoding="utf-8")
            for name in self.encoded:
                container = av.open(str(self.output_dir / (name + ".mp4")), "w")
                stream = container.add_stream("libx264", rate=TARGET_FPS)
                stream.width, stream.height = RESOLUTION
                stream.pix_fmt = "yuv420p"
                stream.bit_rate = self.bitrate
                stream.time_base = TIME_BASE
                stream.codec_context.time_base = TIME_BASE
                stream.codec_context.max_b_frames = 0
                stream.codec_context.thread_count = 2
                stream.options = {"preset": "veryfast", "tune": "zerolatency",
                                  "crf": "21", "maxrate": str(self.bitrate),
                                  "bufsize": str(self.bitrate * 2)}
                containers[name], streams[name] = container, stream
            while True:
                item = self.queue.get()
                if item is None:
                    break
                for name, sample in item:
                    frame = av.VideoFrame.from_ndarray(sample["rgb"], format="rgb24")
                    frame.pts, frame.time_base = sample["pts"], TIME_BASE
                    for packet in streams[name].encode(frame):
                        containers[name].mux(packet)
                    reference = sample["reference"]
                    raw_rgb = self.rgb_writer.write(name, sample) if self.rgb_writer is not None else {}
                    metadata.write(json.dumps({"view": name, "frame_index": self.encoded[name],
                        "sim_time_s": sample["sim_time_s"], "pts": sample["pts"],
                        "time_base": [TIME_BASE.numerator, TIME_BASE.denominator],
                        "reference_time": [reference.numerator, reference.denominator],
                        "received_wall_time_ns": sample["received_wall_time_ns"],
                        "phase": sample["phase"], **raw_rgb}) + "\n")
                    self.encoded[name] += 1
                metadata.flush()
            for name, stream in streams.items():
                for packet in stream.encode(None):
                    containers[name].mux(packet)
        except BaseException as exc:
            self.error = exc
        finally:
            for container in containers.values():
                try:
                    container.close()
                except BaseException as exc:
                    if self.error is None:
                        self.error = exc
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
            raise RuntimeError("Demo encoder did not finalize within 60 seconds")
        self.check()


class X500DemoRecorder:
    _minimum_pair_interval_us = round(1_000_000 / TARGET_FPS)

    def __init__(self, output_dir, enabled=False, record_grasp_all=True,
                 bitrate_per_view=4_000_000, queue_frames=4,
                 max_sim_duration_s=3600.0, max_output_bytes=2_000_000_000, output_owner=None,
                 record_rgb=False, rgb_interval_s=.2):
        self.output_dir = Path(output_dir)
        self.output_owner = recording_output_owner(output_owner)
        self.enabled = bool(enabled)
        self.record_grasp_all = bool(record_grasp_all)
        if not math.isfinite(rgb_interval_s) or rgb_interval_s <= 0:
            raise ValueError("Raw RGB sampling interval must be finite and positive")
        self.record_rgb, self.rgb_interval_s = bool(record_rgb), float(rgb_interval_s)
        if bitrate_per_view <= 0 or queue_frames < 1 or queue_frames > 16:
            raise ValueError("Demo bitrate/queue bounds must be positive; queue <= 16")
        if not math.isfinite(max_sim_duration_s) or max_sim_duration_s <= 0 or max_output_bytes <= 0:
            raise ValueError("Demo duration and file-size limits must be positive")
        self.bitrate, self.queue_frames = int(bitrate_per_view), int(queue_frames)
        self.max_sim_duration_s, self.max_output_bytes = max_sim_duration_s, max_output_bytes
        self._configured = False
        self._closed = False
        self._window = None
        self._sensors = {}
        self._viewports = {}
        self._worker = None
        self._timelines = {}
        self._epoch = None
        self._last_pair_pts = None
        self._pairs = 0
        self._same_reference_pairs = 0
        self._pending = {"rear": {}, "grasp": {}}
        self._unpaired = {"rear": 0, "grasp": 0}
        self._dropped = {"rear": 0, "grasp": 0}
        self._accepted = {"rear": 0, "grasp": 0}
        self._captured = {"rear": 0, "grasp": 0}
        self._receipt = None
        self._recording_error = None

    def _remember_error(self, exc):
        if self._recording_error is None:
            self._recording_error = exc

    def _validate_dependencies(self):
        import av
        av.codec.Codec("libx264", "w")
        if self.record_rgb:
            av.codec.Codec('png','w')

    def _create_worker(self):
        return _VideoWorker(self.output_dir, self.bitrate, self.queue_frames,
                            record_rgb=self.record_rgb, rgb_interval_s=self.rgb_interval_s)

    def _check_storage_budget(self):
        size = sum(path.stat().st_size for path in self.output_dir.iterdir() if path.is_file())
        if size >= self.max_output_bytes:
            raise RuntimeError("Demo recording reached its configured disk limit")

    def _encoding_receipt_fields(self):
        writer = getattr(self._worker, 'rgb_writer', None)
        return {"mode": "actual_sim_time_vfr", "encoder": "cpu_libx264",
                "bitrate_per_view": self.bitrate, "storage_format": "mp4",
                "record_rgb": self.record_rgb, "rgb_interval_s": self.rgb_interval_s,
                "rgb_png_frames": dict(writer.saved) if writer is not None else {"rear": 0, "grasp": 0},
                "rgb_source": "same_accepted_sdk_rgb_pixels" if self.record_rgb else None}

    def configure(self, main_viewport_api):
        if not self.enabled:
            return
        if self._configured or self._closed:
            raise RuntimeError("Demo recorder can be configured once")
        # Fail before changing any viewport if its isolated encoder dependency is absent.
        try:
            self._validate_dependencies()
        except BaseException as exc:
            self._remember_error(exc)
            raise
        from omni.kit.viewport.window import ViewportWindow
        if self.output_dir.exists():
            raise FileExistsError("Use a fresh demo recording directory: " + str(self.output_dir))
        self.output_dir.mkdir(parents=True)
        try:
            self._window = ViewportWindow("X500 Grasp Demo", width=640, height=360,
                                          usd_context_name=main_viewport_api.usd_context_name)
            self._viewports = {"rear": main_viewport_api, "grasp": self._window.viewport_api}
            for name, spec in (("rear", REAR), ("grasp", GRASP)):
                api = self._viewports[name]
                if not api.stage.GetPrimAtPath(spec.prim_path).IsValid():
                    raise ValueError("Configure demo camera poses first: " + spec.prim_path)
                api.freeze_frame, api.updates_enabled = False, True
                api.camera_path, api.resolution = spec.prim_path, RESOLUTION
                api.fill_frame = False
            self._worker = self._create_worker()
            self._configured = True
        except BaseException as exc:
            self._remember_error(exc)
            self.close()
            raise

    def poll(self, phase="", grasp_active=False):
        """Read only completed camera frames; SIM timestamps come from SDK rendering_time."""
        if not self.enabled:
            return
        if self._closed:
            raise RuntimeError("Demo recorder is already closed")
        if self._recording_error is not None:
            raise self._recording_error
        try:
            return self._poll(phase, grasp_active)
        except BaseException as exc:
            self._remember_error(exc)
            raise

    def _poll(self, phase, grasp_active):
        if not self._configured or self._closed:
            raise RuntimeError("Configure a live demo recorder before polling")
        self._worker.check()
        if not self._sensors:
            paths = {name: api.render_product_path for name, api in self._viewports.items()}
            # A new viewport may need its first UI render to create its product.
            if not all(paths.values()):
                return
            if paths["rear"] == paths["grasp"]:
                raise RuntimeError("Two demo views must have independent render products")
            for name, path in paths.items():
                self._sensors[name] = _RenderedCameraFrame(path)
        self._check_storage_budget()
        frames = {}
        for name, sensor in self._sensors.items():
            api = self._viewports[name]
            expected = REAR.prim_path if name == "rear" else GRASP.prim_path
            if str(api.camera_path) != expected or tuple(api.resolution) != RESOLUTION:
                raise RuntimeError("Demo viewport camera/resolution changed during recording: " + name)
            frame = sensor.get_current_frame()
            if isinstance(frame.get("rendering_frame"), dict) and frame.get("rgb") is not None:
                frames[name] = frame
        if self._epoch is None:
            if len(frames) < 2:
                return
            self._epoch = min(float(frame["rendering_time"]) for frame in frames.values())
            self._timelines = {name: FrameTimeline(self._epoch) for name in self._sensors}
        pair_active = self.record_grasp_all or grasp_active
        for name, frame in frames.items():
            if name == "grasp" and not pair_active:
                continue
            sample = self._timelines[name].inspect(frame, enforce_sampling_rate=not pair_active)
            if sample is None:
                continue
            if sample["sim_time_s"] - self._epoch > self.max_sim_duration_s:
                raise RuntimeError("Demo recording reached its configured SIM duration limit")
            sample["received_wall_time_ns"] = frame["received_wall_time_ns"]
            sample["phase"] = str(phase)
            self._captured[name] += 1
            self._timelines[name].commit(sample)
            if pair_active:
                self._pending[name][sample["pts"]] = sample
            elif self._worker.submit(name, sample):
                self._accepted[name] += 1
            else:
                self._dropped[name] += 1
        if pair_active:
            # Pair by actual rendered SIM time at the encoded 1 microsecond time base.
            # ReferenceTime identifiers are preserved, but different products need
            # not expose equal identifiers to represent the same physical instant.
            common = sorted(set(self._pending["rear"]) & set(self._pending["grasp"]))
            for pts in common:
                group = [(name, self._pending[name].pop(pts)) for name in ("rear", "grasp")]
                if self._last_pair_pts is not None and pts - self._last_pair_pts < self._minimum_pair_interval_us:
                    continue
                if self._worker.submit_group(group):
                    for name, _sample in group:
                        self._accepted[name] += 1
                    self._pairs += 1
                    if group[0][1]["reference"] == group[1][1]["reference"]:
                        self._same_reference_pairs += 1
                    self._last_pair_pts = pts
                else:
                    for name, _sample in group:
                        self._dropped[name] += 1
            for name, pending in self._pending.items():
                while len(pending) > 4:
                    pending.pop(min(pending))
                    self._unpaired[name] += 1
        else:
            for name, pending in self._pending.items():
                self._unpaired[name] += len(pending)
                pending.clear()

    def close(self):
        if self._closed:
            return self._receipt
        self._closed = True
        failure = self._recording_error
        cleanup_failed = False
        try:
            if self._worker is not None:
                self._worker.close()
        except BaseException as exc:
            if failure is None:
                failure = exc
        finally:
            for sensor in self._sensors.values():
                for cleanup in (sensor.pause, sensor.destroy):
                    try:
                        cleanup()
                    except BaseException as exc:
                        cleanup_failed = True
                        if failure is None:
                            failure = exc
            if self._window is not None:
                try:
                    self._window.destroy()
                except BaseException as exc:
                    cleanup_failed = True
                    if failure is None:
                        failure = exc
        encoded = dict(self._worker.encoded) if self._worker is not None else dict(self._accepted)
        for name, pending in self._pending.items():
            self._unpaired[name] += len(pending)
            pending.clear()
        self._receipt = {"enabled": self.enabled, "configured": self._configured,
            "complete": failure is None and (not self.enabled or (all(encoded.values()) and self._pairs > 0)),
            "resources_closed": not cleanup_failed and (self._worker is None or not self._worker.thread.is_alive()),
            "mode": "actual_sim_time_vfr", "target_sampling_fps": TARGET_FPS,
            "resolution": list(RESOLUTION), "epoch_sim_time_s": self._epoch,
            "encoded_frames": encoded, "accepted_frames": dict(self._accepted),
            "captured_frames": dict(self._captured),
            "queue_dropped_frames": dict(self._dropped), "paired_reference_frames": self._same_reference_pairs,
            "paired_sim_time_frames": self._pairs, "unpaired_frames": dict(self._unpaired),
            "pairing_time_base_s": float(TIME_BASE),
            "record_grasp_all": self.record_grasp_all, "encoder": "cpu_libx264",
            "bitrate_per_view": self.bitrate, "queue_frames": self.queue_frames,
            "error": str(failure) if failure is not None else None,
            "error_type": type(failure).__name__ if failure is not None else None}
        self._receipt.update(self._encoding_receipt_fields())
        if self.output_dir.is_dir() and self.enabled:
            try:
                if self.output_owner is not None:
                    assign_recording_output_owner(self.output_dir, self.output_owner)
                    self._receipt["output_owner"] = dict(self.output_owner)
                receipt_path = self.output_dir / "recording_receipt.json"
                temporary = receipt_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(self._receipt, indent=2) + "\n", encoding="utf-8")
                if self.output_owner is not None:
                    assign_recording_output_owner(self.output_dir, self.output_owner)
                temporary.replace(receipt_path)
            except BaseException as exc:
                if failure is None:
                    failure = exc
                self._receipt.update(complete=False, error=str(failure), error_type=type(failure).__name__)
        if failure is not None:
            self._remember_error(failure)
            raise failure
        return self._receipt
