import argparse

import json

import os

from pathlib import Path

import re

import shlex

import shutil

import signal

import subprocess

import sys

import threading

import time

def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)

def retained(payload):
    return payload.get('evaluation_valid') is True and payload.get('success') is False



def check_space(root, minimum_gb):
    if shutil.disk_usage(root).free < minimum_gb * 1024 ** 3:
        raise RuntimeError('Recording filesystem has insufficient free space: ' + str(root))







def ros_bgr8(message):
    """Decode explicit 8-bit RGB without loading cv_bridge/OpenCV shared libraries."""
    import numpy as np
    if message.encoding not in ('rgb8', 'bgr8', 'rgba8', 'bgra8'):
        raise ValueError('Unsupported ROS RGB encoding: ' + message.encoding)
    channels = 4 if 'a8' in message.encoding else 3
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    pixels = rows[:, :message.width*channels].reshape(message.height, message.width, channels)[:, :, :3]
    if message.encoding.startswith('rgb'):
        pixels = pixels[:, :, ::-1]
    return np.ascontiguousarray(pixels)

def record(args):
    import rospy
    from sensor_msgs.msg import Image

    standalone = True
    destination = args.episode_output
    destination.mkdir(parents=True, exist_ok=False)
    check_space(destination, args.min_free_gb)
    metadata = {'result_path': str(args.result), 'recording_started_at': time.time(), 'sampling': 'independent_live_camera_up_to_5hz_wall_clock', 'playback_fps': 5, 'policy_sampling_unchanged': True, 'topic': args.topic, 'attachment': 'launcher_before_policy_first_frame_gate', 'coverage': 'navigation_pick_carry_place_including_policy_and_manipulation_waits', 'retained': False}
    write_json(destination / 'recording.json', metadata)
    video = destination / 'rgb.pending.mp4'
    stamps_path = destination / 'frames.pending.jsonl'
    encoder_log = (destination / 'encoder.log').open('w')
    stamps = stamps_path.open('w')
    if not standalone:
        from cv_bridge import CvBridge
        bridge = CvBridge()
    lock = threading.Lock()
    encoder = None
    dimensions = None
    count = 0
    last_time = 0.
    errors = []
    stopped = False
    stop_requested = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.set())

    def callback(message):
        nonlocal encoder, dimensions, count, last_time
        with lock:
            now = time.monotonic()
            if stopped or errors or now - last_time < .2:
                return
            try:
                pixels = ros_bgr8(message) if standalone else bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
                height, width = pixels.shape[:2]
                if height % 2 or width % 2:
                    raise ValueError('H264/yuv420p requires even camera dimensions')
                if encoder is None:
                    dimensions = (height, width)
                    encoder = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-n',
                        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
                        '-r', '5', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '2',
                        '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(video)], stdin=subprocess.PIPE,
                        stderr=encoder_log, stdout=subprocess.DEVNULL,
                        env={k: v for k, v in os.environ.items() if k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD')}
                            if standalone else None)
                if dimensions != (height, width):
                    raise ValueError('Camera dimensions changed during trajectory')
                encoder.stdin.write(pixels.tobytes())
                phase_request = None
                available = [path for path in args.phase_request if path.exists()]
                if available:
                    latest = max(available, key=lambda path: path.stat().st_mtime_ns)
                    request = json.loads(latest.read_text())
                    phase_request = {key: request.get(key) for key in ('operation', 'request_id')}
                stamps.write(json.dumps({'frame': count, 'wall_time': time.time(),
                                        'ros_stamp': message.header.stamp.to_sec(), 'ros_sequence': message.header.seq,
                                        'latest_action_request': phase_request}) + '\n')
                stamps.flush()
                count += 1
                last_time = now
                if args.ready_file and not args.ready_file.exists():
                    write_json(args.ready_file, {'first_rgb_wall_time': time.time(), 'pid': os.getpid()})
            except Exception as error:
                errors.append(str(error))

    rospy.init_node('mixed52_failure_video', anonymous=True, disable_signals=True)
    subscriber = rospy.Subscriber(args.topic, Image, callback, queue_size=1, buff_size=2**24)
    print(json.dumps({'recorder_ready': args.pid, 'result': str(args.result)}), flush=True)
    try:
        while not rospy.is_shutdown() and Path('/proc', str(args.pid)).exists():
            if stop_requested.is_set() or (args.stop_file and args.stop_file.exists()):
                break
            if errors:
                raise RuntimeError(errors[-1])
            check_space(destination, args.min_free_gb)
            if (args.stop_file is None and args.result.exists()
                    and time.time() - args.result.stat().st_mtime >= 2):
                break
            time.sleep(.2)
    finally:
        subscriber.unregister()
        with lock:
            stopped = True
            if encoder is not None:
                encoder.stdin.close()
                if encoder.wait(timeout=60) != 0:
                    errors.append('ffmpeg failed; inspect encoder.log')
            stamps.close()
            encoder_log.close()
        saved_stamps = [json.loads(line) for line in stamps_path.read_text().splitlines()]
        intervals = [b['wall_time']-a['wall_time'] for a,b in zip(saved_stamps,saved_stamps[1:])]
        metadata.update(actual_sampling={'intervals_s': intervals,
            'mean_interval_s': sum(intervals)/len(intervals) if intervals else None,
            'max_interval_s': max(intervals) if intervals else None,
            'effective_wall_fps': len(intervals)/sum(intervals) if intervals and sum(intervals)>0 else None,
            'gaps_over_0_5s': sum(dt>.5 for dt in intervals),
            'gap_semantics': 'Observed capture gaps, not proven source frame loss; subscriber samples at up to 5Hz'})
        metadata.update(frames=count, errors=errors, recording_finished_at=time.time())
        write_json(destination / 'recording.json', metadata)
    payload = json.loads(args.result.read_text()) if args.result.exists() else {}
    keep = standalone or retained(payload)
    metadata.update(reason=payload.get('reason'), retained=keep and count > 0 and not errors)
    if keep and (not count or errors):
        write_json(destination / 'recording.json', metadata)
        raise RuntimeError('Valid model failure has no usable recording: ' + str(destination))
    if metadata['retained']:
        video.rename(destination / ('ego.mp4' if standalone else 'rgb.mp4'))
        stamps_path.rename(destination / 'frames.jsonl')
        write_json(destination / 'policy_result.json', payload)
        for name in ('metrics.json', 'status.json'):
            sidecar = args.result.with_name(name)
            if sidecar.exists():
                shutil.copy2(sidecar, destination / name)
    else:
        video.unlink(missing_ok=True)
        stamps_path.unlink(missing_ok=True)
    write_json(destination / 'recording.json', metadata)

    print(json.dumps({'recording_complete': str(destination), **metadata}), flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--episode-output',type=Path,required=True);p.add_argument('--pid',type=int,required=True)
 p.add_argument('--result',type=Path,required=True);p.add_argument('--topic',default='/x500_camera/image/rgb/raw')
 p.add_argument('--ready-file',type=Path);p.add_argument('--stop-file',type=Path);p.add_argument('--phase-request',type=Path,action='append',default=[])
 p.add_argument('--min-free-gb',type=float,default=2.)
 p.set_defaults(publish=None)
 args=p.parse_args();record(args)
