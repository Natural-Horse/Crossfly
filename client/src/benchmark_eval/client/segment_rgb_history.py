"""OFT pickup-split initial/t-10/current RGB; no map or completed-subtask images."""
from collections import deque
import hashlib
import json
from pathlib import Path
import numpy as np


class SegmentRGBHistory:
    def __init__(self, audit_path, offset=10):
        self.audit_path = Path(audit_path)
        self.offset = offset
        self.reset_segment()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def reset_segment(self):
        self.initial = None
        self.frames = deque(maxlen=self.offset+1)
        self.count = 0

    def capture(self, seq, rgb, *, ros_stamp, capture_kind):
        item = (int(seq), float(ros_stamp), np.asarray(rgb, dtype=np.uint8).copy())
        if self.initial is None:
            self.initial = item
            self.frames.append(item)
        elif capture_kind == 'action_waypoint':
            self.frames.append(item)
            self.count += 1
        with self.audit_path.open('a') as stream:
            stream.write(json.dumps({'event': 'frame', 'seq': int(seq), 'ros_stamp': float(ros_stamp),
                                     'capture_kind': capture_kind, 'executed_step': self.count,
                                     'sha256_rgb_array': hashlib.sha256(item[2].tobytes()).hexdigest()})+'\n')

    def features_through(self, seq):
        return None

    def observation(self, current):
        if self.initial is None:
            raise RuntimeError('Segment history has no initial observation')
        earlier = self.frames[0] if len(self.frames) == self.offset+1 else self.initial
        return {'rgb_frames': [self.initial[2].copy(), earlier[2].copy(), current.copy()],
                'rgb_frame_identity': ['init_frame', 'history_frame', 'current_frame']}
