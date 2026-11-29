"""Native old-agent client subtask progress; returns language, never keyframes/poses."""
import argparse
import json
import math
from pathlib import Path
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from benchmark_eval.client.relative_grounding_policy_client import load_calibration
from benchmark_eval.client.two_segment_input import split_two_segment_instruction



def clauses(text):
    # Exact native QwenFastPolicyClient._instruction_clauses rule.
    parts = re.split(r'[,.;]\s*(?:then\s+)?|\bthen\s+', text, flags=re.IGNORECASE)
    return [p.strip()[0].upper()+p.strip()[1:]+'.' for p in parts if p.strip()]


def rotation(q):
    x,y,z,w = np.asarray(q, dtype=float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


class SubtaskProgress:
    def __init__(self, path):
        path = Path(path)
        spec = json.loads(path.read_text())
        self.steps = []
        for index, w in enumerate(spec['waypoints']):
            if w['role'] not in ('turn', 'move'):
                continue
            yaw = w.get('turn_end_yaw_rad')
            if w['role'] == 'turn' and yaw is None:
                raise ValueError('Public evaluation annotations require turn_end_yaw_rad')
            self.steps.append(dict(role=w['role'], position=np.asarray(w['position']),
                                   yaw=w.get('yaw_rad') if yaw is None else yaw))
        moves = [i for i, w in enumerate(self.steps) if w['role'] == 'move']
        grasp = np.asarray(spec['targets']['grasp_object_position'])
        self.split = min(moves, key=lambda i: np.linalg.norm(self.steps[i]['position']-grasp))+1
        instructions = split_two_segment_instruction(spec['instruction'])
        for start, end, instruction in ((0, self.split, instructions[0]), (self.split, len(self.steps), instructions[1])):
            text = clauses(instruction)
            for offset, i in enumerate(range(start, end)):
                self.steps[i]['subtask'] = (' '.join(text[offset:]) if offset == end-start-1 and len(text)>end-start
                                             else text[min(offset, len(text)-1)])
        self.index, self.phase, self.stable, self.last_stamp = 0, 'pick', 0, None

    def resume(self, phase):
        if phase == 'place' and self.phase == 'pick':
            self.index = max(self.index, self.split)
            self.stable, self.last_stamp = 0, None
        self.phase = phase

    def observe(self, position, yaw, stamp):
        if stamp == self.last_stamp:
            return
        self.last_stamp = stamp
        terminal = self.split-1 if self.phase == 'pick' else len(self.steps)-1
        if self.index >= terminal:
            return
        target = self.steps[self.index]
        if target['role'] == 'turn':
            error = abs(math.atan2(math.sin(yaw-target['yaw']), math.cos(yaw-target['yaw'])))
            reached = error <= math.pi/6
        else:
            reached = np.linalg.norm(position-target['position']) <= .35
        self.stable = self.stable+1 if reached else 0
        if self.stable >= 3:
            self.index += 1
            self.stable = 0

    def text(self):
        return self.steps[self.index]['subtask']


def main():
    p = argparse.ArgumentParser()
    for name in ('trajectory', 'calibration', 'state-file', 'audit-file', 'ready-file'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--port', type=int, default=8130)
    args = p.parse_args()
    progress = SubtaskProgress(args.trajectory)
    calibration = load_calibration(args.calibration)
    lock = threading.RLock()
    status = {'paused': False, 'error': None}

    def observe():
        while True:
            try:
                with lock:
                    if not status['paused']:
                        state = json.loads(Path(args.state_file).read_text())
                        assert state['state_body_name'] == 'base_link'
                        stamp = float(state['timestamp'])
                        if 0 <= time.time()-stamp < 20:
                            r = rotation(state['state_orientation_xyzw'])
                            position = np.asarray(state['state_position'])+r@calibration[:3, 3]
                            tr = r@calibration[:3, :3]
                            progress.observe(position, math.atan2(tr[1,0],tr[0,0]), stamp)
            except FileNotFoundError:
                pass
            except Exception as exc:
                status['error'] = str(exc)
            time.sleep(.01)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if set(body) != {'operation', 'phase'} or body['phase'] not in ('pick', 'place'):
                    raise ValueError('Expected operation and phase only')
                with lock:
                    if status['error']:
                        raise RuntimeError(status['error'])
                    if body['operation'] == 'pause':
                        status['paused'] = True
                    elif body['operation'] == 'resume':
                        progress.resume(body['phase'])
                        status['paused'] = False
                    elif body['operation'] != 'snapshot':
                        raise ValueError('Unknown operation')
                    Path(args.audit_file).write_text(json.dumps({'privileged_subtask_progress': True,
                        'keyframes_extracted': False, 'index': progress.index, 'phase': progress.phase,
                        'current_subtask': progress.text(), 'native_timestamp': progress.last_stamp}))
                    payload = json.dumps({'current_subtask': progress.text()}).encode()
                self.send_response(200)
            except Exception as exc:
                payload = json.dumps({'error': str(exc)}).encode()
                self.send_response(400)
            self.send_header('Content-Type','application/json')
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    threading.Thread(target=observe, daemon=True).start()
    Path(args.ready_file).write_text(json.dumps({'ready': True, 'keyframes_extracted': False}))
    server.serve_forever()


if __name__ == '__main__':
    main()
