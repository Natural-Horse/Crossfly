"""Privileged evaluator history adapter; its HTTP wire returns RGB only."""
import argparse
import base64
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from PIL import Image
from benchmark_eval.client.keyframe_history import CompletedSubtaskHistory, align_training_history_waypoints
from benchmark_eval.client.relative_grounding_policy_client import LiveRGB, load_calibration



def rotation(q):
    x,y,z,w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def make_tracker(spec_path):
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text())
    waypoints = [dict(w) for w in spec['waypoints']]
    lengths=spec['history_segment_lengths']
    for w in waypoints:
        if w['role']=='turn' and w.get('turn_end_yaw_rad') is None:
            raise ValueError('Public evaluation annotations must contain turn_end_yaw_rad')
    aligned,audit = align_training_history_waypoints(waypoints,spec['instruction'],lengths)
    return CompletedSubtaskHistory(aligned,.35,np.deg2rad(30),
        spec['targets']['grasp_object_position'],stable_samples=3,
        turn_position_tolerance=0.,phase='grasp'),audit


def main():
    p=argparse.ArgumentParser()
    for name in ('trajectory','calibration','state-file','audit-file','ready-file','rgb-topic'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--port',type=int,default=8130)
    a=p.parse_args()
    tracker,audit=make_tracker(a.trajectory)
    calibration=load_calibration(a.calibration)
    sensor=LiveRGB(a.rgb_topic)
    lock=threading.RLock()
    status={'paused':False,'phase':'pick','last_stamp':None,'error':None}
    def observe():
        while True:
            try:
                with lock:
                    if not status['paused']:
                        state=json.loads(Path(a.state_file).read_text())
                        stamp=float(state['timestamp'])
                        if state['state_body_name']!='base_link':
                            raise ValueError('History evaluator requires actual base_link native state')
                        if stamp != status['last_stamp'] and 0 <= time.time()-stamp < 20:
                            with sensor.condition:
                                rgb=sensor.latest[1].copy() if sensor.latest else None
                            if rgb is not None:
                                r=rotation(state['state_orientation_xyzw'])
                                training_position=np.asarray(state['state_position'])+r@calibration[:3,3]
                                training_rotation=r@calibration[:3,:3]
                                yaw=math.atan2(training_rotation[1,0],training_rotation[0,0])
                                tracker.observe(rgb,[*training_position,0.,0.,yaw],odom_sequence=stamp)
                                status['last_stamp']=stamp
            except FileNotFoundError:
                pass
            except Exception as e:
                status['error']=f'{type(e).__name__}: {e}'
            time.sleep(.01)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if set(body)!={'operation','phase'} or body['phase'] not in ('pick','place'):
                    raise ValueError('Expected only history operation and phase')
                with lock:
                    if status['error']: raise RuntimeError(status['error'])
                    if body['operation']=='pause': status['paused']=True
                    elif body['operation']=='resume':
                        if body['phase']=='place' and status['phase']=='pick': tracker.reset_pickup_split()
                        status.update(paused=False,phase=body['phase'])
                    elif body['operation']!='snapshot': raise ValueError('Unknown history operation')
                    images=[]
                    for rgb in tracker.images():
                        b=BytesIO();Image.fromarray(rgb).save(b,format='PNG')
                        images.append(base64.b64encode(b.getvalue()).decode())
                    # Privileged endpoint evidence stays on the evaluator filesystem.
                    Path(a.audit_file).write_text(json.dumps({'privileged_history':True,
                        'alignment':audit,'tracker_index':tracker.index,'phase':status['phase'],
                        'last_native_timestamp':status['last_stamp'],'history_count':len(images)}))
                payload=json.dumps({'history_png_base64':images}).encode()
                self.send_response(200)
            except Exception as e:
                payload=json.dumps({'error':str(e)}).encode();self.send_response(400)
            self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(payload)
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    threading.Thread(target=observe,daemon=True).start()
    Path(a.ready_file).write_text(json.dumps({'ready':True,'privileged_history':True}))
    server.serve_forever()

if __name__=='__main__':main()
