"""Bounded, stationary RGB→mesh-depth→restored-RGB capture. No world pose outputs."""
import json
from pathlib import Path
import socket
import threading
import time
import numpy as np
from PIL import Image
from benchmark_eval.runtime.aligned_rgb_depth import RGB_TOPIC, DEPTH_TOPIC, INFO_TOPIC, OPTICAL_FRAME
from benchmark_eval.runtime.capture_aligned_depth import decode_rgb, decode_depth


class TemporaryMeshSampler:
    def __init__(self, calibration, port=8228):
        import rospy
        from sensor_msgs.msg import Image as ROSImage, CameraInfo
        self.calibration=calibration;self.port=port
        self.condition=threading.Condition();self.pending={};self.latest=None;self.error=None
        self.subscriptions=[rospy.Subscriber(topic,kind,lambda msg,key=key:self.callback(key,msg),
            queue_size=10,buff_size=2**24) for key,topic,kind in
            [('rgb',RGB_TOPIC,ROSImage),('depth',DEPTH_TOPIC,ROSImage),('info',INFO_TOPIC,CameraInfo)]]

    def close(self):
        for sub in self.subscriptions:sub.unregister()

    def callback(self,key,msg):
        with self.condition:
            try:
                if msg.header.frame_id!=OPTICAL_FRAME:raise ValueError('RGBD optical frame mismatch')
                stamp=(int(msg.header.stamp.secs),int(msg.header.stamp.nsecs))
                group=self.pending.setdefault(stamp,{})
                group[key]=msg
                if len(group)==3:
                    rgb=decode_rgb(group['rgb']);depth=decode_depth(group['depth'])
                    k=np.asarray(group['info'].K,dtype=float).reshape(3,3)
                    if rgb.shape!=(480,640,3) or depth.shape!=(480,640) or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0:
                        raise ValueError('Invalid aligned RGBD dimensions/intrinsics')
                    self.latest={'rgb':rgb,'depth':depth,'K':k,'stamp':stamp,
                                 'wall_stamp':stamp[0]+stamp[1]*1e-9}
                    del self.pending[stamp]
                while len(self.pending)>60:del self.pending[min(self.pending)]
            except Exception as exc:self.error=exc
            self.condition.notify_all()

    def fresh(self,after_wall,deadline):
        with self.condition:
            while self.latest is None or self.latest['wall_stamp']<=after_wall:
                if self.error:raise RuntimeError('Aligned RGBD subscriber failed') from self.error
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Aligned RGBD capture budget exhausted')
                self.condition.wait(remaining)
            if self.error:raise RuntimeError('Aligned RGBD subscriber failed') from self.error
            return dict(self.latest)

    def rpc(self,code,deadline):
        remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('Mesh sampling RPC budget exhausted')
        with socket.create_connection(('127.0.0.1',self.port),timeout=remaining) as connection:
            connection.sendall(code.encode());chunks=[]
            while True:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Mesh sampling RPC budget exhausted')
                connection.settimeout(remaining);data=connection.recv(65536)
                if not data:break
                chunks.append(data)
        response=json.loads(b''.join(chunks))
        if response.get('status')!='ok':raise RuntimeError(response)
        return json.loads(response['output'].strip())

    def operation(self,name,args,deadline):
        return self.rpc('import builtins,json\nprint(json.dumps(builtins._closedloop_mesh['+repr(name)+'](*json.loads('+repr(json.dumps(args))+'))))',deadline)

    def begin(self,deadline):
        source=Path(__file__).with_name('mesh_visibility_kit.py').read_text()
        self.rpc('import builtins,json\nif not hasattr(builtins,"_closedloop_mesh"):\n builtins._closedloop_mesh={}\n exec(compile('+repr(source)+',"closedloop_mesh","exec"),builtins._closedloop_mesh)\nprint(json.dumps({"installed":True}))',deadline)
        self.guard=self.operation('guard_start',[self.calibration['T_base_camera_usd']],deadline)
        original=self.fresh(self.guard['started_wall_s'],deadline)
        self.operation('guard_check',[],deadline)
        return original

    def capture(self,output,deadline):
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
        receipt={}
        try:
            changed=self.operation('begin',[],deadline);receipt['visibility_begin']=changed
            # Two genuinely newer render-product stamps after the scene edit.
            first=self.fresh(changed['changed_wall_s']+.5,deadline)
            measured=self.fresh(first['wall_stamp']+1e-7,deadline)
            receipt['alignment']=self.operation('guard_check',[],deadline)
            np.savez_compressed(output/'depth_mesh.npz',depth_m=measured['depth'])
            receipt['depth_stamp']=measured['stamp'];receipt['K']=measured['K'].tolist()
        finally:
            # Cleanup has its own bounded budget even when inference budget expired.
            restore_deadline=time.monotonic()+20
            try:
                restored=self.operation('restore_pending',[],restore_deadline)
                receipt['visibility_restore']=restored
                first=self.fresh(restored['restored_wall_s']+.5,restore_deadline)
                fresh=self.fresh(first['wall_stamp']+1e-7,restore_deadline)
                receipt['restored_stamp']=fresh['stamp']
                self.operation('guard_check',[],restore_deadline)
                Image.fromarray(fresh['rgb']).save(output/'restored_rgb.png')
            finally:
                (output/'capture.json').write_text(json.dumps(receipt,indent=2))
        return measured,receipt
