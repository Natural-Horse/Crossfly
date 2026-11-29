"""Save exact-stamp RGB/depth/CameraInfo triples; no scene state or approximate sync."""
import argparse
import hashlib
import json
from pathlib import Path
import threading
import time
import numpy as np
from PIL import Image
from benchmark_eval.runtime.aligned_rgb_depth import RGB_TOPIC, DEPTH_TOPIC, INFO_TOPIC, OPTICAL_FRAME


def decode_depth(msg):
    if msg.encoding != '32FC1' or msg.step < msg.width*4 or msg.step % 4:
        raise ValueError('Expected row-padded 32FC1 axial depth')
    dtype = np.dtype('>f4' if msg.is_bigendian else '<f4')
    return np.frombuffer(msg.data, dtype=dtype).reshape(msg.height,msg.step//4)[:, :msg.width].astype(np.float32)


def decode_rgb(msg):
    if msg.encoding not in ('rgb8','bgr8','rgba8','bgra8'):
        raise ValueError('Expected explicit RGB/BGR encoding')
    channels=4 if 'a8' in msg.encoding else 3
    pixels=np.frombuffer(msg.data,dtype=np.uint8).reshape(msg.height,msg.step)
    pixels=pixels[:,:msg.width*channels].reshape(msg.height,msg.width,channels)[:,:,:3]
    if msg.encoding.startswith('bgr'):pixels=pixels[:,:,::-1]
    return np.ascontiguousarray(pixels)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=3)
    p.add_argument('--timeout',type=float,default=45)
    p.add_argument('--continuous', action='store_true')
    p.add_argument('--stop-file', type=Path)
    p.add_argument('--ready-file', type=Path)
    p.add_argument('--max-hz', type=float, default=5.)
    args=p.parse_args()
    if args.continuous and (args.stop_file is None or args.ready_file is None):
        raise ValueError('Continuous recording requires stop-file and ready-file')
    if not np.isfinite(args.max_hz) or args.max_hz <= 0:raise ValueError('max-hz must be positive')
    if args.pairs<1 or args.timeout<=0:raise ValueError('pairs/timeout must be positive')
    args.output.mkdir(parents=True,exist_ok=False)
    c=json.loads(args.calibration.read_text())
    transform=(np.asarray(c['T_base_camera_usd'])@np.diag([1.,-1.,-1.,1.])).tolist()
    import rospy
    from sensor_msgs.msg import Image as ROSImage, CameraInfo
    pending={};lock=threading.Lock();errors=[];saved=[];received={'rgb':0,'depth':0,'info':0};evicted=0; rate_skipped=0; last_stamp_s=None

    def callback(kind,msg):
        nonlocal evicted, rate_skipped, last_stamp_s
        with lock:
            if errors or (not args.continuous and len(saved)>=args.pairs):return
            try:
                received[kind]+=1
                if msg.header.frame_id!=OPTICAL_FRAME:
                    raise ValueError(f'{kind} frame differs: {msg.header.frame_id!r}')
                stamp=(int(msg.header.stamp.secs),int(msg.header.stamp.nsecs))
                group=pending.setdefault(stamp,{})
                group[kind]=msg
                if len(group)==3:
                    stamp_s=stamp[0]+stamp[1]*1e-9
                    if args.continuous and last_stamp_s is not None and stamp_s-last_stamp_s < 1./args.max_hz:
                        del pending[stamp];rate_skipped+=1;return
                    rgb=decode_rgb(group['rgb']);depth=decode_depth(group['depth']);info=group['info']
                    if rgb.shape!=(480,640,3) or depth.shape!=(480,640) or (info.width,info.height)!=(640,480):
                        raise ValueError('Aligned camera must be 640x480 on all three streams')
                    k=np.asarray(info.K,dtype=float).reshape(3,3)
                    if not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0:raise ValueError('Invalid CameraInfo K')
                    if not np.allclose(k[0,0],k[1,1],atol=1e-5):raise ValueError('Expected square pixels')
                    folder=args.output/f'pair_{len(saved):06d}'
                    temporary=args.output/('.'+folder.name+'.tmp');temporary.mkdir()
                    Image.fromarray(rgb).save(temporary/'rgb.png')
                    np.savez_compressed(temporary/'depth.npz', depth_m=depth)
                    valid=np.isfinite(depth)&(depth>0)
                    metadata={'stamp':{'secs':stamp[0],'nsecs':stamp[1]},'timestamp_match':'exact',
                        'timestamp_source':'render-product IsaacReadSystemTime (wall epoch)',
                        'capture_wall_start_s':stamp[0]+stamp[1]*1e-9,'capture_wall_end_s':time.time(),
                        'frame_id':OPTICAL_FRAME,'K':k.tolist(),'image_size_wh':[640,480],
                        'depth_encoding':'32FC1','depth_semantics':'axial_z_m','depth_dtype':'float32',
                        'depth_file':'depth.npz','depth_npz_key':'depth_m','rgb_file':'rgb.png','pair_complete':True,
                        'T_base_camera_optical':transform,'calibration_source':str(args.calibration),
                        'extrinsic_runtime_validation':'stage_status.json/aligned_rgb_depth',
                        'source_topics':{'rgb':RGB_TOPIC,'depth':DEPTH_TOPIC,'camera_info':INFO_TOPIC},
                        'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
                        'depth_sha256':hashlib.sha256(depth.tobytes()).hexdigest(),
                        'finite_positive_depth_pixels':int(valid.sum()),
                        'valid_depth_min_m':float(depth[valid].min()) if valid.any() else None,
                        'valid_depth_max_m':float(depth[valid].max()) if valid.any() else None}
                    (temporary/'calibration.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
                    temporary.rename(folder)
                    saved.append(metadata);last_stamp_s=stamp_s;del pending[stamp]
                    with (args.output/'frames.jsonl').open('a') as index:
                        index.write(json.dumps({**metadata,'pair_directory':folder.name,'rgb_path':folder.name+'/rgb.png','depth_path':folder.name+'/depth.npz','calibration_path':folder.name+'/calibration.json'})+'\n')
                    if args.ready_file is not None and len(saved)==1:
                        args.ready_file.write_text(json.dumps({'first_pair':str(folder),'K':k.tolist(),'frame_id':OPTICAL_FRAME}))
                while len(pending)>120:
                    del pending[min(pending)];evicted+=1
            except Exception as exc:errors.append(f'{type(exc).__name__}: {exc}')

    rospy.init_node('aligned_rgb_depth_capture',anonymous=True,disable_signals=True)
    subscriptions=[rospy.Subscriber(topic,kind,lambda msg,key=key:callback(key,msg),queue_size=30,buff_size=2**25)
        for key,topic,kind in [('rgb',RGB_TOPIC,ROSImage),('depth',DEPTH_TOPIC,ROSImage),('info',INFO_TOPIC,CameraInfo)]]
    deadline=time.monotonic()+args.timeout
    completed_normally=False
    try:
        while not rospy.is_shutdown():
            if args.continuous and args.stop_file.exists():break
            with lock:
                if errors:raise RuntimeError(errors[-1])
                if not args.continuous and len(saved)>=args.pairs:break
                if time.monotonic()>=deadline and not saved:
                    raise TimeoutError(f'No exact RGB/depth/CameraInfo pairing: received={received}')
                if not args.continuous and time.monotonic()>=deadline:break
            time.sleep(.02)
        if (not args.continuous and len(saved)<args.pairs) or not saved:raise TimeoutError(f'No exact RGB/depth/CameraInfo pairing: received={received}, paired={len(saved)}')
        completed_normally=True
    except BaseException as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for sub in subscriptions:sub.unregister()
        (args.output/'capture_status.json').write_text(json.dumps({'paired_frames':len(saved),'requested_pairs':args.pairs,
            'received_messages':received,'unmatched_evicted':evicted,'errors':errors,'continuous':args.continuous,'max_hz':args.max_hz,'rate_skipped_exact_pairs':rate_skipped,
            'actual_saved_hz':(len(saved)-1)/(last_stamp_s-(saved[0]['stamp']['secs']+saved[0]['stamp']['nsecs']*1e-9)) if len(saved)>1 else None,
            'complete':completed_normally and bool(saved) and not errors},indent=2))
    print(json.dumps({'exact_pairs':len(saved),'K':saved[0]['K'],'output':str(args.output)}),flush=True)

if __name__=='__main__':main()
