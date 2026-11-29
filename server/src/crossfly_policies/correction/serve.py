#!/usr/bin/env python3
"""Camera-only raw-depth API. No legacy model or placement fallback."""
import argparse,base64,hashlib,io,json,threading,time,zipfile
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image

FIELDS={'schema_version','request_id','phase','image_base64','depth_npz_base64','depth_camera_intrinsics','bbox_xyxy','object_name','depth_registration','depth_semantics','deadline_unix_s','alignment'}
class APIError(ValueError):
    def __init__(self,code,status=400):super().__init__(code);self.code=code;self.status=status

def deadline(request):
    value=float(request['deadline_unix_s'])
    if not np.isfinite(value) or value<=time.time():raise APIError('deadline_exceeded',408)
    return value

def decode_observation(request):
    if not isinstance(request,dict) or set(request)!=FIELDS:raise APIError('invalid_request_fields')
    if request['schema_version']!=3 or request['phase'] not in ('pick','place'):raise APIError('invalid_schema_or_phase')
    deadline(request)
    if request['depth_registration']!='rgb_optical_registered' or request['depth_semantics']!='axial_z_m':raise APIError('unregistered_or_nonaxial_depth')
    alignment=request['alignment']
    if not isinstance(alignment,dict) or set(alignment)!={'stationary_exposure_bracket_verified','camera_matrix_max_abs_difference','original_rgb_motion_epoch','mesh_depth_motion_epoch'}:raise APIError('invalid_alignment_fields')
    difference=float(alignment['camera_matrix_max_abs_difference'])
    if (alignment['stationary_exposure_bracket_verified'] is not True or not np.isfinite(difference) or not 0<=difference<=1e-5 or alignment['original_rgb_motion_epoch'] is None or alignment['original_rgb_motion_epoch']!=alignment['mesh_depth_motion_epoch']):raise APIError('camera_moved_between_rgb_depth')
    image=Image.open(io.BytesIO(base64.b64decode(request['image_base64'],validate=True))).convert('RGB')
    blob=base64.b64decode(request['depth_npz_base64'],validate=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        if len(archive.infolist())!=1 or sum(x.file_size for x in archive.infolist())>32*1024*1024:raise APIError('invalid_depth_archive')
    with np.load(io.BytesIO(blob),allow_pickle=False) as archive:
        if archive.files!=['depth_m']:raise APIError('depth_npz_requires_depth_m')
        depth=archive['depth_m']
    if depth.dtype!=np.float32 or depth.ndim!=2 or depth.shape!=(image.height,image.width):raise APIError('depth_rgb_shape_or_dtype')
    K=np.asarray(request['depth_camera_intrinsics'],float)
    if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):raise APIError('invalid_intrinsics')
    box=np.asarray(request['bbox_xyxy'],float);h,w=depth.shape
    if box.shape!=(4,) or not np.isfinite(box).all() or not(0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):raise APIError('invalid_bbox')
    u,v=np.minimum(np.floor((box[:2]+box[2:])/2+.5).astype(int),[w-1,h-1]);z=float(depth[v,u])
    if not np.isfinite(z) or z<=0:raise APIError('invalid_center_depth')
    ray=np.linalg.solve(K,[u,v,1.]);point=ray*z/ray[2]
    crop=depth[int(np.floor(box[1])):int(np.ceil(box[3])),int(np.floor(box[0])):int(np.ceil(box[2]))]
    valid=np.isfinite(crop)&(crop>0);values=crop[valid]
    geometry={'depth_valid_fraction':float(valid.mean()),'depth_iqr_m':float(np.percentile(values,75)-np.percentile(values,25)),
              'bbox_extent_x_m':float((box[2]-box[0])*z/K[0,0]),'bbox_extent_y_m':float((box[3]-box[1])*z/K[1,1])}
    return image,point,[int(u),int(v)],crop,valid,geometry

class Router:
    def __init__(self,predictor=None):self.predictor=predictor;self.lock=threading.Lock()
    def predict(self,request):
        image,point,uv,crop,valid,geometry=decode_observation(request)
        result={'status':'ok','schema_version':3,'request_id':request['request_id'],'phase':request['phase'],'frame':'camera_optical','units':'m',
                'anchor_pixel_uv':uv,'raw_surface_point_camera_m':point.tolist(),'point_camera_m':point.tolist(),
                'configured_route':'raw_depth_place','fallback':False}
        if request['phase']=='pick':
            if self.predictor is None:raise APIError('model_not_ready',503)
            if not self.lock.acquire(timeout=max(0,deadline(request)-time.time())):raise APIError('deadline_exceeded',408)
            try:
                deadline(request)
                prediction=self.predictor.predict(image,bbox_xyxy=request['bbox_xyxy'],object_name=request['object_name'],surface_point_camera_m=point.tolist(),depth_geometry=geometry,depth_crop_m=crop,depth_valid_mask=valid)
            finally:self.lock.release()
            predicted=np.asarray(prediction['center_camera_m'],float)
            if predicted.shape!=(3,) or not np.isfinite(predicted).all() or predicted[2]<=0:raise APIError('invalid_model_prediction',422)
            result.update(point_camera_m=predicted.tolist(),configured_route='depth_surface_residual_pick',delta_camera_m=prediction['delta_camera_m'])
        deadline(request)
        return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path);p.add_argument('--device',default='cpu')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8127);args=p.parse_args()
    predictor=None
    if args.checkpoint:
        if __package__:from .inference import DepthSurfacePredictor
        else:from inference import DepthSurfacePredictor
        predictor=DepthSurfacePredictor(args.checkpoint,args.device)
    router=Router(predictor)
    health={'schema_version':3,'pick_ready':predictor is not None,'place_ready':True,'fallback':False,'frame':'camera_optical','units':'m',
            'checkpoint_path':str(args.checkpoint) if args.checkpoint else None,'model_revision':'v4_dagger_20261110','hash_verification_performed':False}
    class Handler(BaseHTTPRequestHandler):
        def setup(self):super().setup();self.connection.settimeout(15)
        def send(self,status,value):
            raw=json.dumps(value,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):self.send(200 if self.path=='/health' else 404,health if self.path=='/health' else {'error':'not_found'})
        def do_POST(self):
            if self.path!='/predict':self.send(404,{'error':'not_found'});return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=16*1024*1024:raise APIError('invalid_request_size')
                self.send(200,router.predict(json.loads(self.rfile.read(length))))
            except APIError as exc:self.send(exc.status,{'status':'error','error':exc.code})
            except (ValueError,KeyError,TypeError,zipfile.BadZipFile,OSError) as exc:self.send(400,{'status':'error','error':'invalid_input','detail':str(exc)})
            except Exception as exc:self.send(500,{'status':'error','error':'inference_failed','detail':str(exc)})
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()
if __name__=='__main__':main()
