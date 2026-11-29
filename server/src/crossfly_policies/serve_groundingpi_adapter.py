"""Existing grounding /predict contract backed by GroundingPI native bbox tokens."""
import base64,io,json,sys,time,urllib.request,urllib.error,threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os
sys.path.insert(0,os.environ['GROUNDINGPI_ROOT'])
from grounding_pi.protocol import build_refer_bbox_prompt
from grounding_pi.client import parse_response
from PIL import Image
BASE='http://127.0.0.1:8136';LOCK=threading.Lock()
def query_target(target,phase):
 if phase=='pick':return target
 lower=target.lower()
 if 'railing' in lower:return 'the uppermost horizontal handrail of '+target
 if any(word in lower for word in ('chair','sofa','bench','stool')):return 'the seat surface of '+target
 return 'the top horizontal support surface of '+target
class Handler(BaseHTTPRequestHandler):
 def reply(self,status,body):
  raw=json.dumps(body).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
 def do_GET(self):
  if self.path!='/health':return self.reply(404,{'status':'not_found'})
  try:
   with urllib.request.urlopen(BASE+'/health',timeout=5) as f:health=json.load(f)
   self.reply(200,{'status':'ok','grounding_backend':'GroundingPI','place_surface_prompt_version':1,'upstream':health,'output_contract':'pixel_xyxy','model_coordinate_grid':'0..999 inclusive'})
  except Exception as exc:self.reply(503,{'status':'loading','error':str(exc)})
 def do_POST(self):
  if self.path!='/predict':return self.reply(404,{'status':'not_found'})
  started=time.monotonic()
  try:
   request=json.loads(self.rfile.read(int(self.headers['Content-Length'])));phase=request.get('phase','pick');target=request['target'].strip();assert phase in ('pick','place') and target
   image=Image.open(io.BytesIO(base64.b64decode(request['image_base64'],validate=True)));w,h=image.size;phrase=query_target(target,phase)
   body={'model':'groundingpi','temperature':0,'max_tokens':256,'skip_special_tokens':False,'spaces_between_special_tokens':False,'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+request['image_base64']}},{'type':'text','text':build_refer_bbox_prompt(phrase)}]}]}
   upstream=urllib.request.Request(BASE+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
   with LOCK,urllib.request.urlopen(upstream,timeout=90) as response:result=parse_response(json.load(response),'bbox')
   boxes=[]
   if result.valid:
    for prediction in result.predictions:
     for coords in prediction.coordinates or ():
      x1,y1,x2,y2=coords
      if 0<=x1<x2<=999 and 0<=y1<y2<=999:boxes.append([x1/999*(w-1),y1/999*(h-1),x2/999*(w-1),y2/999*(h-1)])
   self.reply(200,{'request_id':request.get('request_id'),'status':'ok' if boxes else 'no_box','box_xyxy_px':boxes[0] if boxes else None,'boxes_xyxy_px':boxes,'selection_rule':'first_native_bbox_in_model_order','image_size_wh':[w,h],'raw_output':result.raw_output,'phase':phase,'prompt_version':'groundingpi_refer_bbox_v1','grounding_backend':'GroundingPI','target_text':target,'query_phrase':phrase,'parse_error':result.parse_error,'seconds':time.monotonic()-started})
  except urllib.error.HTTPError as exc:
   self.reply(502,{'status':'error','error':'GroundingPI upstream rejected the request','upstream_status':exc.code,'upstream_error':exc.read(8192).decode(errors='replace'),'seconds':time.monotonic()-started})
  except Exception as exc:self.reply(500,{'status':'error','error':str(exc),'seconds':time.monotonic()-started})
if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',8137),Handler).serve_forever()
