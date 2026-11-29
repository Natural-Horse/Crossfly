"""Send an actual three-frame CrossFly observation to a running baseline."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import msgpack,msgpack_numpy
from websockets.sync.client import connect
msgpack_numpy.patch()
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--uri',required=True);p.add_argument('--images',type=Path,nargs=3,required=True,metavar=('INITIAL','HISTORY','CURRENT'))
p.add_argument('--instruction',required=True);p.add_argument('--subtask',required=True);p.add_argument('--catch',required=True);p.add_argument('--place',required=True)
p.add_argument('--holding',action='store_true');a=p.parse_args()
images=[np.asarray(Image.open(x).convert('RGB')) for x in a.images]
with connect(a.uri,proxy=None,max_size=64*1024*1024,ping_timeout=None) as ws:
 meta=msgpack.unpackb(ws.recv(),raw=False)
 request={'protocol':meta['protocol'],'request_id':0,'obs':{'rgb_frames':images,'rgb_frame_identity':['init_frame','history_frame','current_frame']},'task':{'instruction':a.instruction,'subtask':a.subtask,'catch_target':a.catch,'place_target':a.place,'x500_state':a.holding,'operation':'put' if a.holding else 'grasp'}}
 ws.send(msgpack.packb(request,use_bin_type=True));result=msgpack.unpackb(ws.recv(),raw=False)
 print(json.dumps(result,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v)))
