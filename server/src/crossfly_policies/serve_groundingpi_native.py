"""Run upstream native GroundingPI inference with its bundled Transformers fork."""
import sys,os
from pathlib import Path
REPO=Path(os.environ['GROUNDINGPI_ROOT']);sys.path.insert(0,str(REPO));os.environ.setdefault('IMAGE_MAX_TOKEN_NUM','512')
import torch
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(.4,0)
import infer.serve_vlm as native

def local_transformers(root=REPO):
 import transformers
 if transformers.__version__!='5.7.0':raise RuntimeError('Use the isolated GroundingPI environment with bundled Transformers 5.7.0')
 return transformers,'bundled-transformers-5.7.0'
native.bundled_transformers=local_transformers
native.main()
