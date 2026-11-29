from crossfly_policies.correction.contract import validate_input
import json

from pathlib import Path

import numpy as np

from PIL import Image

import torch

def image_tensor(image,size):
    rgb=np.asarray(image.convert('RGB').resize((size,size),Image.BILINEAR),dtype=np.float32)/255.
    return (torch.from_numpy(rgb.transpose(2,0,1).copy())-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def inference_item(image,record,object_to_id,image_size=224,depth_patch=None):
    surface,features=validate_input(record)
    object_id=object_to_id.get(record['object_name'],object_to_id.get('__generic__'))
    if object_id is None:raise ValueError('Untrained object class '+record['object_name'])
    if depth_patch is None or tuple(depth_patch.shape)!=(2,64,64):raise ValueError('Measured depth crop + mask is required')
    box=record['bbox_xyxy'];w,h=image.size
    if box[2]>w or box[3]>h:raise ValueError('bbox outside actual image dimensions')
    crop=image.crop(tuple(box))
    if min(crop.size)<=0:raise ValueError('Empty crop')
    return dict(full_image=image_tensor(image,image_size),crop_image=image_tensor(crop,image_size),
                bbox_norm=torch.tensor([box[0]/w,box[1]/h,box[2]/w,box[3]/h]),
                object_id=torch.tensor(object_id,dtype=torch.long),
                surface_point_camera_m=torch.tensor(surface),depth_features=torch.tensor(features),depth_patch=depth_patch)

def make_depth_patch(depth,box,surface_z,size=64):
    """Measured bbox depth with invalid locations zeroed and represented by mask."""
    depth=np.asarray(depth,dtype=np.float32)
    if depth.ndim!=2 or not np.isfinite(surface_z) or surface_z<=0:raise ValueError('Invalid depth patch source')
    h,w=depth.shape;x1,y1,x2,y2=box
    if not (0<=x1<x2<=w and 0<=y1<y2<=h):raise ValueError('Depth bbox outside aligned image')
    crop=depth[int(np.floor(y1)):int(np.ceil(y2)),int(np.floor(x1)):int(np.ceil(x2))]
    valid=np.isfinite(crop)&(crop>0)
    relative=np.where(valid,(crop-float(surface_z))/float(surface_z),0.)
    tensor=torch.from_numpy(np.stack([relative,valid.astype(np.float32)]).astype(np.float32))
    return torch.nn.functional.interpolate(tensor[None],size=(size,size),mode='nearest')[0]
