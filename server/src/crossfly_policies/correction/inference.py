"""Small serving adapter; model inputs contain no evaluator labels or scene state."""
from PIL import Image
import numpy as np
if __package__:
    from .contract import MODE,FRAME
    from .data import inference_item,make_depth_patch
    from .model_core import load_checkpoint,predict_batch
else:
    from contract import MODE,FRAME
    from data import inference_item,make_depth_patch
    from model_core import load_checkpoint,predict_batch


class DepthSurfacePredictor:
    def __init__(self,checkpoint_path,device='cpu'):
        self.model,self.checkpoint=load_checkpoint(checkpoint_path,device)
        self.device=device

    def predict(self,image,*,bbox_xyxy,object_name,surface_point_camera_m,depth_geometry,depth_crop_m,depth_valid_mask):
        if not isinstance(image,Image.Image):image=Image.fromarray(image)
        record=dict(frame=FRAME,units='m',bbox_xyxy=bbox_xyxy,object_name=object_name,
                    surface_point_camera_m=surface_point_camera_m,depth_geometry=depth_geometry)
        size=self.checkpoint.get('metadata',{}).get('image_size',224)
        crop=np.asarray(depth_crop_m,dtype=np.float32);mask=np.asarray(depth_valid_mask)
        if crop.ndim!=2 or mask.shape!=crop.shape or not np.isin(mask,[0,1]).all():raise ValueError('Depth crop/mask shape or binary values invalid')
        valid=mask.astype(bool)
        if not np.isfinite(crop[valid]).all() or not (crop[valid]>0).all():raise ValueError('Valid depth pixels must be finite positive metres')
        crop=np.where(valid,crop,0.)
        patch=make_depth_patch(crop,[0,0,crop.shape[1],crop.shape[0]],surface_point_camera_m[2])
        item=inference_item(image,record,self.checkpoint['object_to_id'],size,patch)
        batch={k:v.unsqueeze(0) for k,v in item.items()}
        result=predict_batch(self.model,self.checkpoint,batch,self.device)
        return dict(target_mode=MODE,frame=FRAME,units='m',
                    **{k:v[0].tolist() for k,v in result.items()})
