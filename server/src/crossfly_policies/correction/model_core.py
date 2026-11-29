"""RGB + measured depth-surface geometry -> camera-frame center residual."""
from pathlib import Path
import torch
from torch import nn
if __package__:
    from .contract import MODE,FRAME,FEATURE_NAMES,validate_checkpoint
else:
    from contract import MODE,FRAME,FEATURE_NAMES,validate_checkpoint


def encoder(kind):
    if kind=='resnet18':
        from torchvision.models import resnet18
        net=resnet18(weights=None)  # Never download weights implicitly.
        return nn.Sequential(*list(net.children())[:-2]),512
    if kind=='conv_small':
        return nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),
                             nn.Conv2d(32,64,3,2,1),nn.ReLU()),64
    raise ValueError('Unsupported encoder '+kind)


class DepthSurfaceResidual(nn.Module):
    def __init__(self,num_objects=1,backbone='resnet18',grid_size=2,hidden_dim=256,object_embed_dim=0):
        super().__init__()
        self.full_backbone,width=encoder(backbone)
        self.crop_backbone,_=encoder(backbone)
        # Preserve a spatial grid, instead of reducing every image to a single mean.
        self.pool=nn.AdaptiveAvgPool2d((grid_size,grid_size))
        self.object_embedding=nn.Embedding(num_objects,object_embed_dim)
        self.depth_encoder=nn.Sequential(nn.Conv2d(2,16,3,2,1),nn.ReLU(),nn.Conv2d(16,32,3,2,1),nn.ReLU(),
                                         nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten())
        self.geometry=nn.Sequential(nn.Linear(4+3+len(FEATURE_NAMES),64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(2*width*grid_size*grid_size+64+object_embed_dim+256,hidden_dim),nn.ReLU(),
                                nn.Dropout(.1),nn.Linear(hidden_dim,3))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,full_image,crop_image,bbox_norm,object_id,surface_point_camera_m,depth_features,depth_patch):
        if surface_point_camera_m.ndim!=2 or surface_point_camera_m.shape[-1]!=3:
            raise ValueError('Expected Bx3 surface points')
        if depth_features.shape!=(surface_point_camera_m.shape[0],len(FEATURE_NAMES)):
            raise ValueError('Depth features shape mismatch')
        if not torch.isfinite(surface_point_camera_m).all() or not torch.isfinite(depth_features).all():
            raise ValueError('Nonfinite measured depth inputs')
        if depth_patch.ndim!=4 or depth_patch.shape[1]!=2 or not torch.isfinite(depth_patch).all():
            raise ValueError('Depth crop requires Bx2xHxW finite depth+validmask')
        if not ((depth_patch[:,1]==0)|(depth_patch[:,1]==1)).all():
            raise ValueError('Depth valid mask must be binary')
        full=self.pool(self.full_backbone(full_image)).flatten(1)
        crop=self.pool(self.crop_backbone(crop_image)).flatten(1)
        geo=self.geometry(torch.cat((bbox_norm,surface_point_camera_m,depth_features),-1).float())
        # A zero-width embedding is retained in checkpoint state, but must not
        # execute CUDA embedding backward with an empty embedding dimension.
        features=[full,crop,geo]
        if self.object_embedding.embedding_dim:
            features.append(self.object_embedding(object_id.long()))
        features.append(self.depth_encoder(depth_patch.float()))
        return self.head(torch.cat(features,-1))





def load_checkpoint(path,device='cpu'):
    checkpoint=torch.load(Path(path),map_location=device,weights_only=False)
    validate_checkpoint(checkpoint)
    model=DepthSurfaceResidual(**checkpoint['model_args']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval()
    return model,checkpoint


def predict_batch(model,checkpoint,batch,device='cpu'):
    validate_checkpoint(checkpoint)
    # Exact whitelist: target_center_camera_m/label tensors can never enter forward.
    names=('full_image','crop_image','bbox_norm','object_id','surface_point_camera_m','depth_features','depth_patch')
    with torch.inference_mode():
        normalized=model(*(batch[k].to(device) for k in names))
        mean=normalized.new_tensor(checkpoint['target_norm']['mean'])
        std=normalized.new_tensor(checkpoint['target_norm']['std'])
        delta=normalized*std+mean
        center=batch['surface_point_camera_m'].to(device)+delta
    return {'delta_camera_m':delta.cpu(),'center_camera_m':center.cpu(),
            'surface_point_camera_m':batch['surface_point_camera_m'].cpu()}



