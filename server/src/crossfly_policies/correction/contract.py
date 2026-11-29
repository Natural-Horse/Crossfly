"""Depth-residual contract shared by export, training and online inference."""
import math

MODE='depth_surface_residual'
FRAME='camera_optical'
FEATURE_NAMES=('depth_valid_fraction','depth_iqr_m','bbox_extent_x_m','bbox_extent_y_m')


def vector(value,n,name):
    if not isinstance(value,(list,tuple)) or len(value)!=n:
        raise ValueError(name+' has wrong shape')
    if any(isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) for x in value):
        raise ValueError(name+' must contain finite numbers')
    return [float(x) for x in value]


def validate_input(record):
    if record.get('frame')!=FRAME or record.get('units')!='m':
        raise ValueError('Depth surface input must use camera_optical metres')
    surface=vector(record.get('surface_point_camera_m'),3,'surface_point_camera_m')
    if surface[2]<=0:raise ValueError('Surface depth must be positive')
    features=record.get('depth_geometry')
    if not isinstance(features,dict) or set(features)!=set(FEATURE_NAMES):
        raise ValueError('depth_geometry must match explicit feature names')
    values=vector([features[k] for k in FEATURE_NAMES],len(FEATURE_NAMES),'depth_geometry')
    if not 0<values[0]<=1 or any(x<0 for x in values[1:]):raise ValueError('Invalid depth geometry range')
    box=vector(record.get('bbox_xyxy'),4,'bbox_xyxy')
    if not 0<=box[0]<box[2] or not 0<=box[1]<box[3]:raise ValueError('Invalid bbox')
    if not record.get('object_name'):raise ValueError('Missing object class')
    return surface,values





def validate_checkpoint(payload):
    if payload.get('schema_version')!=2 or payload.get('target_mode')!=MODE:
        raise ValueError('Require independent depth_surface_residual checkpoint; RGB/ridge checkpoints are not compatible')
    if payload.get('depth_patch_contract')!='relative_axial_depth_plus_binary_valid_mask_64x64':raise ValueError('Checkpoint lacks depth crop + validmask contract')
    if payload.get('anchor_rule')!='bbox_center_single_pixel_nearest_half_up':raise ValueError('Checkpoint anchor pixel rule mismatch')
    if payload.get('frame')!=FRAME or payload.get('units')!='m':raise ValueError('Checkpoint frame/units mismatch')
    if payload.get('depth_feature_names')!=list(FEATURE_NAMES):raise ValueError('Checkpoint depth feature ordering mismatch')
    if payload.get('output_semantics')!='delta_camera_m; center_camera_m=surface_point_camera_m+delta_camera_m':
        raise ValueError('Checkpoint output semantics mismatch')
    mapping=payload.get('object_to_id',{})
    if not mapping or set(mapping.values())!=set(range(len(mapping))):raise ValueError('Invalid class mapping')
    norm=payload.get('target_norm',{})
    vector(norm.get('mean'),3,'target_norm.mean')
    if any(x<=0 for x in vector(norm.get('std'),3,'target_norm.std')):raise ValueError('Residual scale must be positive')
    if payload.get('model_args',{}).get('num_objects')!=len(mapping):raise ValueError('Checkpoint class/model dimension mismatch')
    return payload
