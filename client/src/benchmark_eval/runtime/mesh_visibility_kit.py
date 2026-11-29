"""Temporary visibility-only edit with exact per-property session-layer restore."""
import time
import uuid
_TRANSACTIONS={}
_POSE_GUARD=None


def _robot_camera():
    import builtins
    import numpy as np
    import omni.usd
    from pxr import UsdGeom, UsdRender
    from x500_relative_navigation import rotation_xyzw
    c=getattr(builtins,'_CrossFly_VISUALFM_HOVER',None)
    if c is None or not c._resolve_handles() or c._relative_base_pin is None:
        raise RuntimeError('Native base is not held')
    stage=omni.usd.get_context().get_stage()
    cameras={str(UsdRender.Product(p).GetCameraRel().GetTargets()[0]) for p in stage.Traverse()
             if p.IsA(UsdRender.Product) and tuple(UsdRender.Product(p).GetResolutionAttr().Get() or ())==(640,480)
             and len(UsdRender.Product(p).GetCameraRel().GetTargets())==1}
    if len(cameras)!=1:raise RuntimeError('Expected unique actual RGB render camera')
    pos,q,v,omega=c._read_state();base=np.eye(4);base[:3,:3]=rotation_xyzw(q);base[:3,3]=pos
    camera=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(next(iter(cameras))))).T
    if np.linalg.norm(v)>1e-4 or np.linalg.norm(omega)>1e-4:raise RuntimeError('Base is not stationary')
    return base,camera,getattr(c,'_supervision_motion_epoch',0)


def guard_start(expected_camera):
    global _POSE_GUARD
    import numpy as np
    b,c,e=_robot_camera()
    if np.max(np.abs(np.linalg.inv(b)@c-np.asarray(expected_camera)))>1e-5:
        raise RuntimeError('Actual camera extrinsic differs from calibration')
    _POSE_GUARD=(b,c,e)
    return {'started_wall_s':time.time(),'motion_epoch':e}


def guard_check():
    import numpy as np
    if _POSE_GUARD is None:raise RuntimeError('No stationary capture guard')
    b,c,e=_robot_camera();old_b,old_c,old_e=_POSE_GUARD
    error=float(np.max(np.abs(c-old_c)))
    if e!=old_e or error>1e-5 or np.max(np.abs(b-old_b))>1e-5:
        raise RuntimeError('Native base/camera changed during perception')
    return {'stationary_exposure_bracket_verified':True,'camera_matrix_max_abs_difference':error,
            'original_rgb_motion_epoch':old_e,'mesh_depth_motion_epoch':e,'checked_wall_s':time.time()}


def begin(root_path='/World/scene_collision'):
    import omni.usd
    from pxr import Usd,UsdGeom,Sdf
    if _TRANSACTIONS:raise RuntimeError('A mesh visibility transaction is already active')
    stage=omni.usd.get_context().get_stage();root=stage.GetPrimAtPath(root_path)
    if not root:raise ValueError('Mesh visibility root does not exist: '+root_path)
    layer=stage.GetSessionLayer();backup=Sdf.Layer.CreateAnonymous('mesh_visibility_backup')
    rows=[]
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Imageable):continue
        imageable=UsdGeom.Imageable(prim);path=prim.GetPath().AppendProperty('visibility')
        existed=layer.GetPropertyAtPath(path) is not None
        if existed:
            Sdf.CreatePrimInLayer(backup,prim.GetPath())
            if not Sdf.CopySpec(layer,path,backup,path):raise RuntimeError('Visibility backup failed')
        rows.append({'path':str(prim.GetPath()),'attribute_path':str(path),
                     'had_session_property':existed,'composed_visibility_before':str(imageable.GetVisibilityAttr().Get()),
                     'effective_visibility_before':str(imageable.ComputeVisibility())})
    if not rows:raise ValueError('No imageable prims under mesh root')
    token=uuid.uuid4().hex
    _TRANSACTIONS[token]=(stage,layer,backup,rows,time.time())
    try:
        with Usd.EditContext(stage,layer):
            for row in rows:
                if not UsdGeom.Imageable(stage.GetPrimAtPath(row['path'])).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited):
                    raise RuntimeError('Visibility authoring failed')
    except BaseException:
        restore(token)
        raise
    return {'token':token,'root_path':root_path,'changed_wall_s':time.time(),'properties':rows,
            'geometry_or_transform_modified':False,'source_layer_modified':False}


def restore(token):
    from pxr import UsdGeom,Sdf
    if token not in _TRANSACTIONS:raise ValueError('Unknown visibility transaction')
    stage,layer,backup,rows,started=_TRANSACTIONS[token]
    for row in rows:
        path=Sdf.Path(row['attribute_path']);current=layer.GetPropertyAtPath(path)
        if current is not None:current.owner.RemoveProperty(current)
        if row['had_session_property']:
            if not Sdf.CopySpec(backup,path,layer,path):raise RuntimeError('Visibility restore failed')
    checked=[]
    for row in rows:
        prim=stage.GetPrimAtPath(row['path']);g=UsdGeom.Imageable(prim)
        actual=str(g.GetVisibilityAttr().Get());effective=str(g.ComputeVisibility())
        if actual!=row['composed_visibility_before'] or effective!=row['effective_visibility_before']:
            raise RuntimeError('Restored visibility differs at '+row['path'])
        checked.append({'path':row['path'],'visibility':actual,'effective_visibility':effective})
    del _TRANSACTIONS[token]
    return {'token':token,'restored_wall_s':time.time(),'transaction_started_wall_s':started,
            'all_properties_restored':True,'property_count':len(rows),'properties':checked}


def restore_pending():
    """Recover a begin reply lost after the scene edit; only this namespace owns these tokens."""
    results=[restore(token) for token in list(_TRANSACTIONS)]
    return {'all_properties_restored':True,'restored_wall_s':time.time(),'transactions':results}
