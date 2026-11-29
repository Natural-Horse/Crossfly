"""Audited asset-specific evaluator mesh selection; no size/distance heuristics."""
import hashlib
import json
from pathlib import Path
import numpy as np

RULE_PATH=Path(__file__).with_name('x500_target_mesh_selection_rule.json')
RULE=json.loads(RULE_PATH.read_text())
RULE_SHA256=hashlib.sha256(RULE_PATH.read_bytes()).hexdigest()


def digest(array,dtype):
    return hashlib.sha256(np.ascontiguousarray(array,dtype=dtype).tobytes()).hexdigest()


def select_mesh_records(records):
    """Records contain original local points; never transform or modify geometry."""
    expected={x['relative_path']:x for x in RULE['meshes']}
    signatures=[]
    for row in records:
        points=np.asarray(row['points'])
        if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Invalid actual target Mesh.points: '+row['path'])
        signatures.append({'relative_path':row['relative_path'],'point_count':len(points),
            'points_sha256_f32_le':digest(points,'<f4'),
            'counts_sha256_i32_le':digest(row['counts'],'<i4'),
            'indices_sha256_i32_le':digest(row['indices'],'<i4'),
            'relative_to_root':np.asarray(row['relative_to_root']).tolist(),
            'reset_xform_stack':bool(row['reset_xform_stack'])})
    # Recognize the complete layout or four distinct audited components. A shared
    # bottle cap/label alone must not make another asset subject to this rule.
    known_hashes={x['points_sha256_f32_le'] for x in expected.values()}
    candidate=(set(expected).issubset({x['relative_path'] for x in signatures})
               or len(known_hashes & {x['points_sha256_f32_le'] for x in signatures})>=4)
    applied=False
    if candidate:
        if len(signatures)!=len(expected) or {x['relative_path'] for x in signatures}!=set(expected):
            raise ValueError('Audited target asset mesh set changed; explicit geometry review required')
        for row in signatures:
            reference=expected[row['relative_path']]
            for key in ('point_count','points_sha256_f32_le','counts_sha256_i32_le','indices_sha256_i32_le','reset_xform_stack'):
                if row[key]!=reference[key]:
                    raise ValueError('Audited target asset signature mismatch: '+row['relative_path']+' '+key)
            if not np.array_equal(row['relative_to_root'],reference['relative_to_root']):
                raise ValueError('Audited target asset relative hierarchy transform changed: '+row['relative_path'])
        applied=True
    excluded=set(RULE['exclude_relative_paths']) if applied else set()
    selected=[x for x in records if x['relative_path'] not in excluded]
    if not selected:raise ValueError('Target has no selected actual Mesh.points')
    evidence={'policy':'explicit_asset_geometry_signature_only','rule_version':RULE['rule_version'],
        'rule_sha256':RULE_SHA256,'rule_applied':applied,'source_asset_sha256':RULE['asset_sha256'] if applied else None,
        'included_mesh_paths':[x['path'] for x in selected],
        'excluded_mesh_paths':[x['path'] for x in records if x['relative_path'] in excluded],
        'mesh_signatures':signatures,'point_bytes':'float32 little-endian','topology_bytes':'int32 little-endian',
        'relative_transform_method':'USD_XformCache.ComputeRelativeTransform_column_vector',
        'reason':'confirmed detached planar artifact in f27134d3 asset' if applied else 'no audited asset rule matched'}
    return selected,evidence


def collect_target_meshes(root,cache=None):
    from pxr import Usd,UsdGeom
    cache=cache or UsdGeom.XformCache();records=[];empty_paths=[]
    for child in Usd.PrimRange(root):
        if not child.IsA(UsdGeom.Mesh):continue
        mesh=UsdGeom.Mesh(child);points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        if points.size==0:
            empty_paths.append(str(child.GetPath()));continue
        if points.ndim!=2 or points.shape[1]!=3:
            raise ValueError('Malformed target Mesh.points: '+str(child.GetPath()))
        relative,reset=cache.ComputeRelativeTransform(child,root)
        records.append({'path':str(child.GetPath()),'relative_path':str(child.GetPath().MakeRelativePath(root.GetPath())),
            'points':points,'counts':np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=np.int32),
            'indices':np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=np.int32),
            'relative_to_root':np.asarray(relative,dtype=float).T,'reset_xform_stack':reset})
    selected,evidence=select_mesh_records(records)
    evidence['empty_mesh_paths_not_in_geometry']=empty_paths
    return [(row['path'],row['points']) for row in selected],evidence
