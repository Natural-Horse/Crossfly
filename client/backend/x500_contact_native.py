"""Native GPU evidence for the explicit pregrasp finger-contact phase.

No payload or table-support exemptions exist here. Native three-sample swept
queries accompany, and never replace, the independent CPU continuous proof.
"""
import hashlib
import importlib.metadata
import math
import copy
from pathlib import Path

import numpy as np

from x500_contact_approach import PHASE
from x500_grasp_candidates import FINGER_LINKS
from x500_curobo_plan import (_complete_self_collision_pairs, _native_sphere_capacity,
    _record_cuda, configure_mesh_query_range, _SWEEP_SOURCE_SHA256,
    _SELF_COLLISION_PAIRS_SOURCE_SHA256)
from x500_support_departure import _json_sha


def _sha_array(array):
    return hashlib.sha256(np.asarray(array, dtype='<f8').tobytes()).hexdigest()


def _numeric_vector(value, size, label):
    from x500_grasp_candidates import _vector
    if any(isinstance(item,(bool,np.bool_)) for item in np.asarray(value,dtype=object).flat):
        raise ValueError(label+' must not contain booleans')
    return _vector(value,size,label)


def native_query_inputs(prepared):
    """Validate and retain every source triangle, sphere and original self pair."""
    binding = prepared['binding']
    if prepared.get('phase') != PHASE or prepared['geometry_binding_sha256'] != _json_sha(binding):
        raise ValueError('Native contact query phase/binding differs from frozen inputs')
    spheres = np.asarray(prepared['world_spheres_start'], dtype=float)
    names = prepared['sphere_link_names']
    if (spheres.shape != (len(names), 4) or not len(spheres) or
            not np.isfinite(spheres).all() or np.any(spheres[:, 3] <= 0) or len(spheres) >= 32768):
        raise ValueError('Native contact query requires all original finite positive spheres')
    if _sha_array(spheres) != binding['world_sphere_cover_sha256'] or len(spheres) != binding['robot_sphere_count']:
        raise ValueError('Frozen complete contact sphere cover changed')
    if set(names) != set(prepared['raw_groups']) or any('payload' in name.lower() for name in names):
        raise ValueError('Contact approach cannot contain attached payload geometry')
    mask = np.asarray(prepared['nonfinger_mask'])
    expected_mask = np.asarray([name not in FINGER_LINKS for name in names])
    if (mask.dtype.kind != 'b' or mask.shape != expected_mask.shape or
            not np.array_equal(mask, expected_mask) or int(mask.sum()) != binding['nonfinger_sphere_count'] or
            binding['finger_target_exempt_links'] != sorted(FINGER_LINKS) or binding['finger_world_exempt_links'] != []):
        raise ValueError('Only the two original fingers may be exempt from target queries')
    context = prepared['context']
    if _json_sha(context.ignores) != binding['self_collision_ignore_sha256']:
        raise ValueError('Original symmetric self collision filters changed')
    triangles = np.asarray(context.world.triangles, dtype=float)
    if (triangles.shape != (binding['world_triangle_count'],3,3) or not np.isfinite(triangles).all() or
            context.world_hash != binding['world_mesh_sha256']):
        raise ValueError('Complete original world triangle geometry is unavailable')
    if _sha_array(triangles) != binding['world_triangle_cover_sha256']:
        raise ValueError('Frozen complete world triangle geometry changed')
    if _json_sha(names) != binding['sphere_link_ownership_sha256'] or hashlib.sha256(mask.tobytes()).hexdigest() != binding['nonfinger_mask_sha256']:
        raise ValueError('Frozen sphere ownership or intentional-contact mask changed')
    hulls = context.target_hulls
    target_sha = hashlib.sha256(b''.join(np.asarray(h[0],dtype='<f8').tobytes() for h in hulls)).hexdigest()
    if len(hulls) != binding['target_piece_count'] or not hulls or target_sha != binding['target_cube_triangle_cover_sha256']:
        raise ValueError('All original padded target pieces must be retained unchanged')
    target_meshes = []
    for index, hull in enumerate(hulls):
        tri, equations = np.asarray(hull[0],dtype=float), np.asarray(hull[1],dtype=float)
        if tri.ndim != 3 or tri.shape[1:] != (3,3) or equations.shape != (len(tri),4) or not np.isfinite(tri).all() or not np.isfinite(equations).all():
            raise ValueError('Original native target hull has invalid triangles/planes')
        oriented = tri.copy()
        normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        outward = np.einsum('ij,ij->i',normal,equations[:,:3])
        if np.any(outward == 0):
            raise ValueError('Original target cube triangle is degenerate')
        reverse = outward < 0
        oriented[reverse] = oriented[reverse][:,[0,2,1]]
        target_meshes.append({'name':'original_contact_target_piece_'+str(index),
                             'vertices':oriented.reshape(-1,3),
                             'faces':np.arange(oriented.size//3).reshape(-1,3)})
    # Production factory retains the same BODY float32 vertices and native pose
    # as ordinary planning. Verify its full world-space hulls before using that
    # representation, avoiding a second float32 rounding in world coordinates.
    original_meshes = prepared.get('native_target_meshes_world')
    if original_meshes is not None:
        from scipy.spatial import ConvexHull
        from x500_grasp_geometry import quaternion_rotation_xyzw
        if len(original_meshes) != len(hulls):
            raise ValueError('Native target representation omitted an original piece')
        rebuilt = []
        for mesh in original_meshes:
            vertices = np.asarray(mesh['vertices'],dtype=float)
            faces = np.asarray(mesh['faces'])
            pose = mesh['pose']
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all() or faces.dtype.kind not in 'iu' or faces.ndim != 2 or faces.shape[1] != 3 or np.any(faces < 0) or np.any(faces >= len(vertices)):
                raise ValueError('Original native target mesh is invalid')
            world_vertices = vertices @ quaternion_rotation_xyzw([*pose[4:],pose[3]]).T+pose[:3]
            hull = ConvexHull(world_vertices)
            rebuilt.append(world_vertices[hull.simplices])
        if hashlib.sha256(b''.join(np.asarray(t,dtype='<f8').tobytes() for t in rebuilt)).hexdigest() != target_sha:
            raise ValueError('Native BODY target representation differs from complete CPU hulls')
        target_meshes = [{'name':m['name'],'vertices':np.asarray(m['vertices']),
                          'faces':np.asarray(m['faces']),'pose':m['pose']} for m in original_meshes]
    raw = []
    for name in dict.fromkeys(names):
        centers, radii = prepared['raw_groups'][name]
        group = np.column_stack((centers,radii))
        if group.shape != (names.count(name),4) or not np.isfinite(group).all() or np.any(group[:,3] <= 0):
            raise ValueError('Original nominal self cover lost a sphere')
        raw.append(group)
    nominal = np.concatenate(raw)
    if _sha_array(nominal) != binding['nominal_self_cover_sha256']:
        raise ValueError('Frozen nominal self collision cover changed')
    pairs = _complete_self_collision_pairs(names,context.ignores)
    delta = np.asarray(prepared['translation_world_m'],dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all() or not 0 < np.linalg.norm(delta) <= .05:
        raise ValueError('Native contact translation must match a finite bounded approach')
    if not np.array_equal(delta,np.asarray(binding['base_end_world_m'])-binding['base_start_world_m']):
        raise ValueError('Contact query translation differs from frozen domain')
    end = spheres.copy();end[:,:3] += delta
    return {'world_triangles':triangles,'target_meshes':target_meshes,
            'world_sphere_endpoints':np.stack((spheres,end)), 'target_mask':mask,
            'nominal_self_spheres':nominal,'self_pairs':pairs}


def native_contact_approach_queries(prepared, events=None):
    """Compute source-bound full endpoint/swept GPU costs; no CPU substitution."""
    inputs = native_query_inputs(prepared)
    import torch
    import curobo._src.runtime as runtime
    runtime.kernel_backend = 'cuda_core'
    from curobo.scene import Scene, Mesh
    from curobo._src.geom.collision import wp_sweep_collision_kernel
    from curobo._src.robot.types import self_collision_params
    from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from curobo._src.geom.collision.buffer_collision import CollisionBuffer
    from curobo._src.robot.kinematics.kinematics_state import KinematicsState
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo._src.robot.types.self_collision_params import SelfCollisionKinematicsCfg
    from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
    from curobo._src.cost.cost_self_collision import SelfCollisionCost
    if not torch.cuda.is_available():
        raise RuntimeError('Native contact approach requires CUDA')
    for module, expected in ((wp_sweep_collision_kernel,_SWEEP_SOURCE_SHA256),
                             (self_collision_params,_SELF_COLLISION_PAIRS_SOURCE_SHA256)):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Native contact query requires the verified complete collision dependencies')
    events = events if events is not None else []
    _record_cuda(events,'contact_approach:before_native')
    _native_sphere_capacity(len(inputs['nominal_self_spheres']),events)
    cfg = DeviceCfg()
    world = inputs['world_triangles']
    world_meshes = [{'name':'original_complete_contact_world','vertices':world.reshape(-1,3),
                     'faces':np.arange(world.size//3).reshape(-1,3)}]
    def query(meshes, endpoints, label):
        checker = SceneCollision.from_config(SceneCollisionCfg(device_cfg=cfg,scene_model=Scene(mesh=[
            Mesh(name=m['name'],vertices=m['vertices'].tolist(),faces=m['faces'].tolist(),
                 pose=m.get('pose',[0,0,0,1,0,0,0])) for m in meshes])))
        query_range = configure_mesh_query_range(checker,float(endpoints[:,:,3].max()),0.)
        events.append({'stage':'contact_approach:mesh_query_range:'+label,**query_range})
        tensor = torch.as_tensor(np.ascontiguousarray(endpoints[None]),device='cuda',dtype=torch.float32).contiguous()
        buffer = CollisionBuffer.from_shape(tensor.shape,cfg)
        state = KinematicsState(robot_spheres=tensor)
        weight,activation = torch.ones(1,device='cuda'),torch.zeros(1,device='cuda')
        distance = checker.get_sphere_distance(state,buffer,weight,activation).detach().cpu().numpy().reshape(2,-1).copy()
        swept = checker.get_swept_sphere_distance(state,buffer,weight,activation,
            trajectory_dt=torch.ones(1,device='cuda'),enable_speed_metric=False).detach().cpu().numpy().reshape(2,-1).copy()
        if not np.isfinite(distance).all() or not np.isfinite(swept).all() or np.any(distance < 0) or np.any(swept < 0):
            raise RuntimeError('Native contact query returned invalid collision costs')
        return distance,swept
    world_distance,world_swept = query(world_meshes,inputs['world_sphere_endpoints'],'world_all_robot')
    target_distance,target_swept = query(inputs['target_meshes'],
        inputs['world_sphere_endpoints'][:,inputs['target_mask']],'target_all_nonfinger')
    nominal = inputs['nominal_self_spheres'];pairs = inputs['self_pairs']
    self_cfg = SelfCollisionKinematicsCfg(num_spheres=len(nominal),sphere_padding=torch.zeros(len(nominal),device='cuda'),
        collision_pairs=torch.as_tensor(pairs,device='cuda',dtype=torch.int16).contiguous())
    cost = SelfCollisionCost(SelfCollisionCostCfg(weight=1.,device_cfg=cfg,self_collision_kin_config=self_cfg))
    cost.setup_batch_tensors(1,1)
    tensor = torch.as_tensor(np.ascontiguousarray(nominal),device='cuda',dtype=torch.float32).reshape(1,1,len(nominal),4)
    self_distance = float(cost.forward(tensor).detach().cpu().reshape(-1)[0])
    if not math.isfinite(self_distance) or self_distance < 0:
        raise RuntimeError('Native contact self query returned invalid cost')
    torch.cuda.synchronize()
    _record_cuda(events,'contact_approach:after_native')
    binding = prepared['binding']
    receipt = {key:binding[key] for key in ('world_mesh_sha256','world_sphere_cover_sha256',
        'world_triangle_cover_sha256','nominal_self_cover_sha256','sphere_link_ownership_sha256',
        'nonfinger_mask_sha256','target_cube_triangle_cover_sha256','robot_sphere_count','nonfinger_sphere_count','target_piece_count')}
    receipt.update(phase=PHASE,geometry_binding_sha256=prepared['geometry_binding_sha256'],
        complete_self_pair_count=len(pairs),finger_world_included=True,
        finger_target_exempt_only_contact_phase=True,native_sweep_steps=3,
        swept={'robot_world_valid':bool(np.all(world_swept == 0)),
               'nonfinger_target_valid':bool(np.all(target_swept == 0))},
        world_endpoint_penetration_cost_m=world_distance.tolist(),target_endpoint_penetration_cost_m=target_distance.tolist(),
        world_swept_penetration_cost_m=world_swept.tolist(),target_swept_penetration_cost_m=target_swept.tolist(),
        native_self_penetration_cost_m2=self_distance,nominal_self_cover_sha256=_sha_array(nominal),
        native_self_scope='original complete nominal self cover; CPU proves correlated joint-error tube',
        native_version=importlib.metadata.version('nvidia-curobo'),gpu=torch.cuda.get_device_name(),
        native_swept_scope='three-step native evidence; independent complete CPU continuity is mandatory')
    for index,name in enumerate(('start','end')):
        receipt[name]={'robot_world_valid':bool(np.all(world_distance[index] == 0)),
                       'nonfinger_target_valid':bool(np.all(target_distance[index] == 0)),
                       'self_collision_valid':self_distance == 0}
    return receipt


def audit_contact_approach_request(request, diagnostics=None):
    """One independent source-complete approach audit, never an arm plan."""
    from x500_curobo_plan import validate_request
    from x500_grasp_candidates import GraspCandidateContext
    from x500_grasp_geometry import SO100GraspGeometry, quaternion_rotation_xyzw
    from x500_contact_approach import prepare_contact_approach, certify_contact_approach
    from x500_target_collision import target_meshes
    if (request.get('kind') != 'contact_approach_audit' or 'segments' in request or
            'payload_spheres' in request or 'support_departure' in request):
        raise ValueError('Contact approach requires an independent request without arm segments/payload/support')
    model = validate_request(request,require_segments=False)
    approach = request['contact_approach']
    pose = approach['base_pose_world']
    position = _numeric_vector(pose['position_xyz'],3,'actual contact base position')
    quaternion = _numeric_vector(pose['quaternion_wxyz'],4,'actual contact base rotation')
    if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all() or not np.isfinite(quaternion).all() or abs(np.linalg.norm(quaternion)-1) > 1e-3:
        raise ValueError('Actual contact base frame is invalid')
    xyzw = [*quaternion[1:],quaternion[0]]
    rotation = quaternion_rotation_xyzw(xyzw)
    world_pose = request['world_mesh']['pose']
    if not (np.allclose(world_pose[:3],-rotation.T@position,rtol=0,atol=1e-8) and
            np.allclose(quaternion_rotation_xyzw([*world_pose[4:],world_pose[3]]),rotation.T,rtol=0,atol=1e-8)):
        raise ValueError('Original complete world pose differs from actual contact frame')
    target = copy.deepcopy(approach['target_pose_world'])
    for field in ('position_world_m','com_body_m','com_world_m','linear_velocity_world_m_s','angular_velocity_world_rad_s'):
        _numeric_vector(target[field],3,'actual target '+field)
    actual_target_q = _numeric_vector(target['quaternion_xyzw'],4,'actual target quaternion')
    if abs(np.linalg.norm(actual_target_q)-1) > 1e-3:
        raise ValueError('Actual target rotation is invalid')
    coverage = approach['native_target_coverage']
    pieces = approach['native_target_pieces']
    if not isinstance(pieces,dict) or len(pieces) != 1 or set(coverage['padding_m_by_link']) != set(pieces):
        raise ValueError('Contact approach requires one original rigid target and its complete coverage')
    name = next(iter(pieces))
    if coverage['native_hull_counts'][name] != len(pieces[name]):
        raise ValueError('Complete original target piece count differs from coverage')
    arrays = {}
    for link, group in pieces.items():
        arrays[link] = []
        for piece in group:
            raw = np.asarray(piece)
            if raw.dtype.kind not in 'fiu' or raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 4 or not np.isfinite(raw).all():
                raise ValueError('Original raw target piece has invalid complete vertices')
            arrays[link].append(np.asarray(raw,dtype='<f8'))
        if hashlib.sha256(b''.join(p.tobytes() for p in arrays[link])).hexdigest() != coverage['native_geometry_sha256_by_link'][link]:
            raise ValueError('Original raw target link source hash differs from coverage')
    raw_hash = hashlib.sha256(b''.join(link.encode()+p.tobytes() for link in sorted(arrays) for p in arrays[link])).hexdigest()
    if raw_hash != coverage['native_geometry_sha256']:
        raise ValueError('Original complete raw target source hash differs from coverage')
    expected = target_meshes(pieces,coverage,target['position_world_m'],target['quaternion_xyzw'],
                             position,xyzw,.002,.01)
    if expected != request.get('target_meshes'):
        raise ValueError('Original contact target meshes differ from actual source/pose/padding')
    target['contact_padding_m'] = coverage['padding_m_by_link'][name]
    if (np.linalg.norm(target['linear_velocity_world_m_s']) > .01 or
            np.linalg.norm(target['angular_velocity_world_rad_s']) > .03):
        raise ValueError('Actual original target must settle before contact approach')
    collision_model = copy.deepcopy(request)
    collision_model['world_mesh']['pose'] = [0.,0.,0.,1.,0.,0.,0.]
    geometry = SO100GraspGeometry()
    if Path(geometry.urdf_path).resolve() != Path(model['source_urdf']).resolve():
        raise ValueError('Contact geometry must use the shared original URDF')
    context = GraspCandidateContext(geometry=geometry,native_target_pieces=pieces,target_state=target,
        collision_model=collision_model,base_quaternion_xyzw=xyzw,locked_joints=request['lock_joints'],
        collision_radius_m=approach['collision_radius_m'],robot_body_properties=approach['robot_body_properties'])
    if context.section.native_geometry_sha256 != raw_hash:
        raise ValueError('Original target section source differs from complete native coverage')
    budgets = approach['budgets']
    if set(budgets) != {'joint_rad','base_translation_m','base_rotation_rad','joint_rad_by_name'}:
        raise ValueError('Contact approach must identify every original tracking budget')
    for key,expected in (('joint_rad',.02),('base_translation_m',.005),('base_rotation_rad',.01)):
        if isinstance(budgets[key],bool) or not isinstance(budgets[key],(int,float)) or budgets[key] != expected:
            raise ValueError('Contact approach cannot change original tracking budgets')
    bounds = budgets['joint_rad_by_name']
    if set(bounds) != set((*request['active_joint_names'],*request['lock_joints'])) or any(isinstance(v,bool) or not isinstance(v,(int,float)) or v != .02 for v in bounds.values()):
        raise ValueError('Contact approach must retain all original .02 rad joint bounds')
    delta = _numeric_vector(approach['translation_world_m'],3,'actual contact translation')
    from x500_so100_robot import GRIPPER_JOINT_NAME
    prepared = prepare_contact_approach(context,arm_q=model['current_q'],
        jaw_open_rad=request['lock_joints'][GRIPPER_JOINT_NAME],base_start_world_m=position,
        base_end_world_m=position+delta,
        budgets=budgets,actual_state={'physics_step':approach['physics_step'],
            'physics_time_s':approach['physics_time_s'],'base_pose_world':pose,'target_pose_world':target})
    prepared['native_target_meshes_world'] = target_meshes(pieces,coverage,
        target['position_world_m'],target['quaternion_xyzw'],np.zeros(3),[0,0,0,1],.002,.01)
    cpu = certify_contact_approach(prepared)
    if diagnostics is not None:
        diagnostics.append({'stage':'contact_approach:continuous_precheck',
                            'geometry_binding_sha256':prepared['geometry_binding_sha256'],
                            'audits':cpu['audits'],'native_not_yet_queried':True})
    if cpu.get('continuous_geometry_certified') is not True:
        raise RuntimeError('Complete continuous contact approach geometry rejected the frozen domain')
    native = native_contact_approach_queries(prepared,diagnostics)
    certificate = certify_contact_approach(prepared,native_queries=native)
    if certificate.get('certified') is not True:
        raise RuntimeError('Complete native/continuous contact approach geometry was not certified')
    if diagnostics is not None:
        diagnostics.append({'stage':'contact_approach:continuous_certificate',
                            'geometry_binding_sha256':prepared['geometry_binding_sha256'],
                            'audits':certificate['audits']})
    return {'schema_version':1,'kind':'contact_approach_audit','command_id':request['command_id'],
            'request_id':request['request_id'],'status':'audited','audit_certified':True,
            'request_sha256':_json_sha(request),'certificate':certificate,'native_query_metadata':native}
