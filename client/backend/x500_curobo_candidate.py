"""Certify genuine native cspace seeds before optimizing their geometry.

Time is a proposal only. Success comes exclusively from the original native
control-grid and complete interpolation-buffer metrics/result processing.
"""
import hashlib
import inspect
import json
from fractions import Fraction
from pathlib import Path
import time

from x500_cubic_time_intervals import propose_dt
from x500_curobo_time import SOURCE_HASHES

PRIMARY_SOURCE_HASHES = dict(SOURCE_HASHES, **{
 'motion/motion_planner.py':'66557e0e9a99bba789437397b4274abd1687e75ed7459b4a499b475ff86a25d3',
 'solver/solver_core.py':'166ac67ad2e470ac5b262571c51717e2ada0e079bf2bd64989d818a7ac87f3e2',
 'solver/manager_seed.py':'271ec8f2d9b13f4962c0e25a5855289aa74651ee894ef6185fac3043a4f213bb',
 'solver/solver_trajopt_result.py':'32ad32838b473e5b6aa43c575bee5cb2d319e4c8a58d10de2cbcee772d5ec0f4',
 'util/trajectory_seed_generator.py':'9958bffb3b14959db9f1ea095db716223198afd0a830de03c30da5d88796db20',
 'util/trajectory.py':'d59bb79bbe1c2e81a0908981de0f3969f5b46e7bf5cfba58b01c949f921826e1',
 'state/state_joint_trajectory_ops.py':'e65303dbb43a2b99c1aa74dbb409fbee35458e116fdf687851b235a0683180c2',
})
FIELDS = ('position', 'velocity', 'acceleration', 'jerk')

def _source_binding(solver):
    root = Path(inspect.getfile(type(solver))).resolve().parents[1]
    actual = {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
              for name in PRIMARY_SOURCE_HASHES}
    if actual != PRIMARY_SOURCE_HASHES:
        raise RuntimeError('Primary native candidate dependency SHA mismatch')
    if getattr(solver, '_strict_cubic_time_adapter', None) is None:
        raise RuntimeError('Primary candidate requires the verified instance time adapter')
    return actual

def _boundary(js, label):
    import torch
    result = {}
    for field in FIELDS:
        v = getattr(js, field, None)
        if not torch.is_tensor(v) or v.dtype != torch.float32 or tuple(v.shape) != (1,5) or not bool(torch.isfinite(v).all().item()):
            raise ValueError('Unsupported primary '+label+' boundary '+field)
        result[field] = v[0].detach().cpu().tolist()
    return result

def _preflight(solver, current, goal):
    transition=solver.transition_model
    steps=transition.interpolation_steps
    if (transition.control_space.name!='BSPLINE_3' or transition.config.n_knots!=16
            or transition.action_dim!=5 or isinstance(steps,bool) or not isinstance(steps,int) or steps<=0
            or solver.config.max_batch_size!=1 or solver.config.num_seeds!=1):
        raise ValueError('Unsupported primary native factory layout')
    _boundary(current,'current');_boundary(goal,'goal')
    if current.joint_names!=solver.joint_names or goal.joint_names!=solver.joint_names:
        raise ValueError('Primary boundary joint order differs from native solver')
    _native_bounds(transition)

def _native_bounds(transition):
    import torch
    native_bounds=transition.get_state_bounds()
    bounds={}
    for field in FIELDS:
        v=getattr(native_bounds,field,None)
        if (not torch.is_tensor(v) or v.dtype!=torch.float32 or tuple(v.shape)!=(2,5)
                or not bool(torch.isfinite(v).all().item()) or not bool((v[0]<=v[1]).all().item())):
            raise ValueError('Unsupported primary native bound '+field)
        bounds[field]=v.detach().cpu().tolist()
    return bounds

def _require_metrics(metrics, label, require_convergence=False, horizon=None):
    import torch
    cc = getattr(metrics, 'costs_and_constraints', None)
    constraints = getattr(cc, 'constraints', None)
    names = getattr(constraints, 'names', [])
    values = getattr(constraints, 'values', [])
    if len(names) != len(values) or not {'cspace','self_collision','scene_collision'}.issubset(names):
        raise RuntimeError('Primary '+label+' missing original constraint domains')
    for name,value in zip(names,values):
        if (not torch.is_tensor(value) or value.ndim!=3 or value.shape[0]!=1 or value.numel()==0
                or (horizon is not None and value.shape[1]!=horizon)
                or (name=='cspace' and value.shape[2]!=5)
                or (name=='self_collision' and value.shape[2]!=1)
                or not bool(torch.isfinite(value).all().item())):
            raise RuntimeError('Primary '+label+' invalid original constraint values')
    if require_convergence:
        convergence = getattr(metrics, 'convergence', None)
        names = getattr(convergence, 'names', [])
        values = getattr(convergence, 'values', [])
        required = {'start_cspace_dist_tolerance','tool_pose_position_tolerance','tool_pose_orientation_tolerance','tool_pose_goalset_index'}
        if len(names) != len(values) or not required.issubset(names):
            raise RuntimeError('Primary native missing original convergence domains')
        if any(not torch.is_tensor(v) or v.numel()==0 or not bool(torch.isfinite(v).all().item()) for v in values):
            raise RuntimeError('Primary native invalid convergence values')

def certify_primary_candidate(solver, actions, current, goal, events, provenance):
    """Return a real original result or None for finite time rejection only."""
    import torch
    from curobo.types import JointState, GoalToolPose
    from curobo._src.solver.solve_mode import SolveMode
    from curobo._src.solver.solve_state import SolveState
    started = time.monotonic()
    hashes = _source_binding(solver)
    _preflight(solver,current,goal)
    transition = solver.transition_model
    steps = transition.interpolation_steps
    if not torch.is_tensor(actions) or actions.dtype != torch.float32 or tuple(actions.shape)!=(1,16,5) or not bool(torch.isfinite(actions).all().item()):
        raise ValueError('Unsupported primary native seed layout')
    start, target = _boundary(current,'current'), _boundary(goal,'goal')
    if not torch.equal(actions[0,-1], goal.position[0]):
        raise ValueError('Original primary seed does not terminate at requested goal')
    bounds = _native_bounds(transition)
    proposal = propose_dt(actions[0].detach().cpu().tolist(), start, target, steps, bounds,
                          solver.config.minimum_trajectory_dt, solver.config.maximum_trajectory_dt)
    event = {'stage':'genuine_primary_native_candidate','provenance':provenance,
             'source_hashes':hashes, 'optimized':False, 'proposal_only':True,
             'native_f32_final_gate_required':True, 'time_proposal':proposal}
    event['original_actions_f32_sha256']=hashlib.sha256(actions.detach().cpu().numpy().tobytes()).hexdigest()
    event['mathematical_helper_sha256']=hashlib.sha256((Path(__file__).parent/'x500_cubic_time_intervals.py').read_bytes()).hexdigest()
    event['boundary_and_native_limits_sha256']=hashlib.sha256(json.dumps(
        {'current':start,'goal':target,'bounds':bounds,'steps':steps,
         'minimum_dt':solver.config.minimum_trajectory_dt,'maximum_dt':solver.config.maximum_trajectory_dt},
        sort_keys=True,separators=(',',':')).encode()).hexdigest()
    events.append(event)
    if proposal['status'] != 'time_proposal_only':
        event.update(success=False, rejection='this frozen primary seed has no certified time cell',wall_s=time.monotonic()-started)
        return None
    dt = actions.new_tensor([proposal['dt_s']])
    low, high = map(Fraction,proposal['earliest_certified_cell_dt_rational'])
    if not low < Fraction(float(dt.item())) < high:
        event.update(success=False,rejection='F32 primary dt outside certified cell',wall_s=time.monotonic()-started)
        return None
    if not solver.config.minimum_trajectory_dt <= float(dt.item()) <= solver.config.maximum_trajectory_dt:
        raise RuntimeError('Primary F32 time exceeds original dt bounds')
    seed_goal = JointState.from_position(goal.position.reshape(1,1,5),joint_names=goal.joint_names)
    # Carry the true boundary derivatives, including nonzero values.
    for field in FIELDS[1:]:
        setattr(seed_goal,field,getattr(goal,field).reshape(1,1,5).clone())
    seed_goal.dt = dt.reshape(1,1)
    poses = solver.compute_kinematics(goal).tool_poses
    tool_goal = GoalToolPose(tool_frames=poses.tool_frames, position=poses.position.unsqueeze(3),quaternion=poses.quaternion.unsqueeze(3))
    solve_state = SolveState(solve_type=SolveMode.SINGLE,num_trajopt_seeds=1,batch_size=1,num_envs=1,num_goalset=1,tool_frames=poses.tool_frames)
    buffer, _ = solver._prepare_goal_buffer(solve_state,tool_goal,current,True,seed_goal,goal)
    solver._update_rollout_params(buffer)
    metrics = solver.metrics_rollout.compute_metrics_from_action(actions)
    _require_metrics(metrics,'native',True,(16+4)*steps+1)
    js = metrics.state.joint_state
    js.joint_names = current.joint_names
    js.knot = metrics.actions
    js.knot_dt = js.dt * steps
    dense_metrics,dense,last = solver._interpolate_and_compute_metrics(js)
    _require_metrics(dense_metrics,'interpolated',horizon=dense.shape[-2])
    result = solver._get_best_result(solver._get_result(actions,metrics,dense_metrics,dense,last,1,1),1)
    if result.success.numel()!=1:
        raise RuntimeError('Invalid primary original result layout')
    event.update(success=bool(result.success.all().item()),dt_f32_s=float(dt.item()),
                 wall_s=time.monotonic()-started,proposal_only=False,
                 success_source='Original complete native and dense metrics, convergence and result processing')
    from x500_curobo_plan import _compact_native_result_diagnostic
    event['original_result_metrics']=_compact_native_result_diagnostic(result)
    return result

def plan_cspace_attempt(planner, goal, current, round_index, events):
    """One original seed query, primary certification, then original optimization."""
    import torch
    solver = planner.trajopt_solver
    _source_binding(solver)
    _preflight(solver,current,goal)
    current = current.clone()
    seed = None
    if round_index > 0 and planner.graph_planner is not None:
        config = goal.position.view(1,1,-1).repeat(1,solver.config.num_seeds,1)
        seed = planner._get_graph_seed_trajectories(current,config)
        if seed is None:
            return None
    actions = solver.prepare_trajectory_seeds(1,1,current,
                  seed_config=goal.position.view(1,1,-1),seed_traj=seed)
    # Reuse this exact original seed if certification rejects it. This avoids a
    # second PRM query, and preserves original native seed/optimizer semantics.
    result = certify_primary_candidate(solver,actions,current,goal,events,
                 'original_PRM_seed' if seed is not None else 'original_direct_seed')
    if result is not None and bool(result.success.all().item()):
        return result
    return solver.solve_cspace(goal,current,seed_traj=actions.unsqueeze(1))
