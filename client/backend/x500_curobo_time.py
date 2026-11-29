"""Project-local per-instance proposal adapter, no native acceptance."""
import hashlib
import inspect
from fractions import Fraction
from pathlib import Path
import time
from x500_cubic_time_intervals import propose_dt

SOURCE_HASHES = {
 'solver/solver_trajopt.py':'4e656010fa0c128a1bba1b0f02f96a64b452f4eef45a7eb0fb395da06d0c0a37',
 'rollout/rollout_robot.py':'f2223fba4be66362e297f411a69f020483ae33b4c832d385f0ba3af9462ec32e',
 'transition/robot_state_transition.py':'d29eecbf42f377352a6acbe24e749ddcbe64c78915aa9aee8b16419a87159e99',
 'transition/fns_state_transition.py':'fe9b122da1d87b9bb80cb416998554931ffe5dadd5903934e46a373d0c5cbfe5',
 'types/control_space.py':'2a651623c9235b0c04ca37e5cb8472f0b27388957f7ee6c20fb8ff7a1be17016',
 'curobolib/kernels/trajectory/bspline/bspline_interpolation.cuh':'493c346799630188d8edee057744a98a8682234587cc4d737a95aec980276738',
 'curobolib/kernels/trajectory/bspline/bspline_boundary_constraint.cuh':'a2e6dc1acbd8449a58d5a87a2ac6a999406d79680633e2b37160a7b15f139176',
 'curobolib/kernels/trajectory/bspline/basis/bspline_basis_factored.cuh':'98bb7e059ad3c2396e4880d981a3aea8b12432422f1a1db98a1599d856e0ad93',
}

class TimeProposalUnavailable(RuntimeError):
    """The supported frozen model has no certified positive-width time cell."""

def bind_strict_cubic_time_proposals(solver,events):
    """Bind only this factory solver instance. Existing final native gates stay."""
    import torch
    if getattr(solver,'_strict_cubic_time_adapter',None) is not None:raise RuntimeError('Time adapter already bound')
    root=Path(inspect.getfile(type(solver))).resolve().parents[1]
    hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in SOURCE_HASHES}
    if hashes!=SOURCE_HASHES:raise RuntimeError('Original cubic time dependency SHA mismatch')
    rollout=solver.metrics_rollout
    transition=solver.transition_model
    cfg=transition.config
    if transition.control_space.name!='BSPLINE_3' or cfg.n_knots!=16 or transition.action_dim!=5:
        raise ValueError('Unsupported original factory cubic layout')
    steps=transition.interpolation_steps
    if isinstance(steps,bool) or not isinstance(steps,int) or steps<=0:raise ValueError('Invalid original interpolation steps')
    if getattr(rollout,'_use_cuda_graph',False):raise ValueError('CUDA graph rollout unsupported by instance adapter')
    original_state=rollout.compute_state_from_action
    original_dt=solver.compute_trajectory_dt
    original_prepare=solver.prepare_trajectory_seeds
    original_optimize=solver.optimizer.optimize
    phase={'name':'uninitialized'}
    pending={}
    frozen_configuration=(transition.control_space.name,cfg.n_knots,transition.action_dim,steps,
                          solver.config.minimum_trajectory_dt,solver.config.maximum_trajectory_dt)
    def check_configuration():
        actual=(transition.control_space.name,cfg.n_knots,transition.action_dim,transition.interpolation_steps,
                solver.config.minimum_trajectory_dt,solver.config.maximum_trajectory_dt)
        if solver.metrics_rollout is not rollout or solver.transition_model is not transition or actual!=frozen_configuration:
            raise ValueError('Original cubic time configuration changed after binding')
    fields=('position','velocity','acceleration','jerk')

    def prepare_seeds(*args,**kwargs):
        check_configuration()
        pending.clear();phase['name']='preparing_seed'
        result=original_prepare(*args,**kwargs)
        phase['name']='supplied_seed'
        return result

    def optimize(*args,**kwargs):
        check_configuration()
        pending.clear();phase['name']='optimizing'
        result=original_optimize(*args,**kwargs)
        phase['name']='optimized_action'
        return result

    def scalar_index(tensor,label):
        if not torch.is_tensor(tensor) or tuple(tensor.shape)!=(1,1) or tensor.dtype not in (torch.int32,torch.int64):
            raise ValueError(label+' must be one original integer batch index')
        result=int(tensor.item())
        if result<0:raise ValueError(label+' must be nonnegative')
        return result

    def boundary(state,index,label,goal=False):
        output={}
        for field in fields:
            array=getattr(state,field,None)
            expected_rank=3 if goal else 2
            if not torch.is_tensor(array) or array.dtype!=torch.float32 or array.ndim!=expected_rank or array.shape[-1]!=5 or (goal and array.shape[1]!=1):
                raise ValueError(label+' original state layout unsupported')
            flat=array.reshape(-1,5)
            if index>=len(flat) or not bool(torch.isfinite(flat[index]).all().item()):raise ValueError(label+' boundary index or finite value invalid')
            output[field]=flat[index].detach().clone()
        return output

    def capture_state(actions,*args,**kwargs):
        check_configuration()
        if phase['name'] not in ('supplied_seed','optimized_action'):
            raise ValueError('Original time rollout has no explicit seed or optimized phase')
        if not torch.is_tensor(actions) or actions.dtype!=torch.float32 or tuple(actions.shape)!=(1,16,5) or not bool(torch.isfinite(actions).all().item()):
            raise ValueError('Unsupported or nonfinite original free action tensor')
        goal=rollout._metrics_goal
        ci=scalar_index(goal.idxs_current_js,'current')
        gi=scalar_index(goal.idxs_seed_goal_js,'seed goal')
        flag=goal.seed_enable_implicit_goal_js
        if not torch.is_tensor(flag) or flag.dtype!=torch.uint8 or flag.ndim!=2 or flag.shape[1]!=1 or gi>=flag.numel() or int(flag.reshape(-1)[gi].item())!=1:
            raise ValueError('Only verified original implicit goal is supported')
        current=boundary(goal.current_js,ci,'current')
        target=boundary(goal.seed_goal_js,gi,'seed goal',goal=True)
        clone=actions.detach().clone()
        state=original_state(actions,*args,**kwargs)
        trajectory=state.joint_state
        if tuple(trajectory.position.shape)!=(1,(16+4)*steps+1,5):raise ValueError('Original native grid differs')
        pending.clear();pending.update(trajectory=trajectory,actions=clone,current=current,target=target,current_index=ci,goal_index=gi,phase=phase['name'])
        return state

    def compute_dt(trajectory,epsilon=1e-3,scale_dt=True):
        check_configuration()
        if scale_dt is not True or epsilon!=1e-3:raise ValueError('Unsupported original time request semantics')
        if pending.get('trajectory') is not trajectory:raise ValueError('Time request does not match captured original action state')
        if pending['phase']!=phase['name']:raise ValueError('Original time phase changed after action rollout')
        if not torch.is_tensor(trajectory.dt) or trajectory.dt.dtype!=torch.float32 or tuple(trajectory.dt.shape)!=(1,):raise ValueError('Original trajectory dt layout unsupported')
        goal=rollout._metrics_goal
        flag=goal.seed_enable_implicit_goal_js
        if not torch.is_tensor(flag) or flag.dtype!=torch.uint8 or flag.ndim!=2 or flag.shape[1]!=1 or pending['goal_index']>=flag.numel() or int(flag.reshape(-1)[pending['goal_index']].item())!=1:
            raise ValueError('Implicit goal changed after original action rollout')
        if scalar_index(goal.idxs_current_js,'current')!=pending['current_index'] or scalar_index(goal.idxs_seed_goal_js,'seed goal')!=pending['goal_index']:
            raise ValueError('Boundary indexes changed after original action rollout')
        for name,fresh in (('current',boundary(goal.current_js,pending['current_index'],'current')),
                           ('target',boundary(goal.seed_goal_js,pending['goal_index'],'seed goal',goal=True))):
            if any(not torch.equal(fresh[field],pending[name][field]) for field in fields):raise ValueError('Boundary changed after original action rollout')
        if phase['name']=='supplied_seed':
            # Seeds are optimizer inputs, never executable/certified outputs.
            # Preserve the original native initialization even when this seed
            # has no strictly feasible time; optimization may change its shape.
            result=original_dt(trajectory,epsilon=epsilon,scale_dt=scale_dt)
            events.append({'stage':'native_supplied_seed_time_initialization',
                           'phase':'supplied_seed','certified':False,'executable':False,
                           'source_hashes':hashes,'old_dt_s':trajectory.dt.detach().cpu().tolist(),
                           'dt_s':result.detach().cpu().tolist(),
                           'acceptance':'Optimization and all original native final gates remain required'})
            pending.clear()
            return result
        native_limits=transition.get_state_bounds();bounds={}
        for name in fields:
            limit=getattr(native_limits,name,None)
            if not torch.is_tensor(limit) or limit.dtype!=torch.float32 or tuple(limit.shape)!=(2,5) or not bool(torch.isfinite(limit).all().item()):raise ValueError('Original native '+name+' limits unsupported')
            bounds[name]=limit.detach().cpu().tolist()
        start={name:pending['current'][name].cpu().tolist() for name in fields}
        target={name:pending['target'][name].cpu().tolist() for name in fields}
        tick=time.monotonic()
        proposal=propose_dt(pending['actions'][0].cpu().tolist(),start,target,steps,bounds,solver.config.minimum_trajectory_dt,solver.config.maximum_trajectory_dt)
        event={'stage':'strict_cubic_time_proposal','proposal_only':True,'native_f32_final_gate_required':True,
               'phase':'optimized_action','source_hashes':hashes,'old_dt_s':trajectory.dt.detach().cpu().tolist(),'wall_s':time.monotonic()-tick,
               'current_index':pending['current_index'],'goal_index':pending['goal_index'],**proposal}
        events.append(event)
        if proposal['status']!='time_proposal_only':raise TimeProposalUnavailable('No certified positive-width time cell for frozen optimized action; not physical/global infeasibility')
        result=trajectory.dt.new_tensor([proposal['dt_s']])
        # CPU helper verified the float64 representative. Casting to native F32
        # must stay inside the certified real cell; final derivative/geometry
        # computations still receive their original strict native validation.
        a,b=map(Fraction,proposal['earliest_certified_cell_dt_rational'])
        if not a<Fraction(float(result.item()))<b:raise TimeProposalUnavailable('Native F32 dt is outside certified time cell')
        pending.clear()
        return result

    rollout.compute_state_from_action=capture_state
    solver.compute_trajectory_dt=compute_dt
    solver.prepare_trajectory_seeds=prepare_seeds
    solver.optimizer.optimize=optimize
    handle={'compute_state_from_action':original_state,'compute_trajectory_dt':original_dt,'source_hashes':hashes,
            'prepare_trajectory_seeds':original_prepare,'optimize':original_optimize,
            'acceptance':'All original native control/interpolated/dynamics/world/self/segment gates required'}
    solver._strict_cubic_time_adapter=handle
    return handle
