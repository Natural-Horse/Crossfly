import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--episodes',type=Path,nargs='+',required=True);p.add_argument('--total',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.total<1 or len(a.episodes)>a.total:raise ValueError('Invalid scheduled total')
rows=[json.loads((d/'relative_metrics.json').read_text()) for d in a.episodes]
ids=[r['trajectory_id'] for r in rows]
if len(ids)!=len(set(ids)):raise ValueError('Duplicate trajectory: select exactly one attempt per trajectory')
keys=['pick_nav_sr','grasp_success','place_nav_sr','placement_success','task_success']
counts={k:sum(r.get(k) is True for r in rows) for k in keys}
# These are individual stage outcomes, not conditional probabilities; original stage flags stay intact.
irr=sum(r.get('pick_nav_irr') is True for r in rows)
result={'scheduled':a.total,'completed':len(rows),'counts':counts,'stage_SR':{k:v/a.total for k,v in counts.items()},'IRR_pick':irr/counts['pick_nav_sr'] if counts['pick_nav_sr'] else None,'IRR_pick_numerator':irr,'IRR_pick_denominator':counts['pick_nav_sr'],'placement_thresholds_m':sorted({r['success_thresholds_m']['released_mesh_center_to_place_gt_xy'] for r in rows})}
if len(result['placement_thresholds_m'])>1:raise ValueError('Mixed scoring thresholds')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
