import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from benchmark_eval.relative_metrics import score_relative_episode
p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True);p.add_argument('--trajectory',type=Path,required=True);p.add_argument('--placement-threshold',type=float,default=.75);a=p.parse_args()
r=score_relative_episode(a.episode,a.trajectory,released_xy_threshold_m=a.placement_threshold)
print(json.dumps(r,indent=2))
