"""Run an explicit evaluation manifest, grouping episodes by scene."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1]
records=json.loads(a.manifest.read_text())['episodes']
ids=[r['trajectory_id'] for r in records]
if len(set(ids))!=len(ids):raise ValueError('Duplicate trajectory IDs')
base=a.manifest.resolve().parent
resolve=lambda v:str((base/v).resolve()) if not Path(v).is_absolute() else v
commands=[]
for r in sorted(records,key=lambda r:(r['scene'],r['trajectory_id'])):
 output=a.output.resolve()/r['scene']/r['trajectory_id']/'attempt_01'
 cmd=[sys.executable,str(root/'scripts/launch_relative_episode.py'),'--source-manifest',resolve(r['source_manifest']),'--trajectory',resolve(r['trajectory']),'--calibration',resolve(r.get('calibration',str(root/'configs/so100_x500_calibration.json'))),'--task',r.get('task','aerialmanip'),'--history-mode',r.get('history_mode','segment_history'),'--manipulation-approach','calibrated_teleport','--output',str(output)]
 for key in ['vla','grounding','correction','place-target','pick-class','max-steps']:
  if key in r:cmd+=['--'+key,str(r[key])]
 commands.append((r,output,cmd))
if a.dry_run:
 print(json.dumps([c for _,_,c in commands],indent=2));raise SystemExit(0)
def stop_session(session):
 if not (session/'session.json').exists() or (session/'stopped.json').exists():return
 (session/'stop.json').write_text(json.dumps({'reason':'campaign_shutdown'}))
 deadline=time.monotonic()+60
 while not (session/'stopped.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('Owned scene session did not stop: '+str(session))
  time.sleep(.2)
last_by_scene={r['scene']:str(output.resolve()) for r,output,_ in commands}
previous=None;session=None
try:
 for r,output,cmd in commands:
  if r['scene']!=previous:
   if session:stop_session(session)
   session=a.output.resolve()/r['scene']/'session';previous=r['scene']
  # launch_relative_episode looks for scene_session_config.json two parents above an attempt.
  config=output.parent.parent/'scene_session_config.json';config.parent.mkdir(parents=True,exist_ok=True)
  config.write_text(json.dumps({'session_root':str(session),'scene':r['scene'],'last_output':last_by_scene[r['scene']]}))
  if output.exists():raise FileExistsError(output)
  subprocess.run(cmd,check=True)
finally:
 if session:stop_session(session)
