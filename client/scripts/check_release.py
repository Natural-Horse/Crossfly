"""Validate the tracked publication tree without importing GPU dependencies."""
import ast,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
# Scan the publication tree, excluding installed assets, local configs and results.
if (ROOT / '.git').exists():
 names = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z', '--cached', '--others', '--exclude-standard']).decode().split('\0')
 paths = [ROOT / name for name in names if name and (ROOT / name).is_file()]
else:
 directories = {'src', 'backend', 'scripts', 'tests', 'docs', 'configs', 'splits', '.github'}
 paths = []
 for p in ROOT.rglob('*'):
  if not p.is_file(): continue
  rel = p.relative_to(ROOT)
  if '__pycache__' in rel.parts or any(x.endswith('.egg-info') for x in rel.parts): continue
  if '.local.' in p.name: continue
  if (len(rel.parts) == 1 and p.name not in {'.env', '.DS_Store'}) or rel.parts[0] in directories or str(rel) == 'assets/README.md':
   paths.append(p)

errors=[]
for p in paths:
 rel=p.relative_to(ROOT)
 if 'flygripper' in str(rel).lower() or p.name in {'visualfm_state_base_policy.py', 'direct_pose_return.py', 'visualfm_hover_controller.py'}:errors.append(str(rel)+': excluded robot implementation')
 if p.suffix in {'.pt','.pth','.safetensors','.mp4','.pem','.key'}:errors.append(str(rel)+': forbidden artifact')
 if any(x in {'training','dataloader','dataloaders','generation','private_stage'} for x in rel.parts):errors.append(str(rel)+': non-release directory')
 if p.suffix not in {'.py','.json','.yaml','.yml','.toml','.md','.txt','.sh',''}:continue
 try:s=p.read_text()
 except UnicodeDecodeError:errors.append(str(rel)+': binary artifact');continue
 if re.search(r'/home/[^/\s]+/Desktop/|/file[0-9]+/user/[^/\s]+/|BEGIN [A-Z ]*PRIVATE KEY|(?:hf|ghp)_[A-Za-z0-9]{25,}',s):errors.append(str(rel)+': private path/credential')
 if p.name in {'latent_memory.py','qwen3_history.py','serve_joint.py','serve_keyframe_lingbot.py'}:errors.append(str(rel)+': excluded private implementation')
 if p.suffix=='.py':
  try:t=ast.parse(s)
  except SyntaxError as e:errors.append(str(rel)+': '+str(e));continue
  for n in ast.walk(t):
   if isinstance(n,ast.ImportFrom) and n.module and n.module.startswith(('benchmark_collect','starVLA.training','starVLA.dataloader')):errors.append(str(rel)+': private import '+n.module)
 if p.is_symlink():errors.append(str(rel)+': symlink')
if errors:raise SystemExit('\n'.join(errors))
print('Release checks passed:',len(paths),'files')
