"""Check both components of the single CrossFly publication repository."""
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parents[1]
for component in ['client','server']:
    subprocess.run([sys.executable,str(root/component/'scripts/check_release.py')],check=True)
for component in ['client','server','third_party']:
    for path in (root/component).rglob('.git'):
        raise SystemExit('Nested publication Git history: '+str(path.relative_to(root)))
import ast,re
for folder in ['deploy','docs','scripts','third_party']:
    for path in (root/folder).rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:continue
        if path.is_symlink():raise SystemExit('Publication symlink: '+str(path))
        if path.suffix not in {'.py','.md','.sh','.txt','.toml','.yaml','.yml','.json','.xml',''}:continue
        try:source=path.read_text()
        except UnicodeError:raise SystemExit('Unexpected binary: '+str(path))
        if re.search(r'/home/[^/\s]+/Desktop/|/file[0-9]+/user/[^/\s]+/|BEGIN [A-Z ]*PRIVATE KEY',source):
            raise SystemExit('Private publication path/key: '+str(path.relative_to(root)))
        if path.suffix=='.py':ast.parse(source,filename=str(path))
print('Single-repository checks passed')
