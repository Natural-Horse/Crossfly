"""Check the navigation-only publication boundary across client, server and docs."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
names = subprocess.check_output(['git', '-C', str(root), 'ls-files', '-z',
                                 '--cached', '--others', '--exclude-standard']).decode().split('\0')
forbidden = ('curobo', 'groundingpi', 'aerialmanip', 'x500_grasp', 'x500_contact',
             'eval_manipulation', '/correction/', 'manipulation_service')
errors = []
count = 0
for name in names:
    path = root/name
    if not name or not path.is_file() or path == Path(__file__).resolve():
        continue
    count += 1
    if any(term in name.lower() for term in forbidden):
        errors.append(name + ': excluded implementation path')
    if path.suffix in {'.py', '.md', '.json', '.yaml', '.yml', '.toml', '.sh', '.txt'}:
        text = path.read_text().lower()
        if any(term in text for term in forbidden):
            errors.append(name + ': excluded implementation reference')
if errors:
    raise SystemExit('\n'.join(errors))
print('Navigation publication boundary passed:', count, 'files')
