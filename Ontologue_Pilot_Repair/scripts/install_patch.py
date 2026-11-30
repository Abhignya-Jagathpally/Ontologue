"""Install only the audited pilot module; keep local data and split repairs intact."""
import argparse
import hashlib
from pathlib import Path
import shutil

EXPECTED = 'c8f4138f94684a2bff3a4d8b1711468ec3d3d4cfc49eafacf6eefcc941f819ac'

def main():
    p=argparse.ArgumentParser(); p.add_argument('repo'); a=p.parse_args()
    root=Path(a.repo).resolve(); source=Path(__file__).resolve().parents[1]; target=root/'ontologue/pilot.py'
    if hashlib.sha256(target.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Pilot file differs from audited run. Do not overwrite; inspect manually.')
    backup=target.with_suffix('.py.before_repair')
    if backup.exists() or (root/'ontologue/sampling.py').exists() or (root/'scripts/full_reference.py').exists():
        raise FileExistsError('Existing repair files; refusing overwrite')
    shutil.copy2(target,backup)
    for rel in ('ontologue/pilot.py','ontologue/sampling.py','scripts/full_reference.py'):
        shutil.copy2(source/rel,root/rel); print(f'[install] {rel}',flush=True)
    print('[install] data.py and split.py unchanged; prior pilot source lock will no longer match patched code.',flush=True)
if __name__=='__main__':main()
