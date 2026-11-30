"""Pinned upstream source recovery and explicit native command execution."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from .io import dump, log, digest


class Registry:
    def __init__(self,config):
        self.entries=config['repositories']
        self.root=Path(config['checkout_root']).resolve()

    def recover(self,out,fetch=False):
        self.root.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=False)
        manifest={}
        for name,spec in self.entries.items():
            dest=self.root/name
            if fetch and not dest.exists():
                subprocess.run(['git','clone','--no-checkout',spec['url'],str(dest)],check=True)
                subprocess.run(['git','-C',str(dest),'checkout','--detach',spec['commit']],check=True)
            if not dest.exists():
                manifest[name]={'status':'not_local','expected_commit':spec['commit'],'url':spec['url']}; continue
            commit=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
            dirty=bool(subprocess.check_output(['git','-C',str(dest),'status','--porcelain','--untracked-files=no'],text=True).strip())
            status='verified' if commit==spec['commit'] and not dirty else 'mismatch_or_modified'
            inventory=subprocess.check_output(['git','-C',str(dest),'ls-tree','-r','--name-only','HEAD'],text=True).splitlines()
            manifest[name]={'status':status,'commit':commit,'expected_commit':spec['commit'],'tracked_files':len(inventory),'inventory':inventory}
            log(f'[registry] {name}: {status}, files={len(inventory)}')
        dump(out/'repositories.json',manifest)
        # Preserve exact original research files, including goal.md, without editing them.
        source=self.root/'Ontologue-master'
        if manifest.get('Ontologue-master',{}).get('status')=='verified':
            target=out/'original_requirements'; target.mkdir()
            for name in ('goal.md','bib.txt','ectended_Data_Table.txt'):
                shutil.copy2(source/name,target/name)
            dump(target/'hashes.json',{p.name:digest(p) for p in target.iterdir() if p.is_file()})
        return manifest

    def native(self,spec,out):
        entry=self.entries[spec['repository']]; repo=self.root/spec['repository']
        commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        if commit!=entry['commit'] or subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():
            raise ValueError('Native repo commit mismatch or modified tracked files')
        out.mkdir(parents=True,exist_ok=False)
        cmd=[sys.executable,*[str(x).replace('{out}',str(out.resolve())) for x in spec['args']]]
        env={**os.environ,'PYTHONPATH':str(repo/spec.get('pythonpath','src'))+os.pathsep+str(repo)}
        dump(out/'invocation.json',{'command':cmd,'commit':commit,'repo':str(repo),'interpretation':'Native invocation; data/checkpoint provenance separately required.'})
        log(f'[native] {cmd}')
        with open(out/'stdout.log','w') as handle:
            proc=subprocess.Popen(cmd,cwd=repo,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout:
                print(line,end='',flush=True); handle.write(line); handle.flush()
            if proc.wait()!=0: raise RuntimeError(f'Native method failed: {proc.returncode}')
        dump(out/'status.json',{'exit_code':0,'claim':'none'})
