#!/usr/bin/env python3
"""Canonical Ontologue entry point; reuse verified historical artifacts by default."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parent


def config(path):
    raw=yaml.safe_load(Path(path).read_text())
    def expand(x):
        if isinstance(x,str): return os.path.expanduser(os.path.expandvars(x))
        if isinstance(x,list): return [expand(v) for v in x]
        if isinstance(x,dict): return {k:expand(v) for k,v in x.items()}
        return x
    return expand(raw)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/final.yaml'))
    p.add_argument('--mode',choices=['run','check','predict','fit'],default='run')
    p.add_argument('--out',help='New output directory; never overwrites previous runs')
    p.add_argument('--policy',help='Existing policy_lock.json; skip development selection')
    p.add_argument('--fasta',help='Custom query FASTA for prediction only')
    p.add_argument('--device',help='Override device, respect scheduler GPU visibility')
    a=p.parse_args(); cfg=config(a.config)
    if a.out: cfg['output']=str(Path(a.out).resolve())
    if a.device: cfg['device']=a.device
    out=Path(cfg['output']).resolve()
    if a.mode=='fit':
        # Explicit opt-in. Fresh checkpoint path only; old validated artifacts are untouched.
        engine=ROOT/'engine/competitive_stage.py'; out.mkdir(parents=True,exist_ok=False)
        for stage in ('preflight','embed','fit'):
            cmd=[sys.executable,'-u',str(engine),'--config',cfg['competitive_config'],'--prepared',cfg['prepared'],'--cache',cfg['cache'],'--encoder','esm650','--stage',stage,'--device',cfg['device']]
            if stage=='fit': cmd+=['--out',str(out/'fit')]
            print('[fit]', ' '.join(cmd),flush=True); subprocess.run(cmd,check=True)
        return
    for key in ('competitive_config','prepared','fit','cache'):
        if not Path(cfg[key]).exists(): raise FileNotFoundError(f'{key}: {cfg[key]}')
    for binary in ('diamond','cafaeval') if a.mode!='predict' else ('diamond',):
        if not shutil.which(binary): raise RuntimeError(f'Missing {binary}')
    from ontologue_final.pipeline import Pipeline, dump
    import torch
    if cfg['device'].startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if a.mode=='check':
        Pipeline(cfg)
        print('[preflight] source, configuration, data, model, cache and native revisions verified',flush=True)
        return
    if a.mode=='predict' and (not a.fasta or not a.policy): p.error('predict requires --fasta and --policy')
    if out.exists(): raise FileExistsError(f'Refusing to overwrite {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(out.parent).free < 3*1024**3: raise RuntimeError('Filesystem free space below 3 GiB; check user quota separately')
    out.mkdir()
    dump(out/'status.json',{'status':'running','sota_established':False})
    try:
        pipe=Pipeline(cfg)
        policy=pipe.load_policy(a.policy) if a.policy else pipe.select()
        dump(out/'policy_lock.json',policy)
        if a.mode=='predict':
            pipe.predict(a.fasta,policy,out/'prediction')
            dump(out/'status.json',{'status':'prediction_complete','winner':policy['winner'],'sota_established':False})
            return
        # Do not acquire or read test labels until policy is locked.
        from ontologue_final.benchmark import prepare
        bio=Path(cfg['benchmark_cache']); manifest=prepare(bio,cfg['benchmark_revision'])
        rows,keep,matrices=pipe.predict(bio/'queries.fasta',policy,out/'external')
        comparisons={'gogpt-ep75':{'path':str(bio/'gogpt-ep75.tsv'),'sha256':manifest['files']['gogpt-ep75.tsv'],'binary':True,'thresholds':{a:.5 for a in ('BP','CC','MF')}}}
        comparisons.update(cfg.get('comparators',{}))
        joint_keep=None
        if manifest['gogpt_seen_field_missing']==0:
            import numpy as np
            seen=set((bio/'gogpt_seen_ids.txt').read_text().splitlines())
            joint_keep=np.array([i for i in keep if rows[i]['protein_id'] not in seen],dtype=int)
        pipe.evaluate(rows,keep,matrices,policy,bio/'truth.tsv',out/'external',comparisons,joint_keep)
        dump(out/'benchmark_protocol.json',{'benchmark':manifest,'ia_sha256':pipe.model.cfg['ia_sha256'],'ontology_sha256':pipe.model.cohort.manifest['inputs']['ontology'],'strict_scope':'no exact sequence or accession overlap with Ontologue train/validation/audit; joint_strict additionally excludes GO-GPT seen flags if provided; other comparator overlap not verified','joint_strict_n':None if joint_keep is None else len(joint_keep),'ia_scope':'historical locked IA; not asserted equivalent to authors CAFA6 IA','sota_established':False})
        dump(out/'status.json',{'status':'diagnostic_complete','winner':policy['winner'],'sota_established':False,'reason':'Previously accessed benchmark; contemporary matched temporal eligibility and untouched replication remain required'})
        print(f'[complete] {out}; diagnostic only, no SOTA claim',flush=True)
    except BaseException as exc:
        dump(out/'status.json',{'status':'failed','error':str(exc),'sota_established':False})
        raise

if __name__=='__main__': main()
