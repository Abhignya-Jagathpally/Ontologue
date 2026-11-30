"""Plan official GOAlpha invocation and audit prediction sources, without silent downloads."""
import json, subprocess, shutil, os, shlex
from pathlib import Path
from .io import *

def plan(cfg,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    g=cfg['goalpha']; repo=Path(g['repo']).resolve(); model=Path(g['model_dir']).resolve(); query=Path(g['query_fasta']).resolve(); result=Path(g['output_dir']).resolve()
    if result.exists(): raise ValueError('Use a new GOAlpha output directory; official runner appends batches')
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if commit!=g['commit'] or subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip(): raise ValueError('GOAlpha commit mismatch or dirty checkout')
    archive=Path(g['model_archive']).resolve()
    if not re.fullmatch(r'[a-f0-9]{40}',g['hf_revision'] or '') or not re.fullmatch(r'[a-f0-9]{64}',g['archive_sha256'] or ''): raise ValueError('Require exact HF commit and archive SHA256')
    if digest(archive)!=g['archive_sha256']: raise ValueError('Model archive mismatch')
    if not model.is_dir() or not (model/'model/cache').is_dir(): raise ValueError('Model directory/cache not found')
    if not query.is_file(): raise ValueError('Query FASTA missing')
    # Offline prepared inputs: avoid current annotation lookup as an untracked input.
    inputs=g['prepared']; flags={'species_file':'species_file','embedding_dir':'embedding_dir','structure_dir':'structure_dir','interpro_out':'interpro_out','text_file':'text_file'}
    cmd=['docker','run','--gpus','all','--rm','--network','none','-v',f'{repo}:/app/GOAlpha:ro','-v',f'{model}:/app/CAFA6_model:ro','-v',f'{model}/model/cache:/root/.cache/torch/hub/checkpoints:ro','-v',f'{query.parent}:/query:ro','-v',f'{result}:/out','-w','/app/GOAlpha',g['image'],'--input_fasta',f'/query/{query.name}','--model_dir','/app/CAFA6_model','--output_dir','/out','--threads',str(g['threads']),'--batch_size',str(g['batch_size']),'--save_component_results']
    mounts=[]; args=[]; prepared_hashes={}
    for k,flag in flags.items():
        if not inputs.get(k): continue
        p=Path(inputs[k]).resolve()
        if not p.exists(): raise ValueError(f'Missing prepared {k}')
        host=p if p.is_dir() else p.parent; target=f'/prepared/{k}'; mounts+=['-v',f'{host}:{target}:ro']; args += ['--'+flag,target if p.is_dir() else f'{target}/{p.name}']
        prepared_hashes[k]=digest(p) if p.is_file() else {str(f.relative_to(p)):digest(f) for f in sorted(p.rglob('*')) if f.is_file()}
    if not inputs.get('species_file'): raise ValueError('Pinned local species file required for offline run')
    cmd=cmd[:7]+mounts+cmd[7:]+args
    if g.get('components'): cmd+=['--components',*g['components']]
    # image must be content-addressed; build on host then inspect image ID.
    if not re.fullmatch(r'sha256:[a-f0-9]{64}',g['image'] or ''): raise ValueError('Require Docker image ID, not mutable tag')
    manifest={'commit':commit,'hf_revision':g['hf_revision'],'archive_sha256':g['archive_sha256'],'query_sha256':digest(query),'query_count':len(fasta(query)),'prepared_hashes':prepared_hashes,'command':cmd,'provenance_status':'exploratory_only' if not g.get('provenance_verified') else 'user_attested_only','warning':'Archive digest does not independently establish extracted tree integrity or training cutoff. Offline container may require writable scratch/cache or missing prepared components.'}
    dump(out/'plan.json',manifest); (out/'run_goalpha.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\nmkdir '+shlex.quote(str(result))+'\n'+shlex.join(cmd)+' 2>&1 | tee '+shlex.quote(str(result/'execution.log'))+'\n')
    log(f'[goalpha] prepared invocation for {manifest["query_count"]:,} proteins; NOT executed')

def audit(cfg,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    a=cfg['audit']; ids=set(fasta(a['fasta'])); go=Ontology(a['ontology']); truth=defaultdict(dict)
    for p,t in table(a['truth'],2):
        if p not in ids: raise ValueError(f'Unknown truth accession {p}')
        truth[p][t]=1.
    truth={p:go.close(t) for p,t in truth.items()}
    report={}; pred_dir=out/'predictions'; pred_dir.mkdir()
    for name,entry in a['methods'].items():
        if not re.fullmatch('[A-Za-z0-9_-]+',name): raise ValueError('Invalid method name')
        p,stats=predictions(entry['path'],ids)
        if stats['sha256']!=entry['sha256'] or stats['rows']!=entry['rows'] or stats['proteins_with_scores']!=entry['proteins_with_scores']: raise ValueError(f'Export mismatch: {name}')
        # Official scorer uses common truth, ontology, IA and grid.
        with open(pred_dir/(name+'.tsv'),'w') as f:
            for prot,terms in sorted(p.items()):
                for t,v in sorted(go.close(terms).items()): f.write(f'{prot}\t{t}\t{v:.8f}\n')
        report[name]={**stats,'truth_proteins_with_scores':len(set(p)&set(truth)), 'provenance':entry.get('provenance','unverified')}
        log(f'[audit] {name}: {report[name]}')
    with open(out/'truth.tsv','w') as f:
        for p,terms in sorted(truth.items()):
            for t in sorted(terms): f.write(f'{p}\t{t}\n')
    dump(out/'coverage.json',{'methods':report,'query_proteins':len(ids),'truth_proteins':len(truth),'ontology_sha256':digest(a['ontology']),'ia_sha256':digest(a['ia']),'truth_sha256':digest(a['truth']),'fasta_sha256':digest(a['fasta']),'claim':'Matched evaluation only; provenance must be independently audited.'})
    if a.get('official',True):
        cmd=['cafaeval',a['ontology'],str(pred_dir),str(out/'truth.tsv'),'-ia',a['ia'],'-norm','cafa','-prop','max','-no_orphans','-th_step','0.01','-threads',str(a['threads']),'-out_dir',str(out/'official')]
        log('[audit] '+shlex.join(cmd)); subprocess.run(cmd,check=True)
