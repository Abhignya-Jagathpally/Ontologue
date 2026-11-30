"""One run: acquire -> split -> cache -> fit -> select -> audit -> external."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import shutil
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml

from ontologue.io import digest, dump, log, table, fasta, ROOTS
from ontologue.data import jsonlines
import competitive_stage as native
from ontologue_final.policy import group_split
from ontologue_final.benchmark import prepare
from .data import Corpus, Partitions, seqhash
from .cache import ReusableFeatures
from .model import Predictor

ASPECTS=native.ASPECTS
CONTROLS=('dgpro','sharp','embedding','dgpro-max','max-all','semantic-shuffled')
CHALLENGERS=('semantic','semantic-max')


def read(path): return json.loads(Path(path).read_text())


def threshold(result): return {a:result[a]['threshold'] for a in ASPECTS}


def average_ap(ext): return float(np.mean([ext[a]['macro_aupr_observed'] for a in ASPECTS]))


def choose_candidates(cal):
    control=max(CONTROLS,key=lambda n:cal[n]['mean_fixed_f'])
    candidate=max(CHALLENGERS,key=lambda n:cal[n]['mean_fixed_f'])
    return control,candidate


def accept(delta,lower,macro,control_macro,min_delta):
    return delta>=min_delta and lower>0 and macro>=control_macro


class Study:
    def __init__(self,settings):
        self.settings=settings; self.work=Path(settings['output']).resolve(); self.runtime=Path(settings['runtime']).resolve()
        self.historical=self.runtime/'runs/data-site-stage'; self.old_cache=self.runtime/'runs/competitive-cache'
        self.cfg=yaml.safe_load((self.runtime/'configs/competitive_local.yaml').read_text())['competitive']
        self.cfg.update(settings['training']); self.data=dict(settings['data'])
        # The published benchmark uses GO 2023-01-01. Retain the same ontology
        # by default; choose CAFA6 IA explicitly, not by guessing a download URL.
        self.data['ontology']=str(Path(self.data.get('ontology') or self.cfg['ontology_for_cli']).resolve())
        self.cfg['ontology_for_cli']=self.data['ontology']
        if settings.get('ia'):
            self.cfg['ia']=str(Path(settings['ia']).resolve()); self.cfg['ia_sha256']=digest(self.cfg['ia'])
        self.ia_scope=settings.get('ia_scope','historical')
        self.data['ontology_sha256']=digest(self.data['ontology'])
        self.device=settings['device']; self.spec=self.cfg['encoders']['esm650']
        self.data['threads']=self.cfg['threads']; self.source={str(p.relative_to(Path(__file__).resolve().parents[1])):digest(p) for d in ('contemporary','engine','ontologue_final') for p in sorted((Path(__file__).resolve().parents[1]/d).rglob('*.py'))}

        self.source['main.py']=digest(Path(__file__).resolve().parents[1]/'main.py')

    def check(self):
        for exe in ('mmseqs','diamond','cafaeval'):
            if not shutil.which(exe): raise RuntimeError(f'Missing {exe}')
        for f in (self.historical/'manifest.json',self.data['ontology'],self.cfg['ia']):
            if not Path(f).is_file(): raise FileNotFoundError(f)
        if self.cfg['ia_sha256']!=digest(self.cfg['ia']): raise ValueError('IA mismatch')
        if self.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        if set(self.cfg['methods'])!={'dgpro','semantic','semantic-shuffled'}: raise ValueError('Required matched controls absent')
        if self.cfg['epochs']<1 or not self.cfg['seeds']: raise ValueError('Invalid training budget')
        import datasets, transformers, sklearn
        scorer=native.native_scorer(self.cfg['pfa_repo']); pu=native.native_pu(self.cfg['pu_repo'])
        head=native.build_head(pu,['a','b','c'],[10,2,1],8,self.cfg,'cpu',17)
        v=head.logits(torch.zeros(4,8)); assert v.shape==(4,3) and torch.isfinite(v).all()
        go=scorer[0](self.data['ontology'],self.cfg['ia']); log(f'[preflight] ontology terms={len(go.terms):,}; IA positive={(go.ia>0).sum():,}')
        if not (go.ia>0).any(): raise ValueError('No positive IA weights')
        self.work.parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(self.work.parent).free<self.settings['minimum_free_gib']*1024**3: raise RuntimeError('Insufficient filesystem free space; check account quota separately')
        log('[preflight] complete; native sources pinned; check quota separately')

    def run(self,resume=False):
        self.check(); torch.set_num_threads(self.cfg['threads']); torch.set_float32_matmul_precision('high')
        identity={'settings':self.settings,'data':self.data,'training':self.cfg,'source':self.source,'historical_manifest':digest(self.historical/'manifest.json'),'ia':self.cfg['ia_sha256']}
        if self.work.exists():
            if not resume or read(self.work/'run_lock.json')!=identity: raise ValueError('Existing output or changed run lock; use a new directory or matching --resume')
        else:
            self.work.mkdir(); dump(self.work/'run_lock.json',identity)
        dump(self.work/'status.json',{'status':'running','sota_established':False})
        try:
            corpus=self.work/'corpus'; prepared=self.work/'prepared'; fit=self.work/'fit'
            if not corpus.exists(): rows=Corpus.acquire(self.data,self.historical,corpus)
            else:
                meta=read(corpus/'manifest.json')
                if meta['config']!=self.data or meta['rows_sha256']!=digest(corpus/'rows.jsonl') or meta['historical_manifest_sha256']!=identity['historical_manifest']: raise ValueError('Corpus lock mismatch')
                rows={r['protein_id']:r for r in jsonlines(corpus/'rows.jsonl')}
            if not prepared.exists(): Partitions(self.data).build(rows,prepared,self.data['ontology'],corpus/'manifest.json')
            else:
                meta=read(prepared/'manifest.json')
                if meta['inputs']['corpus']!=digest(corpus/'manifest.json') or meta['split_report_sha256']!=digest(prepared/'quality.json') or any(read(prepared/'quality.json')['rounds'][-1]['hits'].values()): raise ValueError('Prepared split lock mismatch')
            del rows
            cohort=native.Cohort(prepared,self.cfg,['train','validation']); cache=native.FeatureCache(self.work/'features',self.spec,cohort)
            reuse=ReusableFeatures(cache,self.historical,self.old_cache)
            for part in ('train','validation'): reuse.extract(part,self.device,self.cfg['token_budget'])
            predictor=Predictor(self.cfg,cohort,cache,self.device)
            records=predictor.load_records(fit) if fit.exists() else predictor.fit_models(fit)
            policy_path=self.work/'policy_lock.json'
            if policy_path.exists():
                policy=read(policy_path)
                if policy['model_lock_sha256']!=digest(fit/'model_lock.json') or policy['run_lock_sha256']!=digest(self.work/'run_lock.json'): raise ValueError('Policy lock mismatch')
            else:
                policy=self.select(predictor,fit,records,cache.load('validation'))
            # A new internal audit, not the opened historical audit. No policy
            # changes are permitted after this stage begins.
            if not (self.work/'audit'/'status.json').exists():
                audit=native.Cohort(prepared,self.cfg,['train','validation','audit']); cache.cohort=audit; reuse.extract('audit',self.device,self.cfg['token_budget'])
                self.audit(predictor,audit.rows['audit'],cache.load('audit'),fit,records,policy)
            if not (self.work/'external'/'status.json').exists(): self.external(predictor,fit,records,policy)
            dump(self.work/'status.json',{'status':'diagnostic_complete','winner':policy['winner'],'sota_established':False,'reason':'Public diagnostic benchmark already accessed; independent temporal eligibility and complete native matched SOTA comparisons required'})
            log(f'[complete] {self.work}; no unsupported SOTA claim')
        except BaseException as e:
            dump(self.work/'status.json',{'status':'failed','error':str(e),'sota_established':False}); raise

    def select(self,p,fit,records,x):
        rows=p.cohort.rows['validation']; dest=self.work/'selection'; dest.mkdir()
        preds=p.all_predictions(rows,x,fit,records,dest/'evidence'); cal,screen=group_split(rows)
        a=p.evaluator([rows[i] for i in cal]); b=p.evaluator([rows[i] for i in screen])
        scores={n:a.score(v[cal]) for n,v in preds.items()}; ts={n:threshold(v) for n,v in scores.items()}
        control,candidate=choose_candidates(scores)
        sc={n:b.score(preds[n][screen],ts[n]) for n in (control,candidate)}
        ext={n:native.extended_metrics(b,preds[n][screen],ts[n]) for n in (control,candidate)}
        paired=native.paired_audit(b,preds[candidate][screen],preds[control][screen],ts[candidate],ts[control],self.cfg['bootstrap'])
        d=paired['delta']['mean']; ok=accept(d['estimate'],d['lo'],average_ap(ext[candidate]),average_ap(ext[control]),self.cfg['min_delta'])
        # The shuffled arm can veto a candidate, but is never a deployment model.
        fallback=max((n for n in CONTROLS if n!='semantic-shuffled'),key=lambda n:scores[n]['mean_fixed_f'])
        winner=candidate if ok else fallback
        for n,s in scores.items(): log(f'[selection:cal] {n} {s["mean_fixed_f"]:.5f}')
        policy={'winner':winner,'strongest_control':control,'semantic_candidate':candidate,'accepted_semantic':ok,'thresholds':ts,'model_lock_sha256':digest(fit/'model_lock.json'),'run_lock_sha256':digest(self.work/'run_lock.json'),'scope':'group-split development only; no external truth or audit labels used'}
        dump(dest/'calibration.json',scores); dump(dest/'screen.json',sc); dump(dest/'extended.json',ext); dump(dest/'paired.json',paired); dump(self.work/'policy_lock.json',policy)
        log(f'[selection] {winner}; semantic accepted={ok}; delta={d}'); return policy

    def audit(self,p,rows,x,fit,records,policy):
        dest=self.work/'audit'; dest.mkdir(); preds=p.all_predictions(rows,x,fit,records,dest/'evidence')
        ev=p.evaluator(rows); winner=policy['winner']; names=list(dict.fromkeys((winner,policy['strongest_control'],'sharp','dgpro','semantic','semantic-shuffled')))
        self.evaluate(ev,{n:preds[n] for n in names},policy['thresholds'],dest)
        comparisons={n:native.paired_audit(ev,preds[winner],preds[n],policy['thresholds'][winner],policy['thresholds'][n],self.cfg['bootstrap']) for n in names if n!=winner}
        dump(dest/'paired.json',comparisons); dump(dest/'status.json',{'status':'complete','winner':winner,'scope':'new grouped internal audit; not temporal confirmation','sota_established':False})

    def evaluate(self,ev,preds,thresholds,dest):
        dest.mkdir(parents=True,exist_ok=True); (dest/'predictions').mkdir()
        metrics={}; ext={}
        for n,v in preds.items():
            metrics[n]=ev.score(v,thresholds[n]); ext[n]=native.extended_metrics(ev,v,thresholds[n]); ev.export(dest/'predictions'/f'{n}.tsv',v)
            log(f'[evaluate:{n}] fixed IA-F={metrics[n]["mean_fixed_f"]:.5f}')
        ev.truth.to_csv(dest/'truth.tsv',sep='\t',header=False,index=False)
        dump(dest/'metrics.json',metrics); dump(dest/'extended_metrics.json',ext); native.official(self.cfg,dest)
        dump(dest/'prediction_hashes.json',{f.name:digest(f) for f in (dest/'predictions').glob('*.tsv')})
        report=pd.read_csv(dest/'official/evaluation_all.tsv',sep='\t')
        required={'filename','ns','f','f_w','s','s_w'}
        if not required.issubset(report.columns): raise ValueError('Official CAFA evaluation schema changed')
        by=report.groupby(['filename','ns']).agg(Fmax=('f','max'),IA_Fmax=('f_w','max'),Smin=('s','min'),IA_Smin=('s_w','min')).reset_index()
        by.to_csv(dest/'official_by_namespace.tsv',sep='\t',index=False)
        means=by.groupby('filename')[['Fmax','IA_Fmax','Smin','IA_Smin']].mean(); means.to_csv(dest/'official_means.tsv',sep='\t')
        log('[official means]\n'+means.to_string())

    def external(self,p,fit,records,policy):
        # Test truth is acquired after the fit and policy lock, and never sent to inference.
        bio=self.work/'benchmark'; meta=prepare(bio,self.data['revision']); dest=self.work/'external'; dest.mkdir()
        rows=[{'protein_id':pid,'sequence':s,'sequence_sha256':seqhash(s),'labels':[],'group':pid} for pid,s in fasta(bio/'queries.fasta').items()]
        keep=p.overlap(rows,dest)
        if len(keep)!=len(rows): raise ValueError('External quarantine failure')
        x=p.query_features(rows,dest/'features'); preds=p.all_predictions(rows,x,fit,records,dest/'evidence')
        winner=policy['winner']; names=list(dict.fromkeys((winner,'sharp','dgpro','embedding','semantic','semantic-shuffled')))
        preds={n:preds[n] for n in names}; by={r['protein_id']:i for i,r in enumerate(rows)}; go=native.UnifiedOntology(p.cohort.ontology)
        labels=defaultdict(set); unknown=0
        for pid,t in table(bio/'truth.tsv',2):
            if pid not in by: raise ValueError('Truth outside cohort')
            t=go.alias.get(t,t)
            if t not in p.go.idx: unknown+=1; continue
            if t not in ROOTS: labels[pid].add(t)
        for r in rows: r['labels']=sorted(labels[r['protein_id']])
        ts=dict(policy['thresholds']); specs={'gogpt-ep75':{'path':str(bio/'gogpt-ep75.tsv'),'sha256':meta['files']['gogpt-ep75.tsv'],'thresholds':{a:.5 for a in ASPECTS}}}; specs.update(self.settings.get('comparators',{}))
        for name,spec in specs.items():
            if name in preds or not name.replace('-','').replace('_','').isalnum(): raise ValueError(f'Invalid comparator {name}')
            if not spec.get('sha256') or digest(spec['path'])!=spec['sha256']: raise ValueError(f'Comparator checksum: {name}')
            d={}; skipped=0
            for pid,t,v in table(spec['path'],3):
                if pid not in by: raise ValueError(f'Unknown comparator accession {pid}')
                t=go.alias.get(t,t); v=float(v)
                if not np.isfinite(v) or not 0<=v<=1: raise ValueError('Invalid comparator score')
                if t not in p.go.idx: skipped+=1; continue
                k=(by[pid],p.go.idx[t]); d[k]=max(d.get(k,0.),v)
            rr,cc=zip(*d) if d else ([],[])
            preds[name]=sp.csr_matrix((list(d.values()),(rr,cc)),shape=(len(rows),len(p.go.terms)),dtype=np.float32); ts[name]=spec['thresholds']
            log(f'[external:{name}] mapped pairs={len(d):,} unknown terms={skipped:,}')
        index=np.array([i for i,r in enumerate(rows) if r['labels']],dtype=int)
        ev=p.evaluator([rows[i] for i in index]); self.evaluate(ev,{n:v[index] for n,v in preds.items()},ts,dest/'full')
        # Scored aspects with no labels are not scored by the native CAFA protocol.
        if meta['gogpt_seen_field_missing']==0:
            seen=set((bio/'gogpt_seen_ids.txt').read_text().splitlines()); ix=np.array([i for i in index if rows[i]['protein_id'] not in seen],dtype=int)
            if len(ix) and len(ix)!=len(index) and all(any(go.aspect[t]==native.NS[a] for i in ix for t in rows[i]['labels']) for a in ASPECTS):
                self.evaluate(p.evaluator([rows[i] for i in ix]),{n:v[ix] for n,v in preds.items()},ts,dest/'gogpt-unseen')
        # Retrieval is by accession with all external sequences excluded from train.
        dump(dest/'status.json',{'status':'complete','winner':winner,'proteins':len(rows),'scored_proteins':len(index),'unknown_truth_rows':unknown,'truth_policy':meta['truth_policy'],'ia_scope':self.ia_scope,'ia_sha256':self.cfg['ia_sha256'],'ontology_sha256':self.data['ontology_sha256'],'comparators':specs,'sota_established':False,'reason':'Diagnostic public benchmark; binary GO-GPT term sets; no matched full native GOAlpha or BioReason-Pro2 execution, no fresh temporal confirmation'})
