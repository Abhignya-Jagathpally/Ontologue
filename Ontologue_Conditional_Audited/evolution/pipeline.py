"""Locked development-only experiment, with auditable evidence and controls."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from ontologue.io import digest, dump, ROOTS, Ontology, log
from ontologue.retrieval import SharpTransfer
from ontologue_final.policy import group_split
from contemporary.model import Predictor
import competitive_stage as native
from .alignment import AlignmentSearch
from .profiles import Profiles
from .transfer import refine
from .statistics import paired_cluster

MODES=('conventional','unmatched','matched','shuffle-positions','shuffle-labels','global-only')
ROOT=Path(__file__).resolve().parents[1]


def read(path): return json.loads(Path(path).read_text())


def split(rows,seed):
    groups=sorted({r['group'] for r in rows}); rng=np.random.default_rng(seed); rng.shuffle(groups)
    a,b=len(groups)//2,3*len(groups)//4
    parts=[set(groups[:a]),set(groups[a:b]),set(groups[b:])]
    if any(not p for p in parts): raise ValueError('Too few development clusters')
    return [np.array([i for i,r in enumerate(rows) if r['group'] in p],dtype=int) for p in parts]


def metrics_mean(ext):
    return {k:float(np.mean([ext[a][k] for a in native.ASPECTS])) for k in ('macro_aupr_observed','micro_aupr_observed','macro_auroc_observed','micro_auroc_observed','mcc_fixed','jaccard_fixed','pair_accuracy_fixed','exact_set_accuracy_fixed')}


class Anchor:
    def __init__(self,cfg):
        self.run=Path(cfg['reference_run']).resolve(); self.device=cfg['device']
        self.lock=read(self.run/'run_lock.json'); self.policy=read(self.run/'policy_lock.json')
        # Known historical run is intentionally immutable, not whichever files
        # happen to be in the configured directory.
        for f in ('run_lock.json','policy_lock.json'):
            if digest(self.run/f)!=digest(ROOT/'research'/f'reference_{f}'): raise ValueError(f'Not the validated contemporary run: {f}')
        for path,sha in self.lock['source'].items():
            if digest(ROOT/'anchor'/path)!=sha: raise ValueError(f'Original source differs: {path}')
        if self.policy['winner']!='dgpro-max' or self.policy['model_lock_sha256']!=digest(self.run/'fit/model_lock.json') or self.policy['run_lock_sha256']!=digest(self.run/'run_lock.json'): raise ValueError('Policy provenance failure')
        self.cfg=self.lock['training']; self.cfg['official']=True
        self.cohort=native.Cohort(self.run/'prepared',self.cfg,['train','validation'])
        cache_root=self.run/'features'/self.cfg['encoders']['esm650']['key']
        if not (cache_root/'identity.json').is_file(): raise ValueError('Missing locked feature identity; reference run must remain read-only')
        self.cache=native.FeatureCache(self.run/'features',self.cfg['encoders']['esm650'],self.cohort)
        self.model=Predictor(self.cfg,self.cohort,self.cache,self.device)
        self.records=self.model.load_records(self.run/'fit')
        self.features=self.cache.load('validation'); self.rows=self.cohort.rows['validation']
        self.refs=self.cohort.rows['train']; self.onto=Ontology(self.cohort.ontology)
        for a in native.ASPECTS:
            rec=self.records[f'{a}-dgpro-17']; path=self.run/'fit'/rec['checkpoint']
            if digest(path)!=rec['sha256']: raise ValueError('DGPRO checkpoint changed')
        log(f'[anchor] verified {len(self.refs):,} train, {len(self.rows):,} validation; audit not loaded')

    def neural(self,rows,features):
        # The native Predictor's DGPRO calculation, without executing rejected
        # semantic heads or modifying the locked configuration.
        ev=self.model.evaluator(rows); p=sp.csr_matrix((len(rows),len(self.model.go.terms)),dtype=np.float32)
        for seed in self.cfg['seeds']:
            for asp in native.ASPECTS:
                rec=self.records[f'{asp}-dgpro-{seed}']; ck=self.run/'fit'/rec['checkpoint']
                if digest(ck)!=rec['sha256']: raise ValueError('Checkpoint changed')
                head=self.model.make(rec,self.run/'fit'); head.load_state_dict(torch.load(ck,map_location=self.device,weights_only=True))
                local=native.sparse_scores(head,features,self.device,self.cfg['batch'],1500,.01)
                p+=ev.lift(local,rec['terms'])/len(self.cfg['seeds']); del head
                log(f'[neural:{asp}] shape={local.shape} nnz={local.nnz:,}')
        return p.tocsr()


class Study:
    def __init__(self,cfg): self.cfg=cfg; self.out=Path(cfg['output']).resolve()

    def check(self):
        for b in ('diamond','cafaeval'):
            if not shutil.which(b): raise RuntimeError(f'Missing required binary {b}')
        if self.cfg['device'].startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        self.out.parent.mkdir(parents=True,exist_ok=True)
        if self.out.exists(): raise FileExistsError(f'Use a fresh output path: {self.out}')
        if shutil.disk_usage(self.out.parent).free<self.cfg['minimum_free_gib']*1024**3: raise RuntimeError('Insufficient free storage; check account quota separately')
        AlignmentSearch(1).probe(self.out.parent)
        self.anchor=Anchor(self.cfg)
        log('[check] passed; sequence-only hypothesis. Structure, independently curated sites, MSA, temporal and native SOTA comparisons are not executed by this mode.')

    def run(self):
        self.check(); torch.set_num_threads(self.anchor.cfg['threads']); self.out.mkdir(exist_ok=False); dump(self.out/'status.json',{'status':'running','sota_established':False})
        try:
            self.execute()
        except BaseException as e:
            dump(self.out/'status.json',{'status':'failed','error':str(e),'sota_established':False}); raise

    def execute(self):
        a=self.anchor; cfg=self.cfg; rows=a.rows; go=a.model.go; refs={r['protein_id']:r for r in a.refs}; queries={r['protein_id']:r['sequence'] for r in rows}
        reference_sequences={p:r['sequence'] for p,r in refs.items()}; labels={p:set(r['labels']) for p,r in refs.items()}; groups={p:r['group'] for p,r in refs.items()}
        train_hash={r['sequence_sha256'] for r in a.refs}; train_group=set(groups.values())
        if set(queries)&set(refs) or any(r['sequence_sha256'] in train_hash or r['group'] in train_group for r in rows): raise ValueError('Reference leakage')
        if cfg.get('max_development_groups'):
            group_ids=sorted({r['group'] for r in rows}); rng=np.random.default_rng(cfg['seed']); rng.shuffle(group_ids); keep=set(group_ids[:cfg['max_development_groups']]); ix=np.array([i for i,r in enumerate(rows) if r['group'] in keep]); rows=[rows[i] for i in ix]; queries={r['protein_id']:r['sequence'] for r in rows}; features=a.features[ix]
        else: features=a.features
        fit,cal,screen=split(rows,cfg['seed']); dump(self.out/'split.json',{k:[rows[i]['protein_id'] for i in v] for k,v in [('fit',fit),('calibration',cal),('screen',screen)]})
        dump(self.out/'run_lock.json',{'config':cfg,'anchor_policy':digest(a.run/'policy_lock.json'),'anchor_run':digest(a.run/'run_lock.json'),'source':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'main.py',*sorted((ROOT/'evolution').glob('*.py'))]}})
        neural=a.neural(rows,features)
        path=AlignmentSearch(a.cfg['threads']).run(queries,reference_sequences,self.out/'alignment')
        hits=AlignmentSearch.read(path,queries,reference_sequences)
        log(f'[alignment] {len(hits):,}/{len(rows):,} proteins with verified residue mappings; {sum(map(len,hits.values())):,} distinct HSPs')
        # Compute sharp using the original vote class and the original four
        # columns, keeping the same max-target settings and sorting.
        terms=sorted({t for r in a.refs for t in r['labels']}); transfer=SharpTransfer(a.refs,a.onto,terms); ev=a.model.evaluator(rows); chunks=[]; temp=self.out/'alignment'/'vote.tsv'
        for start in range(0,len(rows),128):
            subset=rows[start:start+128]
            with temp.open('w') as f:
                for r in subset:
                    q=r['protein_id']
                    for h in hits.get(q,[]): f.write(f'{q}\t{h.reference}\t{h.identity}\t{h.bits}\n')
            chunks.append(sp.csr_matrix(transfer.vote(subset,temp)))
        temp.unlink(); sharp=ev.lift(sp.vstack(chunks,format='csr'),terms).tocsr(); sharp.sum_duplicates(); sharp.sort_indices()
        # Independently repeat the original native search on a small fixed
        # subset. Different export fields must not change the reference vote.
        n=min(cfg['parity_queries'],len(rows)); original=a.model.sharp(rows[:n],self.out/'native-parity')
        diff=sharp[:n]-original; err=float(np.max(np.abs(diff.data))) if diff.nnz else 0.
        dump(self.out/'parity.json',{'queries':n,'max_absolute_difference':err,'tolerance':1e-6})
        if err>1e-6: raise ValueError('Extended alignment changed original sharp vote')
        base=neural.maximum(sharp).tocsr(); base_t=a.policy['thresholds']['dgpro-max']; log(f'[anchor parity] {err:.3g}; shape={base.shape} nnz={base.nnz:,}')
        if not cfg.get('max_development_groups'):
            # Compare the original development calibration score, not the
            # previously opened audit. Small tolerance for numeric differences.
            old_cal,_=group_split(rows); observed=a.model.evaluator([rows[i] for i in old_cal]).score(base[old_cal],base_t)['mean_fixed_f']
            prior=read(ROOT/'research/reference_selection_calibration.json')['dgpro-max']['mean_fixed_f']; log(f'[anchor development parity] prior={prior:.6f} current={observed:.6f}')
            if abs(observed-prior)>.002: raise ValueError('Anchor development score mismatch')
        # Sparse evidence arrays align exactly with sharp's CSR indices.
        es={m:np.zeros(sharp.nnz,np.float32) for m in MODES}; rs={m:np.zeros(sharp.nnz,np.float32) for m in MODES}; stats=Counter(); parents={t:a.onto.parents[t]-ROOTS for t in terms}; cap=cfg['max_terms_per_aspect']
        with (self.out/'evidence_sample.jsonl').open('w') as trace:
            for i,r in enumerate(rows):
                q=r['protein_id']; hs=hits.get(q,[])
                if len(hs)<cfg['min_support']*2: continue
                prof=Profiles(hs,r['sequence'],labels,groups,cfg['seed'],q,cfg['alpha'],cfg['min_support'],cfg['min_positions'])
                start,end=sharp.indptr[i:i+2]; ids=sharp.indices[start:end]; vals=sharp.data[start:end]
                for ns in range(3):
                    eligible=np.flatnonzero((go.ns[ids]==ns)&(vals>=.01)&(vals<1))
                    eligible=eligible[np.argsort(-vals[eligible],kind='stable')[:cap]]
                    for j in eligible:
                        t=go.terms[ids[j]]; stats['candidate_terms']+=1
                        # Global-only control uses centered mean top-hit identity, no local evidence.
                        es['global-only'][start+j]=(max(h.identity for h in hs)-50)/50; rs['global-only'][start+j]=1
                        for mode in MODES[:-1]:
                            e=prof.measure(t,parents[t],mode); es[mode][start+j]=e.value; rs[mode][start+j]=e.reliability
                            if e.reliability>0:
                                stats[mode]+=1
                                if mode=='matched' and stats[mode]<=2000: trace.write(json.dumps({'query':q,'term':t,'value':e.value,'reliability':e.reliability,'positions':e.positions,'effective_support':e.support,'top_residue_contributions_1based':e.top_positions,'references':[h.reference for h in hs]})+'\n')
                if (i+1)%100==0: log(f'[profiles] proteins={i+1:,}/{len(rows):,}; eligible={stats["candidate_terms"]:,}; matched={stats["matched"]:,}')
        dump(self.out/'evidence_summary.json',dict(stats)); log(f'[profiles] {dict(stats)}')
        if stats['matched']==0: raise ValueError('No matched biological evidence; do not proceed to model selection')
        # Measure whether evidence can actually affect the combined predictor.
        # A score at 0/1 or below the independent neural floor may be immovable.
        diagnostics={}
        for beta in cfg['betas']:
            q=neural.maximum(refine(sharp,es['matched'],rs['matched'],go.ns,[beta]*3,cfg['bound'])).tocsr()
            d=(q-base).tocsr(); d.eliminate_zeros()
            diagnostics[str(beta)]={'changed_pairs':int(d.nnz),'changed_queries':int(np.count_nonzero(d.getnnz(axis=1))),'max_abs_change':float(np.max(np.abs(d.data))) if d.nnz else 0.}
        dump(self.out/'opportunity.json',diagnostics); log(f'[opportunity] {diagnostics}')
        if not any(v['changed_pairs'] for v in diagnostics.values()):
            dump(self.out/'selection.json',{'winner':'anchor','accepted':False,'reason':'no_effect_on_anchor','thresholds':base_t})
            dump(self.out/'status.json',{'status':'development_rejected','winner':'anchor','sota_established':False,'reason':'no_effect_on_anchor'})
            return
        # Model fitting: one scale per arm, fit partition only. Three-way split
        # separates choosing a scale, choosing an operating threshold and screening.
        def prediction(mode,beta): return neural.maximum(refine(sharp,es[mode],rs[mode],go.ns,[beta]*3,cfg['bound'])).tocsr()
        fit_ev=a.model.evaluator([rows[i] for i in fit]); cal_ev=a.model.evaluator([rows[i] for i in cal]); screen_ev=a.model.evaluator([rows[i] for i in screen]); fit_log={}; selected={}; pred={'anchor':base,'dgpro':neural,'sharp':sharp}
        if cfg.get('embedding_controls',True):
            pred['embedding']=a.model.embedding(rows,features)
            pred['max-all']=base.maximum(pred['embedding']).tocsr()
        for mode in MODES:
            values={str(b):fit_ev.score(prediction(mode,b)[fit])['mean_fixed_f'] for b in cfg['betas']}
            beta=max(cfg['betas'],key=lambda b:(values[str(b)],-b)); selected[mode]=beta; fit_log[mode]=values; pred[mode]=prediction(mode,beta); log(f'[fit:{mode}] beta={beta} scores={values}')
        dump(self.out/'fit.json',{'grid':fit_log,'selected':selected})
        # Also retune the anchor on precisely the same calibration partition.
        ts={n:{a:v[a]['threshold'] for a in native.ASPECTS} for n,p in pred.items() for v in [cal_ev.score(p[cal])]}
        out=self.out/'screen'; out.mkdir(); (out/'predictions').mkdir(); scored={}; ext={}; paired={}
        candidate_components=native.components(screen_ev,pred['matched'][screen],ts['matched'])
        for n,p in pred.items():
            scores=screen_ev.score(p[screen],ts[n]); scored[n]=scores; ext[n]=metrics_mean(native.extended_metrics(screen_ev,p[screen],ts[n])); screen_ev.export(out/'predictions'/f'{n}.tsv',p[screen]); log(f'[screen:{n}] {scores["mean_fixed_f"]:.6f} {ext[n]}')
            if n!='matched': paired[n]=paired_cluster(candidate_components,native.components(screen_ev,p[screen],ts[n]),cfg['bootstrap'],len(pred)-1,cfg['seed'])
        screen_ev.truth.to_csv(out/'truth.tsv',sep='\t',header=False,index=False)
        native.official(a.cfg,out); report=pd.read_csv(out/'official/evaluation_all.tsv',sep='\t'); by=report.groupby(['filename','ns']).agg(Fmax=('f','max'),IA_Fmax=('f_w','max'),Smin=('s','min'),IA_Smin=('s_w','min')).reset_index(); by.to_csv(out/'official_by_namespace.tsv',sep='\t',index=False); means=by.groupby('filename')[['Fmax','IA_Fmax','Smin','IA_Smin']].mean(); means.to_csv(out/'official_means.tsv',sep='\t')
        official={str(k).removesuffix('.tsv'):v for k,v in means.to_dict('index').items()}
        if set(official)!=set(pred) or any(report[report['filename']==f'{n}.tsv']['ns'].nunique()!=3 for n in pred):
            raise ValueError('Official evaluator omitted a method or namespace; cannot certify gate')
        if not np.isfinite(means.to_numpy()).all(): raise ValueError('Nonfinite official metrics')
        # Gate is deliberately stringent: no choice of runner-up from screen.
        checks={}; delta=paired['anchor']['delta']['mean']; checks['practical_gain']=delta['estimate']>=cfg['min_delta']; checks['positive_ci_all_controls']=all(v['delta']['mean']['lo']>0 for v in paired.values())
        for k in ext['matched']: checks[k]=all(ext['matched'][k]>v[k] for n,v in ext.items() if n!='matched')
        for k in ('Fmax','IA_Fmax','Smin','IA_Smin'):
            checks[k]=all((official['matched'][k]>v[k] if k.endswith('Fmax') else official['matched'][k]<v[k]) for n,v in official.items() if n!='matched')
        absent=np.array([i for i in range(len(rows)) if not rs['matched'][sharp.indptr[i]:sharp.indptr[i+1]].any()],dtype=int)
        checks['no_evidence_exact_fallback']=(pred['matched'][absent]-base[absent]).nnz==0
        accepted=all(checks.values()); winner='matched' if accepted else 'anchor'
        # Never change the locked production thresholds when a candidate is rejected.
        selected_thresholds=ts['matched'] if accepted else base_t
        dump(out/'metrics.json',scored); dump(out/'extended.json',ext); dump(out/'paired.json',paired); dump(out/'thresholds.json',ts)
        dump(out/'prediction_hashes.json',{str(p.relative_to(out)):digest(p) for p in [out/'truth.tsv',*sorted((out/'predictions').glob('*.tsv'))]})
        dump(self.out/'selection.json',{'winner':winner,'accepted':accepted,'checks':checks,'matched_beta':selected['matched'],'thresholds':selected_thresholds,'no_evidence_queries':len(absent),'scope':'previously accessed development cohort only; not independent confirmation'})
        dump(self.out/'status.json',{'status':'development_complete','winner':winner,'sota_established':False,'scope':'sequence-only conditional transfer','unimplemented':['structure and curated site integration','independent MSA/ConSurf conservation','domain/taxonomy matching','temporal acquisition','PEFT and functional language','frontier decoding','native external SOTA comparisons','untouched confirmation']})
        log(f'[complete] winner={winner}; gate={checks}; SOTA NOT established')
