"""Canonical research path: locked anchor, genuine evidence, matched controls."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import competitive_stage as native
from ontologue.io import digest, dump, log, ROOTS
from ontologue_final.policy import group_split
from evolution.pipeline import Anchor, split, metrics_mean, read
from evolution.alignment import AlignmentSearch
from evolution.statistics import paired_cluster
from ontologue.retrieval import SharpTransfer
from .biology import BiologicalStore
from .encoders import ResidueEncoder, FunctionEncoder
from .data import ProteinEvidence
from .trainer import Trainer
from .frontier import FrontierDecoder
from .protocol import choose_thresholds
from .diagnostics import audit_screen

ROOT=Path(__file__).resolve().parents[1]


class Study:
    def __init__(self,cfg):
        self.cfg=cfg; self.out=Path(cfg['output']).resolve()

    def check(self):
        for tool in ('diamond','cafaeval'):
            if not shutil.which(tool): raise RuntimeError(f'Missing required executable: {tool}')
        if self.cfg['device'].startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        self.out.parent.mkdir(parents=True,exist_ok=True)
        if self.out.exists(): raise FileExistsError(f'Output exists: {self.out}')
        if shutil.disk_usage(self.out.parent).free<self.cfg['minimum_free_gib']*1024**3: raise RuntimeError('Insufficient free storage; check account quota separately')
        if self.cfg['biology_mode']=='required' and (not self.cfg.get('biological_manifest') or not Path(self.cfg['biological_manifest']).is_file()): raise ValueError('Full biological experiment requires a verified manifest; use --sequence-only for a narrower experiment')
        spec=self.cfg['text_encoder']
        if not spec.get('revision') or len(spec['revision'])!=40 or any(c not in '0123456789abcdef' for c in spec['revision']): raise ValueError('Pin the pretrained text encoder to an exact 40-character Hub commit')
        AlignmentSearch(1).probe(self.out.parent)
        self.anchor=Anchor(self.cfg); log('[check] locked anchor and native tools verified')

    def run(self):
        self.check(); self.out.mkdir(); torch.set_num_threads(self.anchor.cfg['threads'])
        dump(self.out/'status.json',{'status':'running','sota_established':False})
        try: self.execute()
        except BaseException as e:
            dump(self.out/'status.json',{'status':'failed','error':str(e),'sota_established':False}); raise

    def prepare(self,rows,features,work,parity=True):
        a=self.anchor; cfg=self.cfg; go=a.model.go
        references={r['protein_id']:r for r in a.refs}; queries={r['protein_id']:r['sequence'] for r in rows}
        if len(queries)!=len(rows): raise ValueError('Duplicate query identifier')
        train_hash={r['sequence_sha256'] for r in a.refs}; train_group={r['group'] for r in a.refs}
        if set(queries)&set(references) or any(r['sequence_sha256'] in train_hash or r['group'] in train_group for r in rows): raise ValueError('Reference leakage')
        work.mkdir(parents=True,exist_ok=False)
        neural=a.neural(rows,features)
        hits_path=AlignmentSearch(a.cfg['threads']).run(queries,{k:r['sequence'] for k,r in references.items()},work/'alignment')
        hits=AlignmentSearch.read(hits_path,queries,{k:r['sequence'] for k,r in references.items()}); log(f'[alignments] {len(hits)}/{len(rows)} query proteins; {sum(map(len,hits.values())):,} HSPs')
        vote_terms=sorted({t for r in a.refs for t in r['labels']}); vote=SharpTransfer(a.refs,a.onto,vote_terms); ev=a.model.evaluator(rows); blocks=[]
        temp=work/'alignment'/'vote.tsv'
        for start in range(0,len(rows),128):
            part=rows[start:start+128]
            with temp.open('w') as f:
                for r in part:
                    for h in hits.get(r['protein_id'],[]): f.write(f'{r["protein_id"]}\t{h.reference}\t{h.identity}\t{h.bits}\n')
            blocks.append(sp.csr_matrix(vote.vote(part,temp)))
        temp.unlink(); sharp=ev.lift(sp.vstack(blocks,format='csr'),vote_terms)
        if parity:
            n=min(cfg['parity_queries'],len(rows)); original=a.model.sharp(rows[:n],work/'native-parity'); diff=sharp[:n]-original; error=float(np.max(np.abs(diff.data))) if diff.nnz else 0.
            dump(work/'parity.json',{'queries':n,'max_abs_difference':error}); log(f'[parity] {error:.6g}')
            if error>1e-6: raise ValueError('BTOP search changed original HiGO-R2 vote')
        embedding=a.model.embedding(rows,features); base=neural.maximum(sharp).tocsr()
        indices=np.array([i for i,t in enumerate(go.terms) if t not in ROOTS],int); terms=[go.terms[i] for i in indices]; ns=np.asarray(go.ns)[indices].astype(int)
        y=native.label_matrix(rows,terms); priors=[v[:,indices].tocsr() for v in (neural,sharp,embedding)]
        log(f'[vocabulary] all eligible terms={len(terms):,}; features={features.shape}; truth pairs={y.nnz:,}; priors={[v.nnz for v in priors]}')
        return references,hits,terms,ns,y,priors,{'dgpro':neural,'sharp':sharp,'embedding':embedding,'anchor':base}

    def execute(self):
        a=self.anchor; cfg=self.cfg; rows=a.rows; features=a.features
        if cfg.get('max_development_groups'):
            group=sorted({r['group'] for r in rows}); rng=np.random.default_rng(cfg['seed']); rng.shuffle(group); keep=set(group[:cfg['max_development_groups']]); ids=np.array([i for i,r in enumerate(rows) if r['group'] in keep]); rows=[rows[i] for i in ids]; features=features[ids]
        fit,cal,screen=split(rows,cfg['seed']); dump(self.out/'partitions.json',{k:[rows[i]['protein_id'] for i in v] for k,v in [('fit',fit),('calibration',cal),('screen',screen)]})
        dump(self.out/'run_lock.json',{'config':cfg,'anchor_policy_sha256':digest(a.run/'policy_lock.json'),'source':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'main.py',*sorted((ROOT/'conditional').glob('*.py')),*sorted((ROOT/'evolution').glob('*.py'))]},'biological_manifest_sha256':digest(cfg['biological_manifest']) if cfg.get('biological_manifest') else None,'scope':'previously opened development cohort only'})
        refs,hits,terms,ns,y,priors,pred=self.prepare(rows,features,self.out/'context')
        if not cfg.get('max_development_groups'):
            old_cal,_=group_split(rows); prior=read(ROOT/'research/reference_selection_calibration.json')['dgpro-max']['mean_fixed_f']; actual=a.model.evaluator([rows[i] for i in old_cal]).score(pred['anchor'][old_cal],a.policy['thresholds']['dgpro-max'])['mean_fixed_f']; log(f'[anchor parity] previous={prior:.6f} current={actual:.6f}')
            if abs(prior-actual)>.002: raise ValueError('Anchor development parity failed')
        bio=BiologicalStore(cfg.get('biological_manifest'),refs,cfg['biology_mode']=='required'); coverage=Counter(); by_partition={k:Counter() for k in ('fit','calibration','screen')}; membership={int(i):k for k,ids in [('fit',fit),('calibration',cal),('screen',screen)] for i in ids}; evidence_dir=self.out/'biological_evidence'; evidence_dir.mkdir()
        for i,r in enumerate(rows):
            bx,side=bio.encode(r)
            for key in ('coordinates','residue_contact_map','residue_conservation_scores','active_site_positions','ligand_binding_residues'):
                if key in side and len(side[key]): coverage[key]+=1; by_partition[membership[i]][key]+=1
            for key in ('active_site_positions','ligand_binding_residues'):
                if any(site.get('go_id') in a.onto.parents for site in side.get(key,[])): coverage[key+'_term_linked']+=1; by_partition[membership[i]][key+'_term_linked']+=1
            # Persist sparse coordinate/edge features and independent site targets,
            # without including query site labels in model inputs.
            if side:
                key=hashlib.sha256(r['protein_id'].encode()).hexdigest(); numeric={k:v for k,v in side.items() if isinstance(v,np.ndarray)}
                if numeric: np.savez_compressed(evidence_dir/f'{key}.npz',**numeric)
                dump(evidence_dir/f'{key}.json',{'id':r['protein_id'],'sequence_sha256':r['sequence_sha256'],'source':bio.rows.get(r['protein_id'],{}),'sites':{k:v for k,v in side.items() if isinstance(v,list)}})
        dump(self.out/'biological_coverage.json',{'proteins':len(rows),'coverage':dict(coverage),'by_partition':{k:dict(v) for k,v in by_partition.items()},'mode':cfg['biology_mode'],'distance_representation':'exact on demand from verified coordinates; no dense matrix stored'})
        log(f'[biological readiness] {dict(coverage)} / {len(rows)}')
        if cfg['biology_mode']=='required':
            required=['coordinates','residue_contact_map','residue_conservation_scores','active_site_positions_term_linked','ligand_binding_residues_term_linked']
            if any(by_partition['fit'][k]<cfg['minimum_channel_records'] for k in required): raise ValueError('Required biological evidence absent or below registered minimum; cannot proceed as full biological experiment')
        cache=Path(cfg['cache']); cache.mkdir(parents=True,exist_ok=True)
        # Disk check based on actual residue count; quota may be stricter.
        needed=sum(len(r['sequence'])*cfg['residue_dim']*2 for r in rows); log(f'[storage] fp16 residue cache upper bound {needed/1024**3:.2f} GiB')
        if shutil.disk_usage(cache).free < needed+2*1024**3: raise ValueError('Insufficient free storage for residue cache')
        residue=ResidueEncoder(a.cfg['encoders']['esm650'],cfg['device'],cache/'residues'); residue.materialize(rows)
        term_features=FunctionEncoder(cfg['text_encoder'],cfg['device']).encode(a.cohort.ontology,a.onto,terms,cache/'functions')
        data=ProteinEvidence(rows,features,priors,y,ns,hits,terms,a.onto,refs,residue,bio,{**cfg,'profile_directory':str(self.out/'profiles')})
        counts=np.array([a.model.counts[a.model.go.idx[t]] for t in terms]); trainer=Trainer(data,term_features,counts,len(refs),cfg,cfg['device']); model_dir=self.out/'fit'; reports={}; paths={}
        all_ids=np.arange(len(rows)); proposal_scores=trainer.crossfit_proposals(fit,cal,screen,model_dir); data.proposals=proposal_scores; sp.save_npz(self.out/'proposals.npz',proposal_scores)
        # Only fit partition labels enter optimization. Calibration labels select
        # thresholds; screen labels are opened once after all candidates are fit.
        dump(self.out/'text_control.json',{'permutation':trainer.shuffled.cpu().tolist(),'changed_terms':int(np.count_nonzero(trainer.shuffled.cpu().numpy()!=np.arange(len(terms)))),'scope':'within namespace and log2 training-frequency bins; singleton bins retained'})
        raw={}; model_modes=['context','unconditioned','local-only','full','shuffle-positions','shuffle-labels','shuffle-text']
        if cfg.get('site_experiment',False): model_modes.append('full-sites')
        if cfg.get('seeds') is None or not cfg['seeds']: raise ValueError('Require seeds')
        for mode in model_modes:
            for seed in cfg['seeds']:
                model=trainer.fit(mode,fit,model_dir,seed); del model
            models=trainer.load_ensemble(mode,model_dir,cfg['seeds'])
            raw[mode],_=trainer.predict_ensemble(models,all_ids,mode,False)
            pred[mode]=a.model.evaluator(rows).lift(raw[mode],terms)
            if mode in ('context','full','full-sites'):
                _,reports[mode]=trainer.predict_ensemble(models,screen,mode,True)
            del models
            log(f'[predict:{mode}] scores={raw[mode].nnz:,}')
        pred['max-all']=pred['anchor'].maximum(pred['embedding']).tocsr()
        pred['anchor-recalibrated']=pred['anchor']
        candidates=[name for name in ('full','full-sites') if name in reports]
        if any(reports['context']['scored_pairs']!=reports[name]['scored_pairs'] or not reports[name]['scored_pairs'] for name in candidates):
            raise ValueError('Conditional log-score populations differ or are empty')
        gains={name:float(reports['context']['observed_log_loss']-reports[name]['observed_log_loss']) for name in candidates}
        dump(self.out/'conditional_information.json',{'scope':'model-dependent held-out observed-label log-score difference; not conditional mutual information','gain_nats_per_scored_pair':gains,'reports':reports})
        # Opportunity counts are computed after fitting on held-out labels, never
        # used as candidate features or for selection of additional candidates.
        baseline=pred['anchor'][:,[a.model.go.idx[t] for t in terms]].tocsr(); truth=y[screen]; b=baseline[screen].copy(); threshold=np.array([a.policy['thresholds']['dgpro-max'][native.ASPECTS[k]] for k in ns]); b.data=(b.data>=threshold[b.indices]).astype(np.float32); b.eliminate_zeros(); inter=truth.multiply(b)
        dump(self.out/'opportunity.json',{'observed_missing_pairs':int(truth.nnz-inter.nnz),'observed_extra_pairs':int(b.nnz-inter.nnz),'candidate_recall_full':reports['full']['candidate_recall']})
        self.evaluate(rows,pred,cal,screen,gains)
        winner=read(self.out/'selection.json')['winner']
        selected=baseline if winner=='anchor' else raw[winner]
        self.frontier(rows,terms,selected,cal,screen,winner)
        selected_names=list(dict.fromkeys(['anchor',winner]))
        threshold_file=read(self.out/'screen/thresholds.json')
        audit_screen(a,[rows[i] for i in screen],{name:pred[name][screen] for name in selected_names},threshold_file,hits,self.out/'screen')
        lock=read(self.out/'run_lock.json')
        if cfg.get('biological_manifest') and digest(cfg['biological_manifest'])!=lock['biological_manifest_sha256']: raise ValueError('Biological manifest changed during execution')
        reports=[self.out/'conditional_information.json',self.out/'selection.json',self.out/'frontier.json',self.out/'frontier.tsv',self.out/'opportunity.json',self.out/'biological_coverage.json',self.out/'fit/proposal_crossfit.json',self.out/'text_control.json',*sorted((self.out/'screen').glob('*.json')),*sorted((self.out/'screen').glob('official_*.tsv')),self.out/'screen/identity.tsv']
        dump(self.out/'report_lock.json',{str(p.relative_to(self.out)):digest(p) for p in reports})
        dump(self.out/'model_manifest.json',{'terms':terms,'text_features_sha256':digest(cache/'functions'/'functions.npy'),'proposals_sha256':digest(self.out/'proposals.npz'),'checkpoints':{p.name:digest(p) for p in model_dir.glob('*.pt')},'selection_sha256':digest(self.out/'selection.json'),'report_lock_sha256':digest(self.out/'report_lock.json'),'frontier_sha256':digest(self.out/'frontier.json'),'run_lock_sha256':digest(self.out/'run_lock.json'),'scope':'development-trained; no independent SOTA confirmation'})
        winner=read(self.out/'selection.json')['winner']
        dump(self.out/'status.json',{'status':'development_complete','winner':winner,'biology_mode':cfg['biology_mode'],'sota_established':False,'scope':'opened development only; independent temporal and native SOTA evaluation pending'})

    def frontier(self,rows,terms,scores,cal,screen,winner):
        a=self.anchor; decoder=FrontierDecoder(a.onto,terms)
        # Fit cardinality on calibration only. Report distinct set predictions,
        # never substitute them for the continuous-ranking comparison.
        labels=[set(r['labels'])-ROOTS for r in rows]
        decoder.fit(scores[cal].toarray(),[labels[i] for i in cal]); selected=[]
        for start in range(0,len(screen),64): selected.extend(decoder.decode(scores[screen[start:start+64]].toarray()))
        truth=[labels[i] for i in screen]; exact=float(np.mean([p==y for p,y in zip(selected,truth)])); jaccard=float(np.mean([len(p&y)/max(1,len(p|y)) for p,y in zip(selected,truth)]));
        dump(self.out/'frontier.json',{'scope':'calibration-fitted cardinality control; not native autoregressive instruction tuning','winner':winner,'exact_set_accuracy':exact,'jaccard':jaccard,'coef':decoder.model.coef_.tolist(),'intercept':float(decoder.model.intercept_)})
        with (self.out/'frontier.tsv').open('w') as f:
            for i,p in zip(screen,selected):
                for t in sorted(p): f.write(f'{rows[i]["protein_id"]}\t{t}\n')
        log(f'[frontier] exact={exact:.6f} jaccard={jaccard:.6f}')

    def evaluate(self,rows,pred,cal,screen,gains):
        a=self.anchor; cfg=self.cfg; ev=a.model.evaluator([rows[i] for i in screen]); cv=a.model.evaluator([rows[i] for i in cal]); scores={}; ext={}; thresholds={}; paired={}; folder=self.out/'screen'; folder.mkdir(); (folder/'predictions').mkdir()
        thresholds=choose_thresholds(pred,cv,cal,a.policy['thresholds']['dgpro-max'])
        components={}
        for name,p in pred.items():
            scores[name]=ev.score(p[screen],thresholds[name]); ext[name]=metrics_mean(native.extended_metrics(ev,p[screen],thresholds[name])); ev.export(folder/'predictions'/f'{name}.tsv',p[screen]); log(f'[screen:{name}] {scores[name]["mean_fixed_f"]:.6f} {ext[name]}')
            components[name]=native.components(ev,p[screen],thresholds[name])
        ev.truth.to_csv(folder/'truth.tsv',sep='\t',header=False,index=False); native.official(a.cfg,folder)
        report=pd.read_csv(folder/'official/evaluation_all.tsv',sep='\t'); by=report.groupby(['filename','ns']).agg(Fmax=('f','max'),IA_Fmax=('f_w','max'),Smin=('s','min'),IA_Smin=('s_w','min')).reset_index(); by.to_csv(folder/'official_by_namespace.tsv',sep='\t',index=False); means=by.groupby('filename')[['Fmax','IA_Fmax','Smin','IA_Smin']].mean(); means.to_csv(folder/'official_means.tsv',sep='\t'); official={str(k).removesuffix('.tsv'):v for k,v in means.to_dict('index').items()}
        if set(official)!=set(pred) or not np.isfinite(means.to_numpy()).all() or any(report[report.filename==f'{n}.tsv'].ns.nunique()!=3 for n in pred): raise ValueError('Incomplete native evaluation')
        decisions={}
        for candidate,gain in gains.items():
            paired[candidate]={name:paired_cluster(components[candidate],components[name],cfg['bootstrap'],len(gains)*(len(pred)-1),cfg['seed']) for name in pred if name!=candidate}
            checks={'conditional_predictive_gain':gain>0,'practical_gain':paired[candidate]['anchor']['delta']['mean']['estimate']>=cfg['min_delta'],'positive_ci_all_controls':all(v['delta']['mean']['lo']>0 for v in paired[candidate].values())}
            for k in ext[candidate]: checks[k]=all(ext[candidate][k]>v[k] for n,v in ext.items() if n!=candidate)
            for k in official[candidate]: checks[k]=all((official[candidate][k]>v[k] if k.endswith('Fmax') else official[candidate][k]<v[k]) for n,v in official.items() if n!=candidate)
            decisions[candidate]={'accepted':all(checks.values()),'checks':checks}
        accepted=[name for name,v in decisions.items() if v['accepted']]
        if len(accepted)>1: raise ValueError('Strict dominance cannot hold for multiple competing candidates')
        winner=accepted[0] if accepted else 'anchor'
        dump(folder/'metrics.json',scores); dump(folder/'extended.json',ext); dump(folder/'paired.json',paired); dump(folder/'thresholds.json',thresholds)
        dump(folder/'prediction_hashes.json',{str(p.relative_to(folder)):digest(p) for p in [folder/'truth.tsv',*sorted((folder/'predictions').glob('*.tsv'))]})
        dump(self.out/'selection.json',{'winner':winner,'accepted':bool(accepted),'decisions':decisions,'thresholds':thresholds[winner] if accepted else a.policy['thresholds']['dgpro-max']})
        log(f'[selection] {winner}; decisions={decisions}')
