import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from functional.representation import MeanResidues
from functional.retrieval import AnnotationVote, Neighbours, labels, read_hits
from functional.ranking import CandidateRanker
from scipy.sparse import csr_matrix, vstack
from types import SimpleNamespace
import joblib


class Experiment:
    def __init__(self, args):
        self.args = args
        self.repo = Path(args.repo).resolve()
        self.run = Path(args.run).resolve()
        self.out = Path(args.out).resolve()
        if self.out == self.run or self.run in self.out.parents:
            raise ValueError('Output must be outside the locked run')
        self.cfg = yaml.safe_load(Path(args.config).read_text())
        sys.path.insert(0, str(self.repo))
        spec = importlib.util.spec_from_file_location('legacy_ontologue_main', self.repo/'main.py')
        self.legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.legacy)

    def execute(self):
        from ontologue.util import digest, seed_everything, write_json
        from ontologue.partition import Cohorts
        from ontologue.retrieval import HomologyTransfer, Hit
        from ontologue.routing import identity_bins
        from ontologue.sequence import ResidueStore
        from ontologue.report import weights
        from ontologue.ontology import Ontology, Vocabulary
        from ontologue.data import load_proteins
        import os
        os.chdir(self.repo)
        cfg = yaml.safe_load((self.run/'config.yaml').read_text())
        lock = json.loads((self.run/'lock.json').read_text())
        for name, expected in lock['files'].items():
            if digest(self.run/name)!=expected:
                raise ValueError(f'Locked artifact changed: {name}')
        for name, expected in lock['source'].items():
            if digest(self.repo/name)!=expected:
                raise ValueError(f'Locked source changed: {name}')
        if digest(cfg['ontology'])!=lock['ontology_sha256'] or (cfg['ia'] and digest(cfg['ia'])!=lock['ia_sha256']):
            raise ValueError('Ontology or IA changed')
        if cfg['mode'] not in ('real','fixture'):
            raise ValueError('Use full real or fixture run')
        self.out.mkdir(parents=True, exist_ok=False)
        seed_everything(self.cfg['seed']); torch.set_num_threads(self.cfg['threads'])
        device = torch.device(self.args.device)
        if device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        ontology = Ontology(cfg['ontology'])
        rows = load_proteins(cfg['data']['development'], ontology, 'dev')
        if self.legacy.Pipeline.fingerprint(rows)!=lock['development_fingerprint']:
            raise ValueError('Development data changed')
        cohorts = Cohorts.restore(rows, self.run/'splits.json')
        train, route, calibrate, audit = (cohorts[x] for x in ('train','route','calibrate','audit'))
        vocab = Vocabulary(ontology,[p.labels for p in train]); ia = weights(vocab,cfg['ia'])
        if vocab.terms!=json.loads((self.run/'vocabulary.json').read_text()):
            raise ValueError('Vocabulary changed')
        if self.args.cache:
            cache = Path(self.args.cache).resolve()
        elif cfg['cache'].get('shared_root'):
            import hashlib
            key = hashlib.sha256(json.dumps([cfg['encoder'], sorted({hashlib.sha256(p.sequence.encode()).hexdigest() for p in rows})],sort_keys=True).encode()).hexdigest()
            cache = Path(cfg['cache']['shared_root'])/key
        else:
            cache = self.run/'residue_cache'
        if not (cache/'manifest.json').exists():
            if cfg['mode']!='fixture':
                raise FileNotFoundError(f'Residue cache missing: {cache}; pass --cache')
            cache = self.out/'fixture_cache'
            ResidueStore(cache,rows,cfg['encoder'],device,cfg['cache']['batch_size'])
        store = MeanResidues(cache,train+route+calibrate+audit,cfg['encoder'])
        x = store.pool(train)
        y = labels(train,vocab)
        print(f'[labels] training={y.shape}, nnz={y.nnz}',flush=True)
        from ontologue.metrics import evaluate, fixed_thresholds, paired_group_ci
        r_cfg = dict(cfg['retrieval'])
        if cfg['mode']=='real':
            r_cfg['method']='cached'
        transfer=HomologyTransfer(vocab,train,r_cfg,self.out)
        raw=Neighbours(x,self.cfg['neighbours'],device,self.cfg['temperature'])
        vote=AnnotationVote(y,vocab)
        ranker=CandidateRanker(self.cfg,vocab,transfer.frequency,ia)

        def stream(name, records):
            emb = store.pool(records)
            target = labels(records,vocab)
            if cfg['mode']=='real':
                hits=read_hits(self.run/f'{name}.hits.tsv',records,train,Hit,r_cfg['top_k'])
            else:
                hits=transfer.search(records,name)
            for start in range(0,len(records),self.cfg['query_batch']):
                end=min(start+self.cfg['query_batch'],len(records)); batch=records[start:end]
                ev=transfer.transfer(batch,hits,name)
                q=vote.predict(*raw.search(emb[start:end]))
                truth=target[start:end].toarray().astype(bool)
                yield batch,ev,q,truth
                print(f'[{name}] {end:,}/{len(records):,} proteins; scores={q.shape}',flush=True)

        def examples(name, records, training):
            result={a:[] for a in ranker.aspects}
            for batch,ev,q,truth in stream(name,records):
                for j,p in enumerate(batch):
                    for i,a in enumerate(ranker.aspects):
                        cols=ranker.columns[a]
                        if not truth[j,cols].any():
                            continue
                        t,f=ranker.features(ev.scores[j],q[j],ev.summary[j,i],len(p.sequence),a)
                        target=truth[j,t].astype(np.int32)
                        if len(t) and (not training or (target.any() and not target.all())):
                            result[a].append((f,target))
            return result

        print('[01] fit candidate ranker on route cohort',flush=True)
        ranker.fit(examples('route',route,True))
        # Use one cluster-disjoint half for score calibration; the other half
        # for choosing each baseline and ranker operating threshold.
        from sklearn.model_selection import GroupShuffleSplit
        i,j=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=self.cfg['seed']).split(calibrate,groups=[p.group for p in calibrate]))
        cal_fit=[calibrate[k] for k in i]; threshold_rows=[calibrate[k] for k in j]
        # Cached alignment files contain the full cohort. Stream it once and
        # collect only the designated calibration rows for fitting.
        keep={p.key for p in cal_fit}
        cal_examples={a:[] for a in ranker.aspects}
        for batch,ev,q,truth in stream('calibrate',calibrate):
            for k,p in enumerate(batch):
                if p.key not in keep:
                    continue
                for aidx,a in enumerate(ranker.aspects):
                    if not truth[k,ranker.columns[a]].any():
                        continue
                    t,f=ranker.features(ev.scores[k],q[k],ev.summary[k,aidx],len(p.sequence),a)
                    if len(t):
                        cal_examples[a].append((f,truth[k,t].astype(np.int32)))
        print('[02] fit monotone observed-label candidate calibration',flush=True)
        ranker.calibrate(cal_examples)
        del cal_examples
        joblib.dump({'models':ranker.models,'calibrators':ranker.calibrators,'terms':vocab.terms,'config':self.cfg},self.out/'ranker.joblib')

        def score(name,records,keep=None):
            blocks={m:[] for m in ('homology','embedding','max','fallback','ranker','frequency')}; truths=[]; groups=[]; bins=[]
            for batch,ev,q,truth in stream(name,records):
                take=np.array([keep is None or p.key in keep for p in batch],dtype=bool)
                if not take.any():
                    continue
                r=ev.scores
                fallback=r.copy()
                for i,a in enumerate(ranker.aspects):
                    mask=ev.summary[:,i,3]==0
                    cols=ranker.columns[a]
                    fallback[np.ix_(mask,cols)]=q[np.ix_(mask,cols)]
                pred=ranker.predict_batch(r,q,ev.summary,[len(p.sequence) for p in batch])
                freq=np.zeros_like(r)
                for a,cols in ranker.columns.items():
                    t=cols[ranker.top(transfer.frequency[cols],self.cfg['embedding_candidates'])]
                    freq[:,t]=transfer.frequency[t]
                freq=vocab.propagate(freq)
                for key,value in zip(blocks,(r,q,np.maximum(r,q),fallback,pred,freq)):
                    if not np.isfinite(value).all() or value.min()<0 or value.max()>1.000001:
                        raise ValueError(f'Invalid scores: {key}')
                    blocks[key].append(csr_matrix(value[take]))
                truths.append(csr_matrix(truth[take])); groups.extend(p.group for p,k in zip(batch,take) if k)
                bin_names=np.full(len(batch),'unassigned',dtype=object)
                for b,mask in identity_bins(ev).items(): bin_names[mask]=b
                bins.extend(bin_names[take])
            return {k:vstack(v,format='csr') for k,v in blocks.items()},vstack(truths,format='csr'),np.asarray(groups),np.asarray(bins)

        print('[03] lock thresholds on disjoint calibration clusters',flush=True)
        scores,truth,_,_=score('calibrate',calibrate,{p.key for p in threshold_rows})
        thresholds={m:{} for m in scores}
        for a,cols in ranker.columns.items():
            v=SimpleNamespace(aspects=vocab.aspects[cols]); target=truth[:,cols].toarray().astype(bool)
            for m,p in scores.items():
                thresholds[m].update(fixed_thresholds(target,p[:,cols].toarray(),v,ia[cols]))
        write_json(self.out/'thresholds.json',thresholds)
        del scores,truth
        print('[04] exploratory audit (previously inspected, not fresh confirmation)',flush=True)
        scores,truth,groups,bins=score('audit',audit)
        result={m:{} for m in scores}; comparisons={}
        for a,cols in ranker.columns.items():
            print(f'[metrics:{a}] before rows={len(audit):,}, terms={len(cols):,}',flush=True)
            v=SimpleNamespace(aspects=vocab.aspects[cols]); target=truth[:,cols].toarray().astype(bool); w=ia[cols]
            for m,p in scores.items():
                result[m].update(evaluate(target,p[:,cols].toarray(),v,w,thresholds[m]))
            p=scores['ranker'][:,cols].toarray(); comparisons[a]={}
            for m in ('homology','embedding','max','fallback','frequency'):
                b=scores[m][:,cols].toarray(); comparisons[a][m]={}
                for scope,mask in [('all',np.ones(len(audit),bool)),('no_hit',bins=='no_hit'),('remote_hit',np.isin(bins,['remote_0_30','remote_30_50'])),('remote_or_no_hit',np.isin(bins,['no_hit','remote_0_30','remote_30_50'])),('close_covered',bins=='close_covered')]:
                    comparisons[a][m][scope]=paired_group_ci(target[mask],p[mask],b[mask],w,thresholds['ranker'][a],thresholds[m][a],groups[mask],self.cfg['bootstrap'],self.cfg['seed'])
                del b
            del p,target
            print(f'[metrics:{a}] after {[(m,round(d[a]["fixed_f"],4)) for m,d in result.items()]}',flush=True)
        write_json(self.out/'feature_importance.json',{a:dict(zip(ranker.feature_names, map(float,m.booster_.feature_importance(importance_type='gain')))) for a,m in ranker.models.items()})
        write_json(self.out/'metrics.json',result); write_json(self.out/'paired_fixed_f.json',comparisons)
        write_json(self.out/'manifest.json',{'mode':cfg['mode'],'parent_lock_sha256':digest(self.run/'lock.json'),'configuration':self.cfg,
             'train':len(train),'route':len(route),'calibration_fit':len(cal_fit),'threshold_selection':len(threshold_rows),'audit':len(audit),'external_opened':False,'status':'exploratory candidate ranking, not SOTA'})
        print(f'[complete] {self.out}; no external test loaded',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True); p.add_argument('--run',required=True)
    p.add_argument('--out',required=True); p.add_argument('--config',default='configs/pilot.yaml')
    p.add_argument('--cache'); p.add_argument('--device',default='cpu')
    Experiment(p.parse_args()).execute()


if __name__=='__main__':
    main()
