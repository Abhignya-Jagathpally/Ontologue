"""One pipeline: locked encoders, evolutionary and embedding evidence, honest evaluation."""
from pathlib import Path
from collections import Counter, defaultdict
from types import SimpleNamespace
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml

from .policy import CANDIDATES, combine, choose, group_split

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path.insert(0, str(ENGINE))
import competitive_stage as native
from ontologue.io import digest, dump, fasta, log, table, write_fasta, ROOTS
from ontologue.retrieval import SharpTransfer

ASPECTS = native.ASPECTS


def read_json(path):
    return json.loads(Path(path).read_text())


def thresholds(metrics):
    return {a: metrics[a]['threshold'] for a in ASPECTS}


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Integrity check failed: {path}')


class LockedModel:
    def __init__(self, config, prepared, fit, cache, device):
        self.cfg = yaml.safe_load(Path(config).read_text())['competitive']
        self.fit = Path(fit)
        self.device = device
        self.lock_path = self.fit / 'selection_lock.json'
        self.lock = read_json(self.lock_path)
        self.cfg_hash = digest(config)
        self.cohort = native.Cohort(prepared, self.cfg, ['train', 'validation'])
        lock = self.lock
        if not lock['passes_point_gate'] or lock['winner'] != 'bce-17':
            raise ValueError('This consolidation requires the confirmed BCE-17 checkpoint')
        if lock['prepared'] != self.cohort.sha or lock['config'] != self.cfg:
            raise ValueError('Prepared/configuration lock mismatch')
        verify(native.__file__, lock['source_sha256'])
        verify(self.fit/'metrics.json', lock['validation_metrics_sha256'])
        if Path(self.cfg['ontology_for_cli']).resolve() != Path(self.cohort.ontology).resolve():
            raise ValueError('Ontology paths differ')
        self.spec = lock['feature_identity']['model']
        self.cache = native.FeatureCache(cache, self.spec, self.cohort)
        if self.cache.identity != lock['feature_identity']:
            raise ValueError('Encoder identity mismatch')
        for part, sha in lock['feature_metadata'].items():
            verify(self.cache.root/f'{part}.json', sha)
        for rec in lock['checkpoints'].values():
            verify(self.fit/rec['checkpoint'], rec['sha256'])
        self.scorer = native.native_scorer(self.cfg['pfa_repo'])
        self.pu = native.native_pu(self.cfg['pu_repo'])
        self.go = self.scorer[0](self.cohort.ontology, self.cfg['ia'])
        self.refs = self.cohort.rows['train']
        if len(self.refs) < 2: raise ValueError('At least two reference proteins required')
        self.counts = np.zeros(len(self.go.terms), dtype=np.int64)
        for t,n in Counter(t for r in self.refs for t in set(r['labels'])).items():
            self.counts[self.go.idx[t]] = n
        self.ref_labels = native.label_matrix(self.refs, self.go.terms)
        self.ref_features = self.cache.load('train')
        log(f'[lock] {digest(self.lock_path)}; train={len(self.refs):,}; terms={len(self.go.terms):,}')

    def evaluator(self, rows):
        c = SimpleNamespace(ontology=self.cohort.ontology, rows={'query': rows})
        return native.Evaluator(self.scorer, c, self.cfg, 'query')

    def neural(self, rows, features):
        ev = self.evaluator(rows)
        result = sp.csr_matrix((len(rows),len(self.go.terms)), dtype=np.float32)
        for a in ASPECTS:
            rec = self.lock['checkpoints'][f'{a}-bce-17']
            model = native.build_head(self.pu, rec['terms'], rec['counts'], rec['dim'], self.cfg, self.device, rec['seed'])
            model.load_state_dict(torch.load(self.fit/rec['checkpoint'], map_location=self.device, weights_only=True))
            local = native.sparse_scores(model, features, self.device, self.cfg['batch'], 1500, .01)
            result += ev.lift(local,rec['terms'])
            del model
            log(f'[neural:{a}] shape={local.shape} nnz={local.nnz:,}')
        return result.tocsr()

    def query_features(self, rows, out):
        ids = [r['protein_id'] for r in rows]
        hashes = [hashlib.sha256(r['sequence'].encode()).hexdigest() for r in rows]
        identity = hashlib.sha256(json.dumps(list(zip(ids, hashes))).encode()).hexdigest()
        c = SimpleNamespace(sha=identity, rows={'query':rows})
        cache = native.FeatureCache(out, self.spec, c)
        cache.extract('query',self.device,self.cfg['token_budget'])
        return cache.load('query')

    def sharp(self, rows, out):
        # Native historical sharp vote formula, all eligible train references.
        out.mkdir(parents=True, exist_ok=False)
        terms = sorted({t for r in self.refs for t in r['labels']})
        go = native.UnifiedOntology(self.cohort.ontology)
        transfer = SharpTransfer(self.refs,go,terms)
        ref, query = out/'ref.fasta', out/'query.fasta'
        write_fasta(ref,{r['protein_id']:r['sequence'] for r in self.refs})
        write_fasta(query,{r['protein_id']:r['sequence'] for r in rows})
        db, hits = out/'ref', out/'hits.tsv'
        threads = str(self.cfg['threads'])
        for cmd in (['diamond','makedb','--in',str(ref),'--db',str(db),'--threads',threads],
                    ['diamond','blastp','--query',str(query),'--db',str(db),'--out',str(hits),'--more-sensitive','--evalue','0.001','--max-target-seqs','51','--max-hsps','1','--threads',threads,'--outfmt','6','qseqid','sseqid','pident','bitscore']):
            log('[diamond] '+' '.join(cmd)); subprocess.run(cmd,check=True)
        by = defaultdict(list)
        refs = {r['protein_id'] for r in self.refs}
        allowed = {r['protein_id'] for r in rows}
        for q,r,ident,bits in table(hits,4):
            if q not in allowed or r not in refs:
                raise ValueError('Unexpected hit')
            if q != r:
                by[q].append((q,r,ident,bits))
        blocks = []
        temp = out/'chunk.tsv'
        for i in range(0,len(rows),128):
            subset = rows[i:i+128]
            with temp.open('w') as f:
                for r in subset:
                    for hit in by.get(r['protein_id'],[]):
                        f.write('\t'.join(hit)+'\n')
            blocks.append(sp.csr_matrix(transfer.vote(subset,temp)))
        temp.unlink()
        with (out/'identity.tsv').open('w') as f:
            f.write('protein_id\tbest_identity_percent\thits\n')
            for r in rows:
                hits0 = by.get(r['protein_id'],[])
                best = max((float(x[2]) for x in hits0),default=-1)
                f.write(f"{r['protein_id']}\t{best}\t{len(hits0)}\n")
        log(f'[sharp] query hits={len(by):,}/{len(rows):,}')
        return self.evaluator(rows).lift(sp.vstack(blocks,format='csr'),terms)

    def embedding(self, rows, features, batch=64, k=50):
        # Exact cosine KNN on cached ESM features; no supervised projection.
        ref = torch.as_tensor(np.array(self.ref_features),device=self.device)
        ref = torch.nn.functional.normalize(ref.float(),dim=1)
        labels = self.ref_labels.tocsr()
        aspect = [np.flatnonzero(self.go.ns==i) for i in range(3)]
        presence = [(labels[:,cols].getnnz(axis=1)>0).astype(np.float32) for cols in aspect]
        blocks = []
        ref_ids = {r['protein_id']:i for i,r in enumerate(self.refs)}
        for i in range(0,len(rows),batch):
            q = torch.nn.functional.normalize(torch.as_tensor(np.array(features[i:i+batch]),device=self.device).float(),dim=1)
            sims = q@ref.T
            for j,r in enumerate(rows[i:i+batch]):
                if r['protein_id'] in ref_ids:
                    sims[j,ref_ids[r['protein_id']]] = -torch.inf
            values, idx = sims.topk(min(k,len(self.refs)-1),dim=1)
            weights = torch.softmax(values/.05,dim=1).cpu().numpy()
            idx = idx.cpu().numpy()
            rr = np.repeat(np.arange(len(idx)),idx.shape[1])
            votes = sp.csr_matrix((weights.ravel(),(rr,idx.ravel())),shape=(len(idx),len(self.refs)))
            p = (votes@labels).tocsr()
            # Normalize within aspects over neighbors with annotations in that aspect.
            pieces = []
            for cols,present in zip(aspect,presence):
                den = np.asarray(votes@present).ravel()
                inv = np.divide(1.,den,out=np.zeros_like(den),where=den>0)
                pp = p[:,cols].multiply(inv[:,None]).tocoo()
                pieces.append(sp.csr_matrix((pp.data,(pp.row,cols[pp.col])),shape=p.shape))
            p = sum(pieces[1:],pieces[0]).tocsr()
            p.data = np.clip(p.data,0,1)
            blocks.append(p)
            if i==0 or i+batch>=len(rows) or i%1024==0:
                log(f'[embedding-KNN] {min(i+batch,len(rows)):,}/{len(rows):,}')
        del ref
        return sp.vstack(blocks,format='csr')

    def evidence(self, rows, features, out):
        out.mkdir(parents=True,exist_ok=False)
        matrices = (self.neural(rows,features), self.sharp(rows,out/'diamond'), self.embedding(rows,features))
        for n,p in zip(('neural','sharp','embedding'),matrices):
            log(f'[evidence:{n}] shape={p.shape} nnz={p.nnz:,}')
        return matrices

    def candidate(self,name,matrices):
        return combine(name,*matrices,self.counts,self.go.ns)

    def overlap(self, rows, out):
        # Read only identifiers and sequence hashes from all three locked partitions.
        ids, hashes = set(), set()
        for part in ('train','validation','audit'):
            path = self.cohort.path/f'{part}.jsonl'
            verify(path,self.cohort.manifest['outputs'][path.name])
            for r in native.jsonlines(path):
                ids.add(r['protein_id']); hashes.add(r['sequence_sha256'])
        keep = []
        with (out/'overlap.tsv').open('w') as f:
            f.write('protein_id\taccession_overlap\texact_sequence_overlap\n')
            for i,r in enumerate(rows):
                a = r['protein_id'] in ids
                b = hashlib.sha256(r['sequence'].encode()).hexdigest() in hashes
                f.write(f"{r['protein_id']}\t{int(a)}\t{int(b)}\n")
                if not (a or b): keep.append(i)
        log(f'[overlap] strict={len(keep):,}/{len(rows):,}; no exact-match claim only')
        return np.array(keep,dtype=int)


class Pipeline:
    def __init__(self, settings):
        self.settings = settings
        self.out = Path(settings['output']).resolve()
        self.model = LockedModel(settings['competitive_config'],settings['prepared'],settings['fit'],settings['cache'],settings['device'])
        if settings.get('expected_selection_lock_sha256'): verify(self.model.lock_path,settings['expected_selection_lock_sha256'])
        torch.set_num_threads(int(self.model.cfg['threads']))
        torch.set_float32_matmul_precision('high')
        self.identity = {'source':digest(Path(__file__)), 'policy':digest(Path(__file__).with_name('policy.py')), 'model_lock':digest(self.model.lock_path), 'prepared':self.model.cohort.sha, 'config':self.model.cfg_hash, 'candidates':list(CANDIDATES),'min_delta':settings['min_delta'],'engine_files':{str(p.relative_to(ENGINE)):digest(p) for p in sorted(ENGINE.rglob('*.py'))}}

    def select(self):
        m = self.model
        dest = self.out/'development'
        dest.mkdir(parents=True,exist_ok=False)
        rows = m.cohort.rows['validation']
        features = m.cache.load('validation')
        matrices = m.evidence(rows,features,dest/'evidence')
        cal, screen = group_split(rows)
        ev_cal = m.evaluator([rows[i] for i in cal])
        ev_screen = m.evaluator([rows[i] for i in screen])
        results = {}
        for name in CANDIDATES:
            p = m.candidate(name,tuple(x[cal] for x in matrices))
            results[name] = ev_cal.score(p)
            log(f'[calibration] {name} IA-Fmax={results[name]["mean_fixed_f"]:.5f}')
        challenger = choose(results,'neural',self.settings['min_delta'])
        # Only the challenger and the two strongest reference controls enter the screen.
        screen_matrices = tuple(x[screen] for x in matrices)
        ps = {n:m.candidate(n,screen_matrices) for n in set((challenger,'neural','sharp'))}
        ts = {n:thresholds(results[n]) for n in ps}
        # Preserve the actual locked checkpoint thresholds if the candidate is rejected.
        ts['neural'] = m.lock['thresholds']['bce-17']
        ts['sharp'] = m.lock['thresholds']['sharp-vote']
        screen_results = {n:ev_screen.score(p,ts[n]) for n,p in ps.items()}
        extended = {n:native.extended_metrics(ev_screen,p,ts[n]) for n,p in ps.items()}
        delta = screen_results[challenger]['mean_fixed_f']-screen_results['neural']['mean_fixed_f']
        ap = lambda n: float(np.mean([extended[n][a]['macro_aupr_observed'] for a in ASPECTS]))
        # A second guard: do not further damage the known macro-AP weakness.
        accepted = challenger != 'neural' and delta >= self.settings['min_delta'] and ap(challenger) >= ap('neural')
        winner = challenger if accepted else 'neural'
        paired = native.paired_audit(ev_screen,ps[challenger],ps['neural'],ts[challenger],ts['neural'],m.cfg['bootstrap']) if challenger!='neural' else None
        if accepted and paired['delta']['mean']['lo'] <= 0:
            accepted = False; winner = 'neural'
        lock = {**self.identity,'winner':winner,'thresholds':ts[winner],'challenger':challenger,'accepted':accepted,'scope':'development selection only; base model previously selected on all validation; not independent confirmation'}
        dump(dest/'calibration.json',results); dump(dest/'screen.json',screen_results); dump(dest/'extended.json',extended); dump(dest/'paired.json',paired); dump(self.out/'policy_lock.json',lock)
        log(f'[selection] {winner}; accepted challenger={accepted}; delta={delta:+.5f}')
        return lock

    def load_policy(self,path):
        p = read_json(path)
        if any(p.get(k)!=v for k,v in self.identity.items()) or p['winner'] not in CANDIDATES:
            raise ValueError('Policy lock mismatch')
        return p

    def predict(self, fasta_path, policy, dest):
        m = self.model
        dest.mkdir(parents=True,exist_ok=False)
        seqs = fasta(fasta_path)
        if not seqs: raise ValueError('Empty FASTA')
        alphabet = set('ACDEFGHIKLMNPQRSTVWYXBZUO')
        if any(set(s)-alphabet for s in seqs.values()): raise ValueError('Invalid residue alphabet')
        rows = [{'protein_id':p,'sequence':s,'labels':[],'group':p} for p,s in seqs.items()]
        keep = m.overlap(rows,dest)
        features = m.query_features(rows,dest/'cache')
        matrices = m.evidence(rows,features,dest/'evidence')
        predictions = {n:m.candidate(n,matrices) for n in {'neural','sharp','embedding',policy['winner']}}
        pdir = dest/'predictions'; pdir.mkdir()
        ev = m.evaluator(rows)
        for n,p in predictions.items(): ev.export(pdir/f'{n}.tsv',p)
        # Raw CAFA export is capped before propagation. Separately emit actual
        # hierarchy-closed annotations at the fixed namespace thresholds.
        from cafa6.knn_sharp import to_submission
        selected = predictions[policy['winner']]
        with (dest/'annotations.tsv').open('w') as f:
            f.write('protein_id\tgo_id\tscore\tmethod\n')
            for start in range(0,len(rows),256):
                raw=to_submission(selected[start:start+256],top_k=1500,min_score=.01)
                closed=m.go.propagate_max(raw).tocsr()
                for i,row in enumerate(rows[start:start+256]):
                    for j,v in zip(closed.indices[closed.indptr[i]:closed.indptr[i+1]],closed.data[closed.indptr[i]:closed.indptr[i+1]]):
                        k=int(m.go.ns[j]); t=m.go.terms[j]
                        if k in (0,1,2) and t not in ROOTS and float(v)>=policy['thresholds'][ASPECTS[k]]-1e-8:
                            f.write(f"{row['protein_id']}\t{t}\t{v:.3f}\t{policy['winner']}\n")
        log('[annotations] hierarchy-closed fixed-threshold output written')
        dump(dest/'manifest.json',{'policy':policy,'fasta_sha256':digest(fasta_path),'n':len(rows),'strict_n':len(keep),'files':{p.name:digest(p) for p in pdir.glob('*.tsv')},'annotations_sha256':digest(dest/'annotations.tsv')})
        return rows,keep,predictions

    def evaluate(self, rows, keep, predictions, policy, truth_path, dest, comparators, joint_keep=None):
        m = self.model
        labels = defaultdict(set)
        aliases = native.UnifiedOntology(m.cohort.ontology).alias
        allowed = {r['protein_id'] for r in rows}
        unknown = 0
        for pid,term in table(truth_path,2):
            if pid not in allowed: raise ValueError('Truth outside query cohort')
            term=aliases.get(term,term)
            if term not in m.go.idx: unknown += 1; continue
            if term not in ROOTS: labels[pid].add(term)
        if not labels: raise ValueError('Empty mapped truth')
        log(f'[truth] proteins={len(labels):,} unknown_GO_rows={unknown:,}')
        for r in rows: r['labels']=sorted(labels[r['protein_id']])
        # Comparator TSVs are data, never model inputs. Require exact expected checksum when configured.
        ix = {r['protein_id']:i for i,r in enumerate(rows)}
        for name, spec in comparators.items():
            if name in predictions or not name.replace('-','').replace('_','').isalnum(): raise ValueError(f'Invalid comparator: {name}')
            path = Path(spec['path'])
            if spec.get('sha256'): verify(path,spec['sha256'])
            rr=[];cc=[];vv=[]; seen=set(); unknown_pred=0
            for pid,t,v in table(path,3):
                if pid not in ix: raise ValueError(f'Comparator ID not in query cohort: {pid}')
                v=float(v)
                if not np.isfinite(v) or not 0<=v<=1: raise ValueError('Invalid comparator score')
                t=aliases.get(t,t)
                if t not in m.go.idx: unknown_pred+=1; continue
                key=(ix[pid],m.go.idx[t])
                if key in seen: raise ValueError(f'Duplicate comparator pair {pid} {t}')
                seen.add(key);rr.append(key[0]);cc.append(key[1]);vv.append(v)
            if spec.get('binary') and any(v!=1. for v in vv): raise ValueError(f'{name}: expected binary released scores')
            predictions[name]=sp.csr_matrix((np.array(vv,np.float32),(rr,cc)),shape=(len(rows),len(m.go.terms)))
            log(f'[comparator:{name}] rows={len(vv):,} unknown_GO={unknown_pred:,}')
        all_thresholds = {'neural':m.lock['thresholds']['bce-17'],'sharp':m.lock['thresholds']['sharp-vote'],'embedding':{a:.5 for a in ASPECTS},policy['winner']:policy['thresholds']}
        for name,spec in comparators.items(): all_thresholds[name]=spec['thresholds']
        report={}
        scopes=[('full',np.arange(len(rows))),('strict',keep)]
        if joint_keep is not None and not np.array_equal(joint_keep,keep): scopes.append(('joint_strict',joint_keep))
        for scope,index in scopes:
            index = np.asarray([i for i in index if rows[i]['labels']],dtype=int)
            if len(index)==0: continue
            r=[rows[i] for i in index]
            ev=m.evaluator(r)
            if any(not any(m.go.ns[m.go.idx[t]]==k for x in r for t in x['labels']) for k in range(3)):
                log(f'[evaluate:{scope}] insufficient scored namespaces; skipped'); continue
            target=dest/scope; target.mkdir(); (target/'predictions').mkdir()
            ev.truth.to_csv(target/'truth.tsv',sep='\t',header=False,index=False)
            result={}; ext={}
            for name,p in predictions.items():
                q=p[index]
                ev.export(target/'predictions'/f'{name}.tsv',q)
                result[name]=ev.score(q,all_thresholds[name]); ext[name]=native.extended_metrics(ev,q,all_thresholds[name])
            dump(target/'metrics.json',result); dump(target/'extended_metrics.json',ext)
            native.official(m.cfg,target)
            report[scope]={'proteins':len(r),'metrics':result,'extended':ext}
        identity = pd.read_csv(dest/'evidence/diamond/identity.tsv',sep='\t').set_index('protein_id')
        bins = {'no_hit':lambda x:x<0,'lt30':lambda x:0<=x<30,'30_50':lambda x:30<=x<50,'50_80':lambda x:50<=x<80,'ge80':lambda x:x>=80}
        strata={}
        for name,condition in bins.items():
            ix=np.array([i for i,r in enumerate(rows) if r['labels'] and condition(float(identity.loc[r['protein_id'],'best_identity_percent']))],dtype=int)
            group=[rows[i] for i in ix]
            counts={a:sum(any(m.go.ns[m.go.idx[t]]==k for t in r['labels']) for r in group) for k,a in enumerate(ASPECTS)}
            strata[name]={'n':len(group),'scored_by_aspect':counts}
            if len(group) and min(counts.values())>0:
                ev=m.evaluator(group)
                strata[name]['metrics']={n:ev.score(p[ix],all_thresholds[n]) for n,p in predictions.items()}
        dump(dest/'identity_strata.json',strata)
        dump(dest/'evaluation_summary.json',report)
        dump(dest/'status.json',{'status':'diagnostic_complete','winner':policy['winner'],'sota_established':False,'reason':'Previously accessed benchmark; temporal eligibility, native GOAlpha/BioReason-Pro 2 and untouched confirmation incomplete','unknown_truth_rows':unknown})
