"""Train matched native DGPRO and semantic classifiers, then freeze all weights."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
import competitive_stage as native
from ontologue.io import digest, dump, log, ROOTS, Ontology
from ontologue_final.pipeline import LockedModel
from .semantic import SemanticHead, term_features

ASPECTS=native.ASPECTS


class Predictor(LockedModel):
    def __init__(self,cfg,cohort,cache,device):
        self.cfg=cfg; self.cohort=cohort; self.cache=cache; self.device=device; self.spec=cache.spec
        self.scorer=native.native_scorer(cfg['pfa_repo']); self.pu=native.native_pu(cfg['pu_repo'])
        self.go=self.scorer[0](cohort.ontology,cfg['ia']); self.refs=cohort.rows['train']
        self.counts=np.zeros(len(self.go.terms),dtype=np.int64)
        for t,n in Counter(t for r in self.refs for t in r['labels']).items(): self.counts[self.go.idx[t]]=n
        self.ref_labels=native.label_matrix(self.refs,self.go.terms); self.ref_features=cache.load('train')

    def make(self,rec,folder):
        torch.manual_seed(rec['seed'])
        if rec['method']=='dgpro':
            return native.build_head(self.pu,rec['terms'],rec['counts'],rec['dim'],self.cfg,self.device,rec['seed'])
        path=folder/rec['semantic_features']
        if digest(path)!=rec['semantic_sha256']: raise ValueError('Semantic feature mismatch')
        features=np.load(path,allow_pickle=False)
        return SemanticHead(rec['dim'],features,rec['counts'],rec['annotated'],self.cfg['semantic_rank'],self.cfg['semantic_shrink']).to(self.device)

    def fit_models(self,out):
        out.mkdir(parents=True,exist_ok=False); x=self.ref_features; xv=self.cache.load('validation')
        train=self.refs; val=self.cohort.rows['validation']; histories={}; records={}; onto=Ontology(self.cohort.ontology)
        for k,asp in enumerate(ASPECTS):
            counts=Counter(t for r in train for t in r['labels'] if self.go.ns[self.go.idx[t]]==k and t not in ROOTS)
            terms=sorted(t for t,n in counts.items() if n>=self.cfg['min_count']); y=native.label_matrix(train,terms); yv=native.label_matrix(val,terms)
            tr=np.flatnonzero(y.getnnz(axis=1)); va=np.flatnonzero(yv.getnnz(axis=1))
            if not len(tr) or not len(va): raise ValueError(f'Empty aspect {asp}')
            log(f'[fit:{asp}] train={len(tr):,} val={len(va):,} terms={len(terms):,} label_pairs={y.nnz:,}')
            for method in self.cfg['methods']:
                if method not in ('dgpro','semantic','semantic-shuffled'): raise ValueError(method)
                for seed in self.cfg['seeds']:
                    name=f'{asp}-{method}-{seed}'
                    rec={'method':method,'seed':seed,'terms':terms,'counts':[counts[t] for t in terms],'dim':x.shape[1],'annotated':len(tr)}
                    if method!='dgpro':
                        path=out/f'{name}.npy'; features=term_features(self.cohort.ontology,terms,onto,self.cfg['semantic_width'],seed,method.endswith('shuffled')); np.save(path,features)
                        rec.update(semantic_features=path.name,semantic_sha256=digest(path))
                    model=self.make(rec,out); opt=torch.optim.AdamW(model.parameters(),lr=self.cfg['lr'],weight_decay=.01)
                    log(f'[fit:{name}] trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
                    rng=np.random.default_rng(seed); history=[]
                    for ep in range(self.cfg['epochs']):
                        model.train(); total=0.; n=0; order=rng.permutation(tr)
                        for start in range(0,len(order),self.cfg['batch']):
                            ids=order[start:start+self.cfg['batch']]; xb=torch.as_tensor(np.array(x[ids]),device=self.device); yy=torch.as_tensor(y[ids].toarray(),device=self.device)
                            opt.zero_grad(set_to_none=True); logits=model.logits(xb); loss=F.binary_cross_entropy_with_logits(logits,yy)
                            if not torch.isfinite(loss): raise ValueError('Nonfinite BCE')
                            loss.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step(); total+=float(loss.detach())*len(ids); n+=len(ids)
                            if start==0 or (start//self.cfg['batch'])%200==0: log(f'[fit:{name}] epoch={ep+1} batch={start//self.cfg["batch"]+1} x={tuple(xb.shape)} logits={tuple(logits.shape)} positives={int(yy.sum())} loss={float(loss):.6f} grad={float(norm):.4g}')
                        model.eval(); v=0.; nv=0
                        with torch.inference_mode():
                            for start in range(0,len(va),self.cfg['batch']):
                                ids=va[start:start+self.cfg['batch']]; yy=torch.as_tensor(yv[ids].toarray(),device=self.device); z=model.logits(torch.as_tensor(np.array(xv[ids]),device=self.device)); v+=float(F.binary_cross_entropy_with_logits(z,yy))*len(ids); nv+=len(ids)
                        history.append({'epoch':ep+1,'train_bce':total/n,'validation_bce':v/nv}); log(f'[fit:{name}] {history[-1]}')
                    ck=out/f'{name}.pt'; torch.save(model.state_dict(),ck); rec.update(checkpoint=ck.name,sha256=digest(ck)); records[name]=rec; histories[name]=history
                    del model,opt
        dump(out/'history.json',histories); dump(out/'model_lock.json',{'records':records,'prepared':self.cohort.sha,'feature_identity':self.cache.identity,'config':self.cfg,'feature_metadata':{k:digest(self.cache.root/f'{k}.json') for k in ('train','validation')},'source_sha256':digest(__file__)})
        return records

    def load_records(self,out):
        import json
        lock=json.loads((out/'model_lock.json').read_text())
        if lock['prepared']!=self.cohort.sha or lock['feature_identity']!=self.cache.identity or lock['config']!=self.cfg or lock['source_sha256']!=digest(__file__): raise ValueError('Model lock mismatch')
        for part, expected in lock['feature_metadata'].items():
            if digest(self.cache.root/f'{part}.json')!=expected: raise ValueError('Feature manifest changed after fit')
        return lock['records']

    def predict_models(self,rows,features,folder,records):
        ev=self.evaluator(rows); by={}
        for method in self.cfg['methods']:
            p=sp.csr_matrix((len(rows),len(self.go.terms)),dtype=np.float32)
            for seed in self.cfg['seeds']:
                for asp in ASPECTS:
                    rec=records[f'{asp}-{method}-{seed}']; ck=folder/rec['checkpoint']
                    if digest(ck)!=rec['sha256']: raise ValueError('Checkpoint mismatch')
                    model=self.make(rec,folder); model.load_state_dict(torch.load(ck,map_location=self.device,weights_only=True)); local=native.sparse_scores(model,features,self.device,self.cfg['batch'],1500,.01); p+=ev.lift(local,rec['terms'])/len(self.cfg['seeds']); del model
            by[method]=p.tocsr(); log(f'[predict:{method}] shape={p.shape} nonzero={p.nnz:,}')
        return by

    def all_predictions(self,rows,features,folder,records,work):
        work.mkdir(parents=True,exist_ok=False)
        p=self.predict_models(rows,features,folder,records)
        p['sharp']=self.sharp(rows,work/'diamond'); p['embedding']=self.embedding(rows,features)
        # Fixed, predeclared controls, not a new learned router.
        p['dgpro-max']=p['dgpro'].maximum(p['sharp']).tocsr()
        p['semantic-max']=p['semantic'].maximum(p['sharp']).tocsr()
        p['max-all']=p['dgpro-max'].maximum(p['embedding']).tocsr()
        return p
