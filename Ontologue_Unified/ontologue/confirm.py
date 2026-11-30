"""One locked audit of a validation-selected model, with paired group bootstrap."""
import json
from pathlib import Path
import numpy as np
import torch
from .io import digest, dump, log
from .model import FunctionModel, ProteinEncoder
from .pilot import Pilot
from .retrieval import SharpTransfer


class Confirmation:
    def __init__(self,cfg,prepared,pilot_dir,method):
        self.pilot=Pilot(cfg,prepared); self.pilot.load_ia(); self.path=Path(pilot_dir); self.method=method
        lock=json.loads((self.path/'pilot_lock.json').read_text())
        if lock['configuration']!=cfg or lock['prepared_manifest_sha256']!=digest(Path(prepared)/'manifest.json'):
            raise ValueError('Configuration or prepared data changed')
        for name,sha in lock['files'].items():
            if digest(self.path/name)!=sha: raise ValueError(f'Changed pilot artifact: {name}')
        for name,sha in lock['source'].items():
            if digest(Path(__file__).parent/name)!=sha: raise ValueError(f'Changed model source: {name}')
        if not (self.path/f'{method}.pt').is_file(): raise ValueError('Select an actual fitted model by its experiment-seed name')
        self.exp=next((e for e in cfg['experiments'] if any(method==f'{e["name"]}-{s}' for s in cfg['seeds'])),None)
        if self.exp is None: raise ValueError('Unknown model')
        self.validation=json.loads((self.path/'metrics.json').read_text())
        self.cfg=cfg

    def curves(self,score,rows,thresholds):
        p=self.pilot; result={}
        for a,tau in thresholds.items():
            numbers=[]; groups=[]
            for r,s in zip(rows,score):
                truth={t for t in r['labels'] if p.go.aspect[t]==a}
                if not truth: continue
                pred={t for t,v in p.go.close(dict(zip(p.terms,s.tolist()))).items() if p.go.aspect[t]==a and v>=tau}
                w=lambda terms:sum(p.ia.get(t,0.) for t in terms)
                den=w(pred); total=w(truth); shared=w(pred&truth)
                if total<=0: continue
                numbers.append([shared/den if den else 0.,float(den>0),shared/total]); groups.append(r['group'])
            if not numbers: continue
            result[a]=(np.asarray(numbers),np.asarray(groups))
        return result

    @staticmethod
    def f(x):
        precision=x[:,0].sum()/max(x[:,1].sum(),1); recall=x[:,2].mean()
        return float(2*precision*recall/(precision+recall)) if precision+recall else 0.

    def run(self,out):
        p=self.pilot; out.mkdir(parents=True,exist_ok=False)
        model=FunctionModel(ProteinEncoder(self.exp['encoder']),len(p.terms),{**self.cfg,**self.exp}).to(p.device)
        ck=torch.load(self.path/f'{self.method}.pt',map_location=p.device,weights_only=True)
        if set(ck)!={k for k,v in model.named_parameters() if v.requires_grad}: raise ValueError('Checkpoint schema mismatch')
        model.load_state_dict(ck,strict=False)
        rows=p.rows['audit']; score=p.predict(model,rows)
        transfer=SharpTransfer(p.rows['train'],p.go,p.terms)
        if self.cfg.get('mode')=='fixture':
            ref=transfer.vote(rows,self.cfg['fixture_audit_hits'])
        else:
            ref=transfer.search(rows,out/'diamond',self.cfg['threads'])
        freq=np.broadcast_to(p.freq,score.shape)
        methods={self.method:score,'HiGO-R2-sharp-vote':ref,'frequency':freq}
        metrics={}; fixed={}
        for name,values in methods.items():
            metrics[name]=p.metrics(values,rows,out,name)
            thresholds={a:r['oracle_threshold_descriptive'] for a,r in self.validation[name].items()}
            fixed[name]=self.curves(values,rows,thresholds)
        paired={}; rng=np.random.default_rng(17)
        for name in ('HiGO-R2-sharp-vote','frequency'):
            paired[name]={}
            for a,(x,g) in fixed[self.method].items():
                if a not in fixed[name]: continue
                y,g2=fixed[name][a]
                if not np.array_equal(g,g2): raise ValueError('Audit group mismatch')
                unique=np.unique(g); blocks={k:np.flatnonzero(g==k) for k in unique}
                delta=self.f(x)-self.f(y); samples=[]
                for _ in range(1000):
                    idx=np.concatenate([blocks[k] for k in rng.choice(unique,len(unique),replace=True)])
                    samples.append(self.f(x[idx])-self.f(y[idx]))
                paired[name][a]={'delta_fixed_f':delta,'ci95':np.quantile(samples,[.025,.975]).tolist(),'groups':len(unique),'model_fixed_f':self.f(x),'baseline_fixed_f':self.f(y)}
        dump(out/'metrics.json',metrics); dump(out/'paired_fixed_f.json',paired)
        with open(out/'truth.tsv','w') as f:
            for r in rows:
                for t in r['labels']: f.write(f'{r["protein_id"]}\t{t}\n')
        dump(out/'status.json',{'scope':'internal audit, not published SOTA','model':self.method,'pilot_lock_sha256':digest(self.path/'pilot_lock.json'),'sota_claim_allowed':False,'bootstrap':'exploratory, multiplicity-unadjusted; group assignment is heuristic'})
        log(f'[confirm] paired results={paired}; no SOTA claim')
