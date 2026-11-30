"""Development-only, matched-budget experiments; never read historical test for fitting."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, matthews_corrcoef

from .data import jsonlines
from .io import Ontology, digest, dump, log
from .model import ProteinEncoder, FunctionModel
from .retrieval import SharpTransfer
from .sampling import observed_bce_sample, initialize_prior


def batches(rows, token_budget, max_batch):
    batch=[]; longest=0
    for row in rows:
        n=len(row['sequence'])+2
        if n>token_budget: raise ValueError('Single protein exceeds token budget')
        if batch and (max(longest,n)*(len(batch)+1)>token_budget or len(batch)>=max_batch):
            yield batch; batch=[]; longest=0
        batch.append(row); longest=max(longest,n)
    if batch: yield batch


class Pilot:
    def __init__(self,cfg,prepared):
        self.cfg=cfg; self.path=Path(prepared)
        self.manifest=json.loads((self.path/'manifest.json').read_text())
        for p,sha in self.manifest['outputs'].items():
            if digest(self.path/p)!=sha: raise ValueError(f'Prepared data changed: {p}')
        if digest(self.manifest['config']['ontology'])!=self.manifest['inputs']['ontology']: raise ValueError('Ontology changed after preparation')
        quality=json.loads((self.path/'quality.json').read_text())
        for channel,minimum in self.manifest['config'].get('minimum_evidence_train',{}).items():
            if quality['evidence_by_partition'].get('train',{}).get(channel,0)<minimum:
                raise ValueError(f'Prepared data failed evidence coverage gate: {channel}')
        self.go=Ontology(self.manifest['config']['ontology'])
        torch.set_num_threads(cfg['threads'])
        self.rows={}
        for part in ('train','validation','audit'):
            all_rows=list(jsonlines(self.path/f'{part}.jsonl'))
            eligible=[r for r in all_rows if len(r['sequence'])<=cfg['max_residues'] and r['labels']]
            # Deterministic sampling; independent of model and validation results.
            random.Random(cfg['sample_seed']).shuffle(eligible)
            cap=cfg['max_rows'].get(part)
            self.rows[part]=eligible[:cap] if cap else eligible
            log(f'[pilot:{part}] input={len(all_rows):,} eligible={len(eligible):,} selected={len(self.rows[part]):,} excluded_length_or_empty={len(all_rows)-len(eligible):,}')
            if not self.rows[part]: raise ValueError(f'No eligible records: {part}')
        counts=Counter(t for r in self.rows['train'] for t in r['labels'])
        self.terms=sorted(t for t,n in counts.items() if n>=cfg['min_term_count'])
        if not self.terms: raise ValueError('Empty train vocabulary')
        self.index={t:i for i,t in enumerate(self.terms)}
        self.freq=np.array([counts[t]/len(self.rows['train']) for t in self.terms],np.float32)
        self.aspects=np.array([self.go.aspect[t] for t in self.terms])
        self.edges=[(self.index[t],self.index[p]) for t in self.terms for p in self.go.parents[t] if p in self.index]
        self.device=torch.device(cfg['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        log(f'[vocab] training-only terms={len(self.terms):,} edges={len(self.edges):,}; device={self.device}')

    @staticmethod
    def supervised(row,channel):
        if channel not in row['evidence']: return False
        v=row['evidence'][channel]['payload']
        if channel=='structure': return bool(v['residue_distance_matrix'])
        if channel=='conservation': return any(x is not None for x in v['residue_conservation_scores'])
        return bool(v['active_site_positions'] or v['ligand_binding_residues'])

    def loss(self,model,rows,rng,aux_weights,shuffle):
        positives=[{self.index[t] for t in r['labels'] if t in self.index} for r in rows]
        forced=set().union(*positives)
        corrected=self.cfg.get('loss_mode')=='importance_corrected'
        if corrected:
            chosen, inclusion=observed_bce_sample(forced,len(self.terms),self.cfg['unknown_terms_per_batch'],rng)
        else:
            chosen=set(forced)
            chosen.update(rng.sample(range(len(self.terms)),min(len(self.terms),self.cfg['unknown_terms_per_batch'])))
        ids=torch.tensor(sorted(chosen),device=self.device); columns=ids.tolist()
        h,mask=model.encode([r['sequence'] for r in rows],self.device)
        # Mask completely unannotated namespaces; unknown pairs are downweighted, not verified negatives.
        y=torch.tensor([[float(t in pos) for t in columns] for pos in positives],device=self.device)
        present=[{self.go.aspect[t] for t in r['labels']} for r in rows]
        w=torch.tensor([[1. if t in pos else self.cfg['unknown_weight'] if self.aspects[t] in a else 0. for t in columns] for pos,a in zip(positives,present)],device=self.device)
        chunks=[]
        for j in range(0,len(columns),self.cfg['term_chunk']):
            chunks.append(model.score(h,mask,ids[j:j+self.cfg['term_chunk']]))
        z=torch.cat(chunks,dim=1)
        if corrected:
            # Horvitz–Thompson estimator of a fixed full-vocabulary weighted BCE.
            aspect_counts=Counter(self.aspects)
            denominator=sum(len(pos)+self.cfg['unknown_weight']*(sum(aspect_counts[a] for a in aspects)-len(pos)) for pos,aspects in zip(positives,present))
            inverse=torch.tensor([1/inclusion[t] for t in columns],device=self.device,dtype=z.dtype)
            go=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*w*inverse).sum()/max(denominator,1.)
        else:
            go=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*w).sum()/w.sum().clamp_min(1)
        mapping={t:i for i,t in enumerate(columns)}; pairs=[(mapping[c],mapping[p]) for c,p in self.edges if c in mapping and p in mapping]
        hier=(z[:,[c for c,p in pairs]].sigmoid()-z[:,[p for c,p in pairs]].sigmoid()).relu().square().mean() if pairs else z.sum()*0
        aux=model.auxiliary(h,rows,shuffle) if any(aux_weights.values()) else {k:z.sum()*0 for k in aux_weights}
        total=go+self.cfg['hierarchy_weight']*hier+sum(aux_weights[k]*aux[k] for k in aux_weights)
        return total,{'go':float(go.detach()),'hierarchy':float(hier.detach()),**{k:float(v.detach()) for k,v in aux.items()}}

    @torch.inference_mode()
    def predict(self,model,rows):
        model.eval(); out=[]
        for batch in batches(rows,self.cfg['token_budget'],self.cfg['max_batch']):
            h,mask=model.encode([r['sequence'] for r in batch],self.device)
            chunks=[model.score(h,mask,torch.arange(j,min(j+self.cfg['term_chunk'],len(self.terms)),device=self.device)).sigmoid().cpu().numpy() for j in range(0,len(self.terms),self.cfg['term_chunk'])]
            out.append(np.concatenate(chunks,axis=1))
        return np.concatenate(out)

    def metrics(self,scores,rows,output,method):
        # Common full-GO truth, no removal of out-of-vocabulary positives. Official CAFA is separate.
        truth=[set(r['labels']) for r in rows]; pred=[self.go.close(dict(zip(self.terms,row.tolist()))) for row in scores]
        result={}
        ia=self.ia
        for a in sorted(set(self.go.aspect.values())):
            inds=[i for i,y in enumerate(truth) if any(self.go.aspect[t]==a for t in y)]
            if not inds: continue
            ys=[{t for t in truth[i] if self.go.aspect[t]==a} for i in inds]
            ps=[{t:v for t,v in pred[i].items() if self.go.aspect[t]==a} for i in inds]
            def curve(weight):
                values=[]; semantic=[]
                for tau in np.arange(.01,1,.01):
                    pp=[]; rr=[]; ru=[]; mi=[]
                    for y,p in zip(ys,ps):
                        s={t for t,v in p.items() if v>=tau}; sw=sum(weight(t) for t in s); yw=sum(weight(t) for t in y); tw=sum(weight(t) for t in s&y)
                        if sw: pp.append(tw/sw)
                        rr.append(tw/yw if yw else 0.)
                        ru.append(sum(weight(t) for t in y-s)); mi.append(sum(weight(t) for t in s-y))
                    p=float(np.mean(pp)) if pp else 0.; r=float(np.mean(rr)); values.append(2*p*r/(p+r) if p+r else 0.)
                    semantic.append(float(np.hypot(np.mean(ru),np.mean(mi))))
                return float(max(values)),float(min(semantic)),float((np.argmax(values)+1)/100)
            wf,sm,tau=curve(lambda t:ia.get(t,0.)); uf,_,_=curve(lambda t:1.)
            cols=[j for j,t in enumerate(self.terms) if self.go.aspect[t]==a]
            yy=np.array([[self.terms[j] in truth[i] for j in cols] for i in inds],bool)
            zz=np.array([[pred[i].get(self.terms[j],0.) for j in cols] for i in inds]); aps=[]; aucs=[]
            for y,z in zip(yy.T,zz.T):
                if y.any(): aps.append(average_precision_score(y,z))
                if y.any() and not y.all(): aucs.append(roc_auc_score(y,z))
            result[a]={'n':len(inds),'internal_ia_fmax':wf,'internal_fmax':uf,'internal_smin':sm,'oracle_threshold_descriptive':tau,'macro_aupr_in_vocab':float(np.mean(aps)) if aps else None,'macro_auc_in_vocab':float(np.mean(aucs)) if aucs else None,'observed_label_accuracy_at_0.5':float(np.mean(yy==(zz>=.5))) if yy.size else None,'mcc_at_0.5':float(matthews_corrcoef(yy.ravel(),(zz>=.5).ravel())) if yy.size else None,'truth_pairs_outside_vocab':sum(len(y-set(self.terms)) for y in ys)}
        with open(output/(method+'.tsv'),'w') as f:
            for r,p in zip(rows,pred):
                for t,v in sorted(p.items()):
                    if v>=.01: f.write(f'{r["protein_id"]}\t{t}\t{v:.8f}\n')
        return result

    def load_ia(self):
        self.ia={}
        for line in Path(self.cfg['ia']).read_text().splitlines():
            if line.strip():
                t,v=line.split(); self.ia[t]=float(v)
        if not self.ia or any(not np.isfinite(v) or v<0 for v in self.ia.values()): raise ValueError('Invalid IA file')
        if self.cfg.get('mode')!='fixture' and digest(self.cfg['ia'])!=self.cfg['ia_sha256']: raise ValueError('IA digest mismatch')

    def run(self,out):
        out.mkdir(parents=True,exist_ok=False)
        self.load_ia()
        for part in ('validation',):
            # Audit truth is not exported before the locked confirmation step.
            with open(out/f'{part}.truth.tsv','w') as f:
                for r in self.rows[part]:
                    for t in r['labels']: f.write(f'{r["protein_id"]}\t{t}\n')
        dump(out/'selection.json',{k:[r['protein_id'] for r in v] for k,v in self.rows.items()})
        dump(out/'vocabulary.json',self.terms)
        scores=np.broadcast_to(self.freq,(len(self.rows['validation']),len(self.terms)))
        results={'frequency':self.metrics(scores,self.rows['validation'],out,'frequency')}
        if self.cfg.get('sharp_retrieval',True):
            if self.cfg['min_term_count']!=1: raise ValueError('Sharp transfer must keep full training vocabulary')
            transfer=SharpTransfer(self.rows['train'],self.go,self.terms)
            hits=self.cfg.get('fixture_hits')
            if hits and self.cfg.get('mode')!='fixture': raise ValueError('Fixture hits forbidden in real runs')
            p=transfer.vote(self.rows['validation'],hits) if hits else transfer.search(self.rows['validation'],out/'diamond',self.cfg['threads'])
            results['HiGO-R2-sharp-vote']=self.metrics(p,self.rows['validation'],out,'HiGO-R2-sharp-vote')
        for exp in self.cfg['experiments']:
            for seed in self.cfg['seeds']:
                rng=random.Random(seed); torch.manual_seed(seed); np.random.seed(seed)
                if self.device.type=='cuda': torch.cuda.manual_seed_all(seed)
                model=FunctionModel(ProteinEncoder(exp['encoder']),len(self.terms),{**self.cfg,**exp}).to(self.device)
                if self.cfg.get('prior_init',False): initialize_prior(model,self.freq)
                name=f'{exp["name"]}-{seed}'; log(f'[model:{name}] parameters={sum(p.numel() for p in model.parameters()):,} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
                opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=self.cfg['lr'],weight_decay=.01)
                weights=exp.get('aux_weights',{'structure':0.,'conservation':0.,'sites':0.}); history=[]; best=float('inf')
                if any(weights.values()):
                    for channel,value in weights.items():
                        if value and not any(self.supervised(r,channel) for r in self.rows['train']): raise ValueError(f'Enabled auxiliary channel lacks pilot training coverage: {channel}')
                for epoch in range(self.cfg['epochs']):
                    model.train(); rows=list(self.rows['train']); rng.shuffle(rows); total=0.; n=0
                    for batch in batches(rows,self.cfg['token_budget'],self.cfg['max_batch']):
                        opt.zero_grad(set_to_none=True); loss,parts=self.loss(model,batch,rng,weights,exp.get('shuffle_evidence',False))
                        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                        loss.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                        total+=float(loss.detach()); n+=1
                        if n==1 or n%self.cfg['log_every']==0: log(f'[{name}] epoch={epoch+1} batch={n} lengths={[len(r["sequence"]) for r in batch]} loss={float(loss.detach()):.6f} grad={float(norm):.4f} components={parts}')
                    model.eval(); vals=[]
                    with torch.no_grad():
                        for b in batches(self.rows['validation'],self.cfg['token_budget'],self.cfg['max_batch']):
                            # Identical GO-only validation objective across auxiliary ablations.
                            v,_=self.loss(model,b,random.Random(seed),dict.fromkeys(weights,0.),False); vals.append(float(v))
                    value=float(np.mean(vals)); history.append({'epoch':epoch+1,'train_loss':total/n,'validation_go_loss':value}); log(f'[{name}] {history[-1]}')
                    if value<best:
                        best=value; torch.save({k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad},out/f'{name}.pt')
                weights_saved=torch.load(out/f'{name}.pt',map_location=self.device,weights_only=True)
                if set(weights_saved)!={k for k,v in model.named_parameters() if v.requires_grad}: raise ValueError('Trainable checkpoint mismatch')
                model.load_state_dict(weights_saved,strict=False); dump(out/f'{name}.history.json',history)
                pred=self.predict(model,self.rows['validation']); results[name]=self.metrics(pred,self.rows['validation'],out,name)
                dump(out/'metrics.json',results)
                if exp['readout']=='local':
                    r=self.rows['validation'][0]; ids=torch.tensor([self.index[t] for t in r['labels'] if t in self.index][:3],device=self.device)
                    if len(ids):
                        with torch.inference_mode():
                            h,m=model.encode([r['sequence']],self.device); z,att=model.score(h,m,ids,True)
                        dump(out/f'{name}.attention.json',{'protein_id':r['protein_id'],'interpretation':'Readout weights, not causal evidence','terms':{self.terms[t]:att[0,:len(r['sequence']),j].cpu().tolist() for j,t in enumerate(ids.tolist())}})
        dump(out/'metrics.json',results)
        dump(out/'pilot_lock.json',{'configuration':self.cfg,'prepared_manifest_sha256':digest(self.path/'manifest.json'),'files':{p.name:digest(p) for p in out.iterdir() if p.is_file()},'source':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}})
        dump(out/'status.json',{'scope':'validation-only pilot','sota_claim_allowed':False,'historical_test_opened_by_training':False,'limitations':['Internal metrics not official CAFA; AUPR/AUC/accuracy/MCC limited to vocabulary.','Frequency baseline is not native TRIV-3; sharp-vote is a matched formula reimplementation, not full native HiGO-R2.','Long proteins excluded explicitly from pilot.','Auxiliary supervision only; no query annotations as inputs.','Audit and external evaluation require a separately locked selection.']})
        log('[pilot] completed; no SOTA claim')
