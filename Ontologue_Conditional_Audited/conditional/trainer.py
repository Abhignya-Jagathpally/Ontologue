"""Exact full-vocabulary loss and held-out annotation metrics."""
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, Subset
from ontologue.io import log, digest, dump
from .data import collate
from .model import FunctionalPredictor, observed_bce, site_mass_loss
from .protocol import matched_text_permutation, grouped_folds


class Trainer:
    def __init__(self, dataset, term_features, counts, nref, cfg, device):
        self.data,self.term_features,self.counts,self.nref=dataset,term_features,counts,nref
        self.cfg,self.device=cfg,device
        self.namespace=torch.as_tensor(dataset.namespaces,device=device)
        self.shuffled=torch.as_tensor(matched_text_permutation(dataset.namespaces, counts, cfg['seed']),device=device)

    def new(self,seed):
        torch.manual_seed(seed)
        return FunctionalPredictor(self.data.features.shape[1],self.cfg['residue_dim'],self.term_features,self.counts,self.nref,self.cfg['rank'],self.cfg['adapter_rank']).to(self.device)

    def loader(self,ids,shuffle=False,seed=17):
        return DataLoader(Subset(self.data,list(map(int,ids))),batch_size=self.cfg['batch'],shuffle=shuffle,generator=torch.Generator().manual_seed(seed),collate_fn=collate,num_workers=0)

    def forward(self, model, batch, mode, attention=False):
        b={k:v.to(self.device) for k,v in batch.items()}; kw={k:b[k] for k in ('residue','residue_mask','bio','candidates','profile','position','neighbor') if k in b}
        logits,attn=model(b['protein'],b['scores'],b['hit_context'],**kw,mode=mode,shuffle=self.shuffled if mode=='shuffle-text' else None,candidate_chunk=self.cfg['candidate_chunk'],return_attention=attention)
        return logits,b,attn

    def fit(self,mode,ids,out,seed,tag=None):
        self.data.mode=mode; model=self.new(seed); optimizer=torch.optim.AdamW(model.parameters(),lr=self.cfg['lr'],weight_decay=.01)
        history=[]; log(f'[fit:{mode}] examples={len(ids)} parameters={sum(p.numel() for p in model.parameters()):,} seed={seed}')
        for epoch in range(self.cfg['epochs']):
            model.train(); total=0.; count=0; supervised_sites=0
            for step,batch in enumerate(self.loader(ids,True,seed+epoch)):
                optimizer.zero_grad(set_to_none=True); use_sites=mode=='full-sites'; logits,b,attn=self.forward(model,batch,mode,attention=use_sites)
                loss=observed_bce(logits,b['target'],self.namespace,b['observed'])
                if use_sites:
                    site_loss,n_site=site_mass_loss(attn,b['sites'],b['target'].gather(1,b['candidates'])>0)
                    loss=loss+self.cfg.get('site_weight',.001)*site_loss
                    supervised_sites+=n_site
                    if step%100==0: log(f'[sites] verified_term_sites={n_site} mass_loss={float(site_loss):.6f}')
                if not torch.isfinite(loss): raise ValueError('Nonfinite observed BCE')
                loss.backward(); grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); optimizer.step()
                n=int(b['observed'][:,self.namespace].sum()); total+=float(loss.detach())*n; count+=n
                if step%100==0: log(f'[fit:{mode}] epoch={epoch+1} batch={step+1} logits={tuple(logits.shape)} annotated_pairs={int(b["target"].sum())} loss={float(loss):.6f} grad={float(grad):.5g}')
            if count==0: raise ValueError('No observed annotation pairs in training')
            if mode=='full-sites' and supervised_sites==0: raise ValueError('No term-linked site targets reached the training candidates')
            history.append({'epoch':epoch+1,'objective_mean':total/count,'pairs':count,'supervised_site_pairs':supervised_sites}); log(f'[fit:{mode}] {history[-1]}')
        out=Path(out); out.mkdir(parents=True,exist_ok=True); name=tag or f'{mode}-{seed}'; ck=out/f'{name}.pt'; torch.save(model.state_dict(),ck)
        dump(out/f'{name}.json',{'sha256':digest(ck),'mode':mode,'seed':seed,'history':history})
        return model

    def predict(self, model, ids, mode, evaluate=True):
        return self.predict_ensemble([model], ids, mode, evaluate)

    def predict_ensemble(self, models, ids, mode, evaluate=True):
        """Average dense probabilities per batch BEFORE export truncation.
        Score the actual ensemble on the same observed pairs as the reference.
        No full-cohort dense matrix is retained."""
        if not models or not len(ids): raise ValueError('Empty ensemble or query cohort')
        self.data.mode=mode
        for model in models: model.eval()
        blocks=[]; loss_sum=0.; count=0; coverage=[]
        with torch.inference_mode():
            for batch in self.loader(ids):
                prob=None
                for model in models:
                    z,b,_=self.forward(model,batch,mode)
                    p=z.sigmoid().float()
                    prob=p if prob is None else prob+p
                prob=prob/len(models)
                if evaluate:
                    mask=b['observed'][:,self.namespace]; n=int(mask.sum())
                    if n:
                        q=prob[mask].double().clamp(1e-12,1-1e-12)
                        yy=b['target'][mask].double()
                        loss_sum+=float((-yy*q.log()-(1-yy)*torch.log1p(-q)).sum()); count+=n
                    if 'candidates' in b:
                        pos=b['target'].sum(1); selected=b['target'].gather(1,b['candidates']).sum(1)
                        coverage.extend((selected/pos.clamp(min=1))[pos>0].cpu().tolist())
                val,ix=prob.topk(min(self.cfg['export_top'],prob.shape[1]),dim=1); val=val.cpu().numpy(); ix=ix.cpu().numpy()
                r,c=np.nonzero(val>=self.cfg['export_min']); blocks.append(sp.csr_matrix((val[r,c],(r,ix[r,c])),shape=(len(val),prob.shape[1])))
        report={'observed_log_loss':loss_sum/count if count else None,'scored_pairs':count,'candidate_recall':float(np.mean(coverage)) if coverage else None,'ensemble_members':len(models)}
        return sp.vstack(blocks,format='csr'),report

    def load_ensemble(self, mode, out, seeds):
        import json
        models=[]
        for seed in seeds:
            ck=Path(out)/f'{mode}-{seed}.pt'; meta=json.loads(ck.with_suffix('.json').read_text())
            if digest(ck)!=meta['sha256'] or meta['mode']!=mode or meta['seed']!=seed: raise ValueError(f'Checkpoint integrity failed: {ck}')
            model=self.new(seed); model.load_state_dict(torch.load(ck,map_location=self.device,weights_only=True)); models.append(model)
        return models

    def crossfit_proposals(self, fit, cal, screen, out):
        """Only the cheap proposal head is refit. Locked DGPRO and retrieval
        are already out of sample for all development rows. Fit proposals use
        grouped OOF predictions; cal/screen use the all-fit proposal model."""
        fit,cal,screen=map(lambda x:np.asarray(x,dtype=int),(fit,cal,screen))
        n=len(self.data.rows); seed=self.cfg['seed']; out=Path(out)
        parts=[]; fold_records=[]
        for k,(train,held) in enumerate(grouped_folds(self.data.rows,fit,self.cfg.get('proposal_folds',3),seed)):
            tag=f'proposal-oof-{k}-{seed}'
            model=self.fit('global',train,out,seed,tag=tag)
            p,_=self.predict(model,held,'global',False); del model
            parts.append((held,p)); fold_records.append({'fold':k,'training_ids':[self.data.rows[i]['protein_id'] for i in train],'held_ids':[self.data.rows[i]['protein_id'] for i in held],'checkpoint_sha256':digest(out/f'{tag}.pt')})
        model=self.fit('global',fit,out,seed)
        held=np.concatenate([cal,screen]); p,_=self.predict(model,held,'global',False); del model
        parts.append((held,p)); order=np.concatenate([i for i,_ in parts]);
        if not np.array_equal(np.sort(order),np.arange(n)): raise ValueError('Proposal coverage mismatch')
        all_scores=sp.vstack([p for _,p in parts],format='csr')[np.argsort(order)]
        dump(out/'proposal_crossfit.json',{'scope':'OOF candidate generation for local training; all-fit global head for calibration, screening and future inference','folds':fold_records,'calibration_ids':[self.data.rows[i]['protein_id'] for i in cal],'screen_ids':[self.data.rows[i]['protein_id'] for i in screen]})
        log(f'[proposal crossfit] {len(fold_records)} folds, OOF rows={len(fit)}, out-of-sample rows={len(held)}')
        return all_scores
