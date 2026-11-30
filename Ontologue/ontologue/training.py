import numpy as np
import torch
from torch.nn import functional as F
from .util import log, write_json


def targets(rows,vocab):
    y=np.zeros((len(rows),len(vocab.terms)),dtype=bool)
    for i,p in enumerate(rows):
        y[i,vocab.labels(p.labels)]=True
    return y


def batches(n,size,rng=None):
    order=np.arange(n) if rng is None else rng.permutation(n)
    for start in range(0,n,size):
        yield order[start:start+size]


class SequenceTrainer:
    def __init__(self,model,store,vocab,config,device):
        self.model=model.to(device); self.store=store; self.vocab=vocab
        self.config=config; self.device=device
        self.aspect_masks=[torch.as_tensor(vocab.aspects==a,device=device) for a in sorted(set(vocab.aspects))]

    def batch(self,rows,index):
        return self.store.batch([rows[i] for i in index],self.device)

    def loss(self,logits,y,weights):
        cfg=self.config
        active=torch.zeros_like(y)
        for cols in self.aspect_masks:
            active[:,cols]=y[:,cols].any(1).float()[:,None]
        positive=F.softplus(-logits)*y*weights
        unknown=F.softplus(logits)*(1-y)*cfg['unknown_weight']
        # Normalization by effective weight prevents changes in label density from
        # silently changing the scale of the data loss.
        scale=((y*weights+(1-y)*cfg['unknown_weight'])*active).sum().clamp_min(1)
        data=((positive+unknown)*active).sum()/scale
        hierarchy=self.model.hierarchy_loss(logits)
        return data+cfg['hierarchy_weight']*hierarchy,data,hierarchy

    def fit(self,train,early,work,seed):
        cfg=self.config; y=targets(train,self.vocab); v=targets(early,self.vocab)
        weights=torch.tensor(np.clip(np.sqrt(len(train)/np.maximum(y.sum(0),1)),1,cfg['positive_weight_cap']),dtype=torch.float32,device=self.device)
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        rng=np.random.default_rng(seed); history=[]; best=float('inf'); stale=0
        log(f'[sequence] before train={len(train):,}, early={len(early):,}, parameters={sum(p.numel() for p in self.model.parameters()):,}')
        for epoch in range(cfg['epochs']):
            self.model.train(); total=np.zeros(3)
            for step,idx in enumerate(batches(len(train),cfg['batch_size'],rng),1):
                x,mask=self.batch(train,idx); label=torch.as_tensor(y[idx],dtype=torch.float32,device=self.device)
                optimizer.zero_grad(set_to_none=True)
                loss,data,hier=self.loss(self.model(x,mask),label,weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite sequence loss')
                loss.backward(); grad=torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True); optimizer.step()
                total+=np.array([loss.item(),data.item(),hier.item()])*len(idx)
                if step==1 or step%cfg['log_every']==0:
                    log(f'[sequence] epoch={epoch+1} step={step} x={tuple(x.shape)} positives={int(label.sum())} loss={loss.item():.5f} hierarchy={hier.item():.5f} grad={grad.item():.4f}')
            self.model.eval(); validation=0.
            with torch.no_grad():
                for idx in batches(len(early),cfg['batch_size']):
                    x,mask=self.batch(early,idx); label=torch.as_tensor(v[idx],dtype=torch.float32,device=self.device)
                    validation+=self.loss(self.model(x,mask),label,weights)[0].item()*len(idx)
            row=dict(epoch=epoch+1,train_loss=float(total[0]/len(train)),data_loss=float(total[1]/len(train)),hierarchy_loss=float(total[2]/len(train)),validation_loss=validation/len(early))
            history.append(row); log(f'[sequence] after {row}')
            if row['validation_loss']<best:
                best=row['validation_loss']; stale=0; torch.save(self.model.state_dict(),work/'sequence.pt')
            else:
                stale+=1
                if stale>=cfg['patience']:
                    break
        self.model.load_state_dict(torch.load(work/'sequence.pt',map_location=self.device,weights_only=True))
        write_json(work/'history.json',history)

    @torch.no_grad()
    def predict(self,rows,name):
        self.model.eval(); out=np.empty((len(rows),len(self.vocab.terms)),np.float32)
        log(f'[sequence:{name}] before proteins={len(rows):,}')
        for step,idx in enumerate(batches(len(rows),self.config['batch_size']),1):
            x,mask=self.batch(rows,idx); out[idx]=self.model(x,mask).sigmoid().cpu().numpy()
            if step==1 or step%self.config['log_every']==0:
                log(f'[sequence:{name}] batch={step}, rows={idx[-1]+1:,}/{len(rows):,}')
        closed=self.vocab.propagate(out)
        log(f'[sequence:{name}] after shape={out.shape}, raw_violations={self.vocab.violations(out)}, closed={self.vocab.violations(closed)}')
        return closed
