import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .util import log


def batches(proteins, size, shuffle=False):
    return DataLoader(proteins,batch_size=size,shuffle=shuffle,collate_fn=list,num_workers=0)


def targets(proteins, vocab, device='cpu'):
    out = torch.zeros((len(proteins),len(vocab.terms)),device=device)
    for i,p in enumerate(proteins):
        out[i,vocab.labels(p.labels)] = 1
    return out


class Trainer:
    def __init__(self, model, vocab, config, device):
        self.model, self.vocab, self.config, self.device = model.to(device), vocab, config, device

    def loss(self, logits, labels, positive_weight):
        # Missing annotations are weak negatives, not verified negatives.
        positive = F.softplus(-logits)*labels*positive_weight
        unknown = F.softplus(logits)*(1-labels)*self.config['unknown_weight']
        return (positive+unknown).mean()

    def fit(self, train, validation, checkpoint):
        cfg = self.config
        counts = np.zeros(len(self.vocab.terms),np.float32)
        for p in train:
            counts[self.vocab.labels(p.labels)] += 1
        pw = torch.tensor(np.clip(np.sqrt(len(train)/np.maximum(counts,1)),1,cfg['positive_weight_cap']),device=self.device)
        optimizer = torch.optim.AdamW((p for p in self.model.parameters() if p.requires_grad),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        best, history = float('inf'), []
        log(f'[train] before train={len(train):,}, validation={len(validation):,}, labels={len(counts):,}, epochs={cfg["epochs"]}')
        for epoch in range(cfg['epochs']):
            self.model.train()
            total = 0.
            for step,batch in enumerate(batches(train,cfg['batch_size'],True),1):
                logits = self.model([p.sequence for p in batch])
                y = targets(batch,self.vocab,self.device)
                loss = self.loss(logits,y,pw)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()*len(batch)
                if step==1 or step%cfg['log_every']==0:
                    log(f'[train] epoch={epoch+1} step={step} logits={tuple(logits.shape)} positives={int(y.sum())} loss={loss.item():.5f} grad={float(norm):.4f}')
            self.model.eval()
            val_loss = 0.
            with torch.no_grad():
                for batch in batches(validation,cfg['batch_size']):
                    val_loss += self.loss(self.model([p.sequence for p in batch]),targets(batch,self.vocab,self.device),pw).item()*len(batch)
            row = {'epoch':epoch+1,'train_loss':total/len(train),'validation_loss':val_loss/len(validation)}
            history.append(row)
            log(f'[train] after epoch {row}')
            if row['validation_loss'] < best:
                best = row['validation_loss']
                torch.save(self.model.state_dict(),checkpoint)
        self.model.load_state_dict(torch.load(checkpoint,map_location=self.device,weights_only=True))
        return history

    @torch.no_grad()
    def predict(self, proteins):
        self.model.eval()
        scores = np.empty((len(proteins),len(self.vocab.terms)),np.float32)
        offset = 0
        log(f'[predict] before rows={len(proteins):,}')
        for step,batch in enumerate(batches(proteins,self.config['batch_size']),1):
            scores[offset:offset+len(batch)] = self.model([p.sequence for p in batch]).sigmoid().cpu().numpy()
            offset += len(batch)
            if step == 1 or step%self.config['log_every']==0:
                log(f'[predict] batch={step}, rows={offset:,}/{len(proteins):,}')
        result = self.vocab.propagate(scores)
        log(f'[predict] after shape={result.shape}, raw violations={self.vocab.violations(scores)}, final violations={self.vocab.violations(result)}')
        return result
