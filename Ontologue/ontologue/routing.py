import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .training import batches
from .util import log


class EvidenceRouter(nn.Module):
    """Term-level convex mixture; reliability is estimated, not presumed from identity."""
    def __init__(self,vocab,frequency,config):
        super().__init__()
        self.config=config
        self.granularity=config.get('granularity','term')
        if self.granularity not in ('term','protein_aspect'):
            raise ValueError('Invalid routing granularity')
        self.aspects=sorted(set(vocab.aspects)); index={a:i for i,a in enumerate(self.aspects)}
        self.register_buffer('aspect',torch.tensor([index[a] for a in vocab.aspects]))
        depth=np.zeros(len(vocab.terms),np.float32)
        for child,parent in reversed(vocab.edges):
            depth[child]=max(depth[child],depth[parent]+1)
        self.register_buffer('term_features',torch.tensor(np.stack([np.log1p(100*frequency)/np.log(101),depth/max(depth.max(),1)],-1),dtype=torch.float32))
        self.feature_names=('identity','qcov','scov','log_hits','effective_hits','top_weight','log_bits',
                            'homology_score','sequence_score','disagreement','abs_disagreement','frequency','depth')
        self.weight=nn.Parameter(torch.zeros(len(self.aspects),len(self.feature_names)))
        self.bias=nn.Parameter(torch.zeros(len(self.aspects)))

    def forward(self,r,q,summary):
        e=summary[:,self.aspect,:]
        delta=q-r
        features=torch.cat((e,r[...,None],q[...,None],delta[...,None],delta.abs()[...,None],
                            self.term_features[None].expand(len(r),-1,-1)),dim=-1)
        if self.granularity=='protein_aspect':
            # Matched coarse-gate ablation: no term scores or GO descriptors.
            learned=torch.sigmoid((e*self.weight[self.aspect,:7]).sum(-1)+self.bias[self.aspect])
        else:
            learned=torch.sigmoid((features*self.weight[self.aspect]).sum(-1)+self.bias[self.aspect])
        missing=e[...,3]==0
        # A reliable, supported positive prediction on which both experts agree
        # is preserved before final closure and calibration. Disagreement is routable.
        protected=(e[...,0]>=self.config['close_identity']) & (e[...,1]>=self.config['close_coverage']) & (e[...,2]>=self.config['close_coverage']) & (r>=self.config['protect_support']) & (delta.abs()<=self.config['protect_agreement'])
        if self.granularity=='protein_aspect' or not self.config.get('protect_enabled',True):
            protected=torch.zeros_like(protected)
        gate=torch.where(missing,torch.ones_like(learned),torch.where(protected,torch.zeros_like(learned),learned))
        return r+gate*delta,gate

    def fit(self,y,q,views,device,seed):
        self.to(device); cfg=self.config; rng=np.random.default_rng(seed)
        opt=torch.optim.AdamW(self.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        active=np.stack([y[:,self.aspect.cpu().numpy()==a].any(1) for a in range(len(self.aspects))],1)
        history=[]
        log(f'[router] before examples={len(y):,}, views={list(views)}, parameters={sum(p.numel() for p in self.parameters())}')
        for epoch in range(cfg['epochs']):
            total=0.; n=0
            for idx in batches(len(y),cfg['batch_size'],rng):
                q1=torch.as_tensor(q[idx],device=device); truth=torch.as_tensor(y[idx],dtype=torch.float32,device=device)
                mask=torch.as_tensor(active[idx],device=device)[:,self.aspect]
                opt.zero_grad(set_to_none=True); losses=[]
                for name,ev in views.items():
                    r=torch.as_tensor(ev.scores[idx],device=device); summary=torch.as_tensor(ev.summary[idx],device=device)
                    p,g=self(r,q1,summary)
                    # No gradient for missing evidence or protected terms. No class
                    # reweighting: optimize observed-annotation log loss.
                    eligible=mask & (summary[:,self.aspect,3]>0) & ((q1-r).abs()>1e-5)
                    if eligible.any():
                        loss=F.binary_cross_entropy(p[eligible].clamp(1e-6,1-1e-6),truth[eligible])
                        losses.append(loss*(1. if name=='natural' else cfg['masked_weight']))
                if losses:
                    loss=sum(losses)/(1.+cfg['masked_weight']*(len(losses)-1))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite router loss')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(self.parameters(),1.,error_if_nonfinite=True); opt.step()
                    total+=loss.item(); n+=1
            if not n:
                raise ValueError('No informative homology disagreements in route cohort')
            history.append({'epoch':epoch+1,'loss':total/n,'updates':n})
            log(f'[router] after {history[-1]}')
        return history

    @torch.no_grad()
    def predict(self,q,evidence,vocab,device):
        self.eval(); p=np.empty_like(q); gates=np.empty_like(q)
        for idx in batches(len(q),self.config['batch_size']):
            pred,g=self(torch.as_tensor(evidence.scores[idx],device=device),torch.as_tensor(q[idx],device=device),torch.as_tensor(evidence.summary[idx],device=device))
            p[idx]=pred.cpu().numpy(); gates[idx]=g.cpu().numpy()
        closed=vocab.propagate(p)
        log(f'[router] after shape={p.shape}, gate_mean={gates.mean():.4f}, preclosure_violations={vocab.violations(p)}, closure_changes={int((closed!=p).sum())}')
        return closed,gates


def fallback(q,evidence,vocab):
    out=evidence.scores.copy()
    for a,aspect in enumerate(sorted(set(vocab.aspects))):
        missing=evidence.summary[:,a,3]==0
        cols=vocab.aspects==aspect
        out[np.ix_(missing,cols)]=q[np.ix_(missing,cols)]
    return vocab.propagate(out)


def global_mix(q,evidence,vocab,alpha):
    p=evidence.scores.copy()
    for a,aspect in enumerate(sorted(set(vocab.aspects))):
        cols=vocab.aspects==aspect
        p[:,cols]=(1-alpha[aspect])*p[:,cols]+alpha[aspect]*q[:,cols]
        missing=evidence.summary[:,a,3]==0
        p[np.ix_(missing,cols)]=q[np.ix_(missing,cols)]
    return vocab.propagate(p)


def identity_bins(evidence):
    i,c=evidence.identity,evidence.coverage
    return {'no_hit':i<0,'remote_0_30':(i>=0)&(i<.3),'remote_30_50':(i>=.3)&(i<.5),
            'intermediate_50_80':(i>=.5)&(i<.8),'close_partial':(i>=.8)&(c<.8),
            'close_covered':(i>=.8)&(c>=.8)}
