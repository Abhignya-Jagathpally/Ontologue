"""Matched, redundancy-weighted, query-mapped residue profiles.

The background contains positives. Unrecorded labels are not biological negatives.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib
import numpy as np
from .alignment import CODE

@dataclass(frozen=True)
class Evidence:
    value: float = 0.
    reliability: float = 0.
    positions: int = 0
    support: float = 0.
    top_positions: tuple = ()


def effective(weights,groups):
    c=defaultdict(float)
    for w,g in zip(weights,groups): c[g]+=float(w)
    v=np.array(list(c.values())); return float(v.sum()**2/(v@v)) if len(v) and v@v else 0.

class Profiles:
    def __init__(self,hits,sequence,labels,groups,seed,query,alpha=2.,min_support=2.,min_positions=8):
        self.hits=hits; self.labels=[set(labels[h.reference]) for h in hits]; self.groups=np.array([groups[h.reference] for h in hits]); self.alpha=alpha; self.min_support=min_support; self.min_positions=min_positions
        self.x=np.array([CODE.get(a,-1) for a in sequence]); self.res=np.array([h.residues for h in hits],dtype=np.int8).reshape(len(hits),len(sequence))
        self.valid=self.res>=0
        self.cluster_names,self.cluster_index=np.unique(self.groups,return_inverse=True)
        self.flat_hit,self.flat_pos=np.nonzero(self.valid)
        self.flat_bin=self.flat_pos*20+self.res[self.flat_hit,self.flat_pos]
        self.strata=[(min(9,int(h.identity//10)),min(3,int(h.qcov*4)),min(3,int(h.scov*4))) for h in hits]
        self.rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}:{query}'.encode()).digest()[:8],'little'))
        self.shuffled=[set(s) for s in self.labels]
        # Whole, ancestor-closed annotation sets are permuted within strata.
        self.position_order=np.arange(len(sequence))
        # Match positional coverage and approximate residue variability, and
        # restrict permutation to local sequence blocks (not verified domains).
        valid=self.valid.sum(0); variability=np.zeros(len(sequence),int)
        for aa in range(20): variability+=(self.res==aa).any(0)
        blocks=defaultdict(list)
        for i in range(len(sequence)):
            blocks[(i//64,int(valid[i]//3),int(variability[i]//2),self.x[i]>=0)].append(i)
        for ids in blocks.values(): self.position_order[ids]=self.rng.permutation(ids)
        bins=defaultdict(list)
        for i,b in enumerate(self.strata): bins[b].append(i)
        for ids in bins.values():
            for i,j in zip(ids,self.rng.permutation(ids)): self.shuffled[i]=self.labels[j]
        self.cache={}

    def measure(self,term,parents,mode):
        labs=self.shuffled if mode=='shuffle-labels' else self.labels
        s=np.array([term in y for y in labs],bool)
        b=np.array([parents<=y for y in labs],bool) if mode!='conventional' else np.ones(len(labs),bool)
        key=(mode,s.tobytes(),b.tobytes())
        if key in self.cache: return self.cache[key]
        out=self._measure(s,b,mode); self.cache[key]=out; return out

    def counts(self,weights):
        return np.bincount(self.flat_bin,weights=weights[self.flat_hit],minlength=len(self.x)*20).reshape(len(self.x),20)

    def position_support(self,weights):
        cluster_mass=np.zeros((len(self.cluster_names),len(self.x)),dtype=np.float64)
        np.add.at(cluster_mass,self.cluster_index,weights[:,None]*self.valid)
        den=(cluster_mass**2).sum(0)
        return np.divide(cluster_mass.sum(0)**2,den,out=np.zeros(len(self.x)),where=den>0)

    def _measure(self,s,b,mode):
        if np.any(s&~b): raise ValueError('Reference labels are not ancestor closed')
        if not s.any() or not (b&~s).any(): return Evidence()
        # Common strata only, matching distributions by equal total weights
        # per stratum in both groups. Cluster multiplicity cannot dominate.
        bins=defaultdict(list)
        for i,k in enumerate(self.strata): bins[k if mode not in ('conventional','unmatched') else (0,0,0)].append(i)
        ws=np.zeros(len(s)); wb=np.zeros(len(s)); wo=np.zeros(len(s))
        for ids in bins.values():
            p=[i for i in ids if s[i]]; bg=[i for i in ids if b[i]]; other=[i for i in ids if b[i] and not s[i]]
            if not p or not other: continue
            mass=min(len(set(self.groups[p])),len(set(self.groups[other])))
            for ix,w in ((p,ws),(bg,wb),(other,wo)):
                count=Counter(self.groups[ix]); w[ix]=[mass/(len(count)*count[self.groups[i]]) for i in ix]
        # A cluster present in both groups cannot establish independent contrast.
        shared=set(self.groups[ws>0]) & set(self.groups[wo>0])
        independent=~np.isin(self.groups,list(shared))
        ws_i=ws*independent; wo_i=wo*independent
        support=min(effective(ws_i,self.groups),effective(wo_i,self.groups))
        if support<self.min_support: return Evidence()
        cs=self.counts(ws); cb=self.counts(wb)
        ns=cs.sum(1); nb=cb.sum(1); a=self.alpha/20
        p=(cs+a)/(ns[:,None]+self.alpha); q=(cb+a)/(nb[:,None]+self.alpha); mid=(p+q)/2
        js=.5*np.sum(p*np.log(p/mid)+q*np.log(q/mid),axis=1)
        mask=(ns>=.5*ws.sum())&(nb>=.5*wb.sum())&(self.x>=0)&(js>1e-10)
        mask &= (self.position_support(ws_i)>=self.min_support-1e-8)&(self.position_support(wo_i)>=self.min_support-1e-8)
        if mode=='shuffle-positions':
            p=p[self.position_order]; q=q[self.position_order]; js=js[self.position_order]; mask=mask & mask[self.position_order]
        if mask.sum()<self.min_positions: return Evidence()
        ix=np.flatnonzero(mask); val=np.log(p[ix,self.x[ix]]/q[ix,self.x[ix]])
        score=float(np.dot(js[ix],val)/js[ix].sum()); rho=float(min(1.,support/8)*mask.mean())
        # Decompose the actual weighted score into signed residue contributions.
        contribution=js[ix]*val/js[ix].sum()
        strongest=np.argsort(-np.abs(contribution),kind='stable')[:10]
        trace=tuple((int(ix[k])+1,float(contribution[k])) for k in strongest)
        return Evidence(score,rho,int(mask.sum()),support,trace)
