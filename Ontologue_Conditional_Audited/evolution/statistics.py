"""Multiplicity-aware cluster resampling for a fixed predeclared comparison set."""
import numpy as np


def paired_cluster(candidate, comparator, replicates, comparisons, seed=17):
    from competitive_stage import component_f, ASPECTS
    if candidate.shape!=comparator.shape or candidate.ndim!=3 or len(candidate)<2:
        raise ValueError('Incompatible paired cluster components')
    if replicates<1000 or comparisons<1:
        raise ValueError('Insufficient bootstrap budget')
    point=component_f(candidate.sum(0))-component_f(comparator.sum(0))
    rng=np.random.default_rng(seed); draws=[]
    for _ in range(replicates):
        weights=np.bincount(rng.integers(0,len(candidate),size=len(candidate)),minlength=len(candidate))
        a=np.einsum('i,ijk->jk',weights,candidate); b=np.einsum('i,ijk->jk',weights,comparator)
        if (a[:,3]==0).any() or (b[:,3]==0).any(): continue
        d=component_f(a)-component_f(b); draws.append(np.r_[d,d.mean()])
    if len(draws)<.9*replicates: raise ValueError('Insufficient valid bootstrap draws')
    lo,hi=np.quantile(draws,[.025/comparisons,1-.025/comparisons],axis=0)
    estimate=np.r_[point,point.mean()]
    return {'groups':len(candidate),'replicates':len(draws),'metric':'fixed development-selected IA-F; observed labels','interval':'Bonferroni-adjusted percentile interval across mean endpoint comparator contrasts; namespace intervals descriptive','comparisons':comparisons,'delta':{a:{'estimate':float(v),'lo':float(l),'hi':float(h)} for a,v,l,h in zip((*ASPECTS,'mean'),estimate,lo,hi)}}
