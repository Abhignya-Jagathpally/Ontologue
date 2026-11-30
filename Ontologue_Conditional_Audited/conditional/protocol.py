"""Deterministic grouped proposal fitting and matched controls."""
import numpy as np


def grouped_folds(rows, indices, folds, seed):
    indices=np.asarray(indices,dtype=int)
    if len(np.unique(indices))!=len(indices): raise ValueError('Repeated fitting index')
    groups=np.asarray([rows[i]['group'] for i in indices]); keys=np.unique(groups)
    if folds<2 or len(keys)<folds: raise ValueError('Too few independent groups for OOF proposal generation')
    np.random.default_rng(seed).shuffle(keys)
    for held_groups in np.array_split(keys,folds):
        mask=np.isin(groups,held_groups)
        yield indices[~mask],indices[mask]


def matched_text_permutation(namespaces, counts, seed):
    """Shuffle text within namespace and log2 annotation-frequency bins.
    Keep singleton strata unchanged; report actual changed fraction separately."""
    ns=np.asarray(namespaces); counts=np.asarray(counts)
    if ns.shape!=counts.shape or np.any(counts<0): raise ValueError('Invalid term metadata')
    freq=np.floor(np.log2(counts+1)).astype(int); out=np.arange(len(ns)); rng=np.random.default_rng(seed)
    for a in np.unique(ns):
        for b in np.unique(freq[ns==a]):
            ids=np.flatnonzero((ns==a)&(freq==b))
            if len(ids)>1:
                order=rng.permutation(ids); out[order]=np.roll(order,1)
    return out


def choose_thresholds(predictions, evaluator, indices, original):
    """Do not change the anchor operating point. Also retain a separately
    named recalibrated anchor control, to avoid attributing threshold tuning
    to architectural improvement."""
    from competitive_stage import ASPECTS
    result={}
    for name,p in predictions.items():
        if name=='anchor': result[name]=dict(original)
        else: result[name]={k:v['threshold'] for k,v in evaluator.score(p[indices]).items() if k in ASPECTS}
    return result
