import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .util import log

THRESHOLDS = np.linspace(.01,1.,100)


def curves(y, scores, weights, thresholds=THRESHOLDS):
    y = y.astype(bool,copy=False)
    known = (y @ weights) > 0
    if not known.any():
        return []
    # Keep all rows with truth for the selected aspect. Internal development metric only.
    y, scores = y[known], scores[known]
    thresholds = np.asarray(thresholds)
    if not np.all(np.diff(thresholds)>=0):
        raise ValueError('Thresholds must be sorted')
    # Histogram scores once per protein, then accumulate all thresholds.
    # Avoid scanning a dense protein-by-term matrix 19 times.
    truth = y @ weights
    predicted = np.empty((len(y),len(thresholds)))
    tp = np.empty_like(predicted)
    for i,(target,score) in enumerate(zip(y,scores)):
        bin_id = np.searchsorted(thresholds,score,side='right')
        counts = np.bincount(bin_id,weights=weights,minlength=len(thresholds)+1)
        correct = np.bincount(bin_id,weights=weights*target,minlength=len(thresholds)+1)
        predicted[i] = np.cumsum(counts[:0:-1])[::-1]
        tp[i] = np.cumsum(correct[:0:-1])[::-1]
    rows = []
    for j,threshold in enumerate(thresholds):
        pred, hit = predicted[:,j], tp[:,j]
        precision = np.divide(hit,pred,out=np.zeros_like(hit),where=pred>0)
        recall = hit/truth
        pr = float(precision[pred>0].mean()) if (pred>0).any() else 0.
        rc = float(recall.mean())
        f = 2*pr*rc/(pr+rc) if pr+rc else 0.
        ru,mi = float((truth-hit).mean()),float((pred-hit).mean())
        rows.append({'threshold':float(threshold),'f':f,'precision':pr,'recall':rc,'s':float(np.hypot(ru,mi))})
    return rows


def evaluate(y, scores, vocab, weights, fixed_thresholds=None):
    results = {}
    for aspect in sorted(set(vocab.aspects)):
        idx = vocab.aspects==aspect
        a,b,w = y[:,idx],scores[:,idx],weights[idx]
        rows = curves(a,b,w)
        if not rows:
            continue
        best = max(rows,key=lambda r:r['f'])
        unweighted = max(curves(a,b,np.ones_like(w)),key=lambda r:r['f'])
        cutoff = fixed_thresholds[aspect] if fixed_thresholds and aspect in fixed_thresholds else best['threshold']
        fixed = curves(a,b,w,[cutoff])[0]
        known=a.any(1)
        a,b=a[known],b[known]
        pred = b>=cutoff
        tp = int((pred & a).sum()); fp = int((pred & ~a).sum()); fn = int((~pred & a).sum()); tn = int((~pred & ~a).sum())
        denom = np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        aps,aucs = [],[]
        for j in range(a.shape[1]):
            if 0 < a[:,j].sum() < len(a):
                aps.append(float(average_precision_score(a[:,j],b[:,j])))
                aucs.append(float(roc_auc_score(a[:,j],b[:,j])))
        results[aspect] = {'internal_weighted_fmax':best['f'],'unweighted_fmax':unweighted['f'],'smin':min(r['s'] for r in rows),'best_threshold':best['threshold'],'fixed_threshold':cutoff,'fixed_f':fixed['f'],'macro_aupr':float(np.mean(aps)) if aps else None,'macro_auroc':float(np.mean(aucs)) if aucs else None,'micro_mcc':float((tp*tn-fp*fn)/denom) if denom else None,'micro_label_accuracy':(tp+tn)/max(tp+tn+fp+fn,1),'exact_set_accuracy':float((pred==a).all(1).mean()),'evaluated_aupr_terms':len(aps)}
    return results




def fixed_thresholds(y,p,vocab,weights):
    result={}
    for aspect in sorted(set(vocab.aspects)):
        cols=vocab.aspects==aspect
        rows=curves(y[:,cols],p[:,cols],weights[cols])
        result[aspect]=max(rows,key=lambda r:r['f'])['threshold'] if rows else .5
    return result


def calibration_metrics(y,p):
    # All pairs on proteins with >=1 observed annotation in this aspect.
    known=y.any(1); y=y[known]; p=p[known]
    if not len(y):
        return None
    target=y.ravel(); score=p.ravel(); ids=np.minimum((score*15).astype(int),14)
    count=np.bincount(ids,minlength=15); truth=np.bincount(ids,weights=target,minlength=15)
    confidence=np.bincount(ids,weights=score,minlength=15)
    ece=np.abs(truth-confidence).sum()/len(score)
    clipped=np.clip(score,1e-6,1-1e-6)
    return {'brier':float(np.mean((score-target)**2)), 'ece_15':float(ece),
            'log_loss':float(-np.mean(np.where(target,np.log(clipped),np.log1p(-clipped)))),
            'micro_aupr':float(average_precision_score(target,score)),
            'reliability':[{'count':int(n),'mean_score':float(c/n),'observed_rate':float(t/n)} for n,c,t in zip(count,confidence,truth) if n]}


def report(y,p,vocab,ia,thresholds):
    result=evaluate(y,p,vocab,ia,thresholds)
    for aspect in result:
        cols=vocab.aspects==aspect
        result[aspect]['calibration_observed_labels']=calibration_metrics(y[:,cols],p[:,cols])
        result[aspect]['aspect_positive_rows']=int(y[:,cols].any(1).sum())
    return result


def f_components(y,p,w,threshold):
    truth=y@w; known=truth>0; pred=(p>=threshold)@w
    hit=((p>=threshold)&y)@w
    pr=np.divide(hit,pred,out=np.zeros_like(hit),where=pred>0)
    rc=np.divide(hit,truth,out=np.zeros_like(hit),where=known)
    return np.stack([pr*known,(pred>0)&known,rc*known,known],1)


def f_from_sum(s):
    pr=np.divide(s[...,0],s[...,1],out=np.zeros_like(s[...,0]),where=s[...,1]>0)
    rc=np.divide(s[...,2],s[...,3],out=np.zeros_like(s[...,2]),where=s[...,3]>0)
    return np.divide(2*pr*rc,pr+rc,out=np.zeros_like(pr),where=pr+rc>0)


def paired_group_ci(y,p,b,w,pt,bt,groups,replicates,seed):
    # Paired resampling of clusters at thresholds frozen on calibration data.
    known=(y@w)>0
    if not known.any():
        return None
    y,p,b,groups=y[known],p[known],b[known],np.asarray(groups)[known]
    labels,inverse=np.unique(groups,return_inverse=True)
    a=f_components(y,p,w,pt); c=f_components(y,b,w,bt)
    aa=np.zeros((len(labels),4)); bb=np.zeros_like(aa)
    np.add.at(aa,inverse,a); np.add.at(bb,inverse,c)
    rng=np.random.default_rng(seed); values=[]
    for _ in range(replicates):
        ix=rng.integers(len(labels),size=len(labels))
        values.append(float(f_from_sum(aa[ix].sum(0))-f_from_sum(bb[ix].sum(0))))
    return {'delta':float(f_from_sum(aa.sum(0))-f_from_sum(bb.sum(0))),
            'ci95':[float(x) for x in np.quantile(values,[.025,.975])], 'groups':len(labels),'rows':len(y)}
