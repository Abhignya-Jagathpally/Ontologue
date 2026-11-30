import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .util import log

THRESHOLDS = np.linspace(.05,.95,19)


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
        pred = b>=cutoff
        tp = int((pred & a).sum()); fp = int((pred & ~a).sum()); fn = int((~pred & a).sum()); tn = int((~pred & ~a).sum())
        denom = np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        aps,aucs = [],[]
        for j in range(a.shape[1]):
            if 0 < a[:,j].sum() < len(a):
                aps.append(float(average_precision_score(a[:,j],b[:,j])))
                aucs.append(float(roc_auc_score(a[:,j],b[:,j])))
        results[aspect] = {'development_weighted_fmax':best['f'],'unweighted_fmax':unweighted['f'],'smin':min(r['s'] for r in rows),'best_threshold':best['threshold'],'fixed_threshold':cutoff,'fixed_f':fixed['f'],'macro_aupr':float(np.mean(aps)) if aps else None,'macro_auroc':float(np.mean(aucs)) if aucs else None,'micro_mcc':float((tp*tn-fp*fn)/denom) if denom else None,'micro_label_accuracy':(tp+tn)/max(tp+tn+fp+fn,1),'exact_set_accuracy':float((pred==a).all(1).mean()),'evaluated_aupr_terms':len(aps)}
    return results


class TransferPolicy:
    def __init__(self,vocab,config):
        self.vocab,self.config=vocab,config
        self.weights={}

    def bins(self,identity,coverage):
        # Close well-covered hits are never overridden by a learned head.
        close=(identity>=self.config['close_identity']) & (coverage>=self.config['close_coverage'])
        return {'remote':~close,'close':close}

    def fit(self,y,retrieval,learned,identity,coverage,ia):
        remote=self.bins(identity,coverage)['remote']
        for aspect in sorted(set(self.vocab.aspects)):
            cols=self.vocab.aspects==aspect
            a,r,l=y[remote][:,cols],retrieval[remote][:,cols],learned[remote][:,cols]
            w=ia[cols]
            self.weights[aspect]=0.
            if ((a @ w)>0).sum()<self.config['min_remote']:
                log(f'[policy] {aspect}: insufficient remote development proteins; retrieval retained')
                continue
            candidates=[]
            for weight in self.config['mix_grid']:
                score=max(curves(a,(1-weight)*r+weight*l,w),key=lambda row:row['f'])['f']
                candidates.append((weight,score))
            baseline=candidates[0][1]
            weight,best=max(candidates,key=lambda pair:pair[1])
            if best-baseline>=self.config['min_gain']:
                self.weights[aspect]=weight
            log(f'[policy] {aspect}: candidates={candidates}, locked weight={self.weights[aspect]}')
        return self

    def predict(self,retrieval,learned,identity,coverage):
        scores=retrieval.copy()
        remote=self.bins(identity,coverage)['remote']
        for aspect,weight in self.weights.items():
            cols=self.vocab.aspects==aspect
            ix=np.ix_(remote,cols)
            scores[ix]=(1-weight)*retrieval[ix]+weight*learned[ix]
        return self.vocab.propagate(scores)
