"""Family-held-out tests of conditional functional-state discrimination."""
import csv, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss, balanced_accuracy_score
from .io import digest,dump,log
from .panel import GLOBAL,LOCAL

BASE=['baseline_logit','baseline_present']

def metrics(y,p,threshold):
    return {'average_precision':float(average_precision_score(y,p)), 'auroc':float(roc_auc_score(y,p)), 'logloss':float(log_loss(y,p,labels=[0,1])), 'brier':float(brier_score_loss(y,p)), 'balanced_accuracy':float(balanced_accuracy_score(y,p>=threshold)), 'threshold':float(threshold)}

def evaluate(cfg,panel_dir,out):
    panel_dir=Path(panel_dir); out=Path(out); out.mkdir(parents=True,exist_ok=False)
    lock=json.loads((panel_dir/'manifest.json').read_text()); path=panel_dir/'panel.tsv'
    if digest(path)!=lock['panel_sha256']: raise ValueError('Panel hash mismatch')
    with open(path) as f: rows=list(csv.DictReader(f,delimiter='\t'))
    if not lock['baseline']: raise ValueError('Competitive baseline required; provide complete query prediction TSV to panel stage')
    # Primary site-specific contrast uses the same site-covered subset for all methods.
    rows=[r for r in rows if float(r['site_coverage'])>0] if cfg['require_sites'] else rows
    for r in rows:
        p=np.clip(float(r['baseline']),1e-5,1-1e-5); r['baseline_logit']=float(np.log(p/(1-p)))
    y=np.array([int(r['label']) for r in rows]); groups=np.array([r['family'] for r in rows]); idx=np.arange(len(rows))
    counts={'positive':int((y==1).sum()),'negative':int((y==0).sum()),'families':len(set(groups)),'rows':len(rows)}
    dump(out/'eligibility.json',counts); log(f'[evaluate] eligible={counts}')
    if min(counts['positive'],counts['negative'])<cfg['min_per_class']*3 or counts['families']<cfg['min_families']*3: raise RuntimeError('Insufficient explicit positive/NOT support; stop rather than synthesize negatives')
    train,tmp=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=cfg['seed']).split(idx,y,groups))
    ca,te=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=cfg['seed']+1).split(tmp,y[tmp],groups[tmp])); ca,te=tmp[ca],tmp[te]
    splits={'train':train,'calibration':ca,'test':te}; split_summary={}
    for k,i in splits.items():
        split_summary[k]={'rows':len(i),'positive':int(y[i].sum()),'negative':int((1-y[i]).sum()),'families':len(set(groups[i]))}
        if min(split_summary[k]['positive'],split_summary[k]['negative'])<cfg['min_per_class'] or split_summary[k]['families']<cfg['min_families']: raise RuntimeError(f'Split {k} lacks support; do not change seed to select favorable result')
    dump(out/'splits.json',{'counts':split_summary,'families':{k:sorted(set(groups[i])) for k,i in splits.items()}})
    features={'baseline_calibrated':BASE,'global_alignment':BASE+GLOBAL,'site_metadata_control':BASE+GLOBAL+['site_count','site_coverage','window_control_identity'],'site_conservation':BASE+GLOBAL+LOCAL}
    if not cfg['require_sites']: features={'baseline_calibrated':BASE,'global_alignment':BASE+GLOBAL}
    results={}; pred={}; coefficients={}
    for name,cols in features.items():
        X=np.array([[float(r[k]) for k in cols] for r in rows]); model=make_pipeline(StandardScaler(),LogisticRegression(C=cfg['C'],max_iter=1000,random_state=cfg['seed']))
        model.fit(X[train],y[train]); pc=model.predict_proba(X[ca])[:,1]; p=model.predict_proba(X[te])[:,1]
        threshold=max(np.arange(.05,1,.05),key=lambda t:balanced_accuracy_score(y[ca],pc>=t))
        pred[name]=p; results[name]=metrics(y[te],p,threshold)
        coefficients[name]=dict(zip(cols,map(float,model[-1].coef_[0]))); log(f'[evaluate] {name}: {results[name]}')
    pred['baseline_raw']=np.array([float(rows[i]['baseline']) for i in te]); results['baseline_raw']=metrics(y[te],pred['baseline_raw'],.5)
    # Pair bootstrap: resample families, preserving all records within each sampled family.
    rng=np.random.default_rng(cfg['seed']); fams=sorted(set(groups[te])); members=[np.flatnonzero(groups[te]==g) for g in fams]; paired={}
    primary='site_conservation' if cfg['require_sites'] else 'global_alignment'
    for b in pred:
        if b==primary: continue
        diffs=[]; p=pred[primary]; q=pred[b]; yt=y[te]
        for _ in range(cfg['bootstrap']):
            ix=np.concatenate([members[j] for j in rng.integers(0,len(members),len(members))])
            if len(set(yt[ix]))<2: continue
            diffs.append([average_precision_score(yt[ix],p[ix])-average_precision_score(yt[ix],q[ix]),log_loss(yt[ix],q[ix],labels=[0,1])-log_loss(yt[ix],p[ix],labels=[0,1])])
        if not diffs: raise RuntimeError('No valid bootstrap draws')
        a=np.array(diffs); paired[b]={'primary':primary,'ap_delta':results[primary]['average_precision']-results[b]['average_precision'],'ap_ci95':np.quantile(a[:,0],[.025,.975]).tolist(),'logloss_improvement':results[b]['logloss']-results[primary]['logloss'],'logloss_ci95':np.quantile(a[:,1],[.025,.975]).tolist(),'valid_draws':len(a)}
    dump(out/'metrics.json',results); dump(out/'paired.json',paired); dump(out/'coefficients.json',coefficients)
    with open(out/'heldout_predictions.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['query','reference','term','family','label']+list(pred))
        for j,i in enumerate(te): w.writerow([rows[i][k] for k in ('query','reference','term','family','label')]+[p[j] for p in pred.values()])
    log('[evaluate] complete; conditional direct observed-state panel, not full GO prediction or calibrated biological probabilities')
