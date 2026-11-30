"""Observed-label calibration, long-tail and evolutionary diagnostics.

All scores are CAFA submission-processed, including zero for unexported terms.
These are diagnostic annotation metrics, not calibration of biological truth.
"""
from collections import Counter
import numpy as np
import scipy.sparse as sp
from ontologue.io import ROOTS, dump, log
from .temporal import identity_bin


def calibration(y,p,bins=10):
    y=y.tocsr(); p=p.tocsr(); p.eliminate_zeros()
    if y.shape!=p.shape or not np.isfinite(p.data).all() or np.any((p.data<0)|(p.data>1)):
        raise ValueError('Invalid calibration matrices')
    n=y.shape[0]*y.shape[1]
    if not n: return None
    inter=float(y.multiply(p).sum()); brier=(float(p.power(2).sum())-2*inter+float(y.sum()))/n
    coo=p.tocoo(); ids=np.minimum(bins-1,np.floor(coo.data*bins).astype(int)); labels=np.asarray(y[coo.row,coo.col]).ravel() if p.nnz else np.array([],dtype=float)
    counts=np.bincount(ids,minlength=bins); conf=np.bincount(ids,weights=coo.data,minlength=bins); pos=np.bincount(ids,weights=labels,minlength=bins)
    counts[0]+=n-p.nnz; pos[0]+=float(y.sum())-float(labels.sum())
    rows=[]
    for i,c in enumerate(counts):
        if c: rows.append({'bin':i,'n':int(c),'mean_score':float(conf[i]/c),'observed_fraction':float(pos[i]/c)})
    ece=float(sum(x['n']*abs(x['mean_score']-x['observed_fraction']) for x in rows)/n)
    return {'observed_brier':max(0.,float(brier)),'observed_ece':ece,'pairs':int(n),'bins':rows}


def long_tail(y,p,counts):
    from competitive_stage import ranking_from_hist
    y=y.tocsc(); p=p.tocsc(); out={}
    for name,cols in [('unseen',np.flatnonzero(counts==0)),('1-10',np.flatnonzero((counts>0)&(counts<=10))),('11-100',np.flatnonzero((counts>10)&(counts<=100))),('gt100',np.flatnonzero(counts>100))]:
        aps=[]
        for j in cols:
            yy=y.indices[y.indptr[j]:y.indptr[j+1]]
            if not len(yy): continue
            qi=p.indices[p.indptr[j]:p.indptr[j+1]]; z=np.clip(np.rint(p.data[p.indptr[j]:p.indptr[j+1]]*1000).astype(int),0,1000); positive=np.isin(qi,yy)
            ph=np.bincount(z[positive],minlength=1001); nh=np.bincount(z[~positive],minlength=1001)
            ph[0]+=len(yy)-int(positive.sum()); nh[0]+=y.shape[0]-len(yy)-int((~positive).sum()); ap,_=ranking_from_hist(ph,nh)
            if ap is not None: aps.append(ap)
        out[name]={'vocabulary_terms':len(cols),'terms_with_observed_positive':len(aps),'macro_aupr':float(np.mean(aps)) if aps else None}
    return out


def audit_screen(anchor, rows, predictions, thresholds, hits, out):
    import competitive_stage as native
    from cafa6.knn_sharp import to_submission
    ev=anchor.model.evaluator(rows); terms=ev.o.terms; labels=native.label_matrix(rows,terms)
    ids=[]; org=[]
    with (out/'identity.tsv').open('w') as f:
        f.write('protein_id\torganism\tmax_retained_identity_pct\tidentity_bin\n')
        for r in rows:
            hs=hits.get(r['protein_id'],[]); identity=max((h.identity for h in hs),default=None); b=identity_bin(identity); ids.append(b); o=r.get('organism'); o='unknown' if o is None else str(o).replace('\t',' ').replace('\n',' '); org.append(o); f.write(f'{r["protein_id"]}\t{o}\t{identity if identity is not None else ""}\t{b}\n')
    # Only selected predictor and locked anchor; no optimization from strata.
    result={}
    for name,p in predictions.items():
        closed=[]
        for i in range(0,len(rows),256):
            q=to_submission(p[i:i+256],top_k=1500,min_score=.01); closed.append(ev.o.propagate_max(q) if q.nnz else q)
        pclosed=sp.vstack(closed,format='csr'); diag={}; tail={}
        for k,a in enumerate(native.ASPECTS):
            cols=np.array([i for i,t in enumerate(terms) if ev.o.ns[i]==k and t not in ROOTS],int); keep=np.flatnonzero(labels[:,cols].getnnz(axis=1))
            y=labels[keep][:,cols]; q=pclosed[keep][:,cols]; diag[a]=calibration(y,q); tail[a]=long_tail(y,q,anchor.model.counts[cols])
        strata={}
        # For each observed stratum, use the native fixed IA-F components;
        # empty namespaces are explicitly NA, not fabricated zeros.
        groups=[('identity:'+b,np.flatnonzero(np.array(ids)==b)) for b in sorted(set(ids))]
        groups += [('organism:'+o,np.flatnonzero(np.array(org)==o)) for o,n in Counter(org).most_common(10) if n>=20 and o!='unknown']
        for key,ix in groups:
            v=anchor.model.evaluator([rows[i] for i in ix]); components=native.components(v,p[ix],thresholds[name]).sum(0); values=native.component_f(components)
            per={a:{'fixed_ia_f':float(values[k]) if components[k,3] else None,'scored_proteins':int(components[k,3])} for k,a in enumerate(native.ASPECTS)}
            strata[key]={'proteins':len(ix),'namespaces':per,'mean_fixed_ia_f':float(values.mean()) if np.all(components[:,3]>0) else None}
        result[name]={'calibration':diag,'long_tail':tail,'strata':strata}; log(f'[diagnostics:{name}] identity bins={dict(Counter(ids))}')
    dump(out/'diagnostics.json',{'scope':'opened development; exported observed-label calibration, rare term and homology/organism diagnostics; no true-function probability claim','identity_definition':'maximum identity among retained hits, not exhaustive homology proof','methods':result})
