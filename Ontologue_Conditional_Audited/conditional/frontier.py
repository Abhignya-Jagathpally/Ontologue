"""Hierarchy-constrained set decoding and evidence-grounded functional text.

A calibrated cardinality decoder is intentionally a simple control, not a
native GO-GPT autoregressive model or a trained language generator.
"""
import numpy as np
from sklearn.linear_model import Ridge
from ontologue.io import ROOTS


class FrontierDecoder:
    def __init__(self, ontology, terms):
        self.ontology=ontology; self.terms=list(terms); self.index={t:i for i,t in enumerate(terms)}
        self.model=Ridge(alpha=1.)

    def frontier(self, terms):
        terms=set(terms)-ROOTS
        ancestors=set().union(*(self.ontology.ancestors(t)-{t} for t in terms)) if terms else set()
        return terms-ancestors

    @staticmethod
    def features(scores):
        scores=np.asarray(scores,float)
        return np.column_stack([scores.max(1),scores.mean(1),*(np.sum(scores>=t,axis=1) for t in (.1,.3,.5,.7,.9))])

    def fit(self,scores,labels):
        self.model.fit(self.features(scores),np.log1p([len(self.frontier(y)) for y in labels])); return self

    def restore(self,coef,intercept):
        coef=np.asarray(coef,dtype=float)
        if coef.shape!=(7,) or not np.isfinite(coef).all() or not np.isfinite(intercept): raise ValueError('Invalid frontier coefficients')
        self.model.coef_=coef; self.model.intercept_=float(intercept); self.model.n_features_in_=7
        return self

    def decode(self,scores):
        k=np.maximum(0,np.rint(np.expm1(np.clip(self.model.predict(self.features(scores)),0,np.log1p(len(self.terms)))))).astype(int)
        out=[]
        for row,n in zip(scores,k):
            selected=set()
            for idx in np.argsort(-row,kind='stable'):
                if len(selected)>=n or row[idx]<=0: break
                t=self.terms[idx]
                # Maintain an antichain, allow multiple sibling annotations.
                if any(t in self.ontology.ancestors(s) or s in self.ontology.ancestors(t) for s in selected): continue
                selected.add(t)
            out.append(set(self.ontology.close(dict.fromkeys(selected,1.))))
        return out


def reverse_rank(scores, terms, ids, requested, k=20):
    """Rank existing proteins using shared learned function scores; not design."""
    lookup={t:i for i,t in enumerate(terms)}
    if not requested or any(t not in lookup for t in requested): raise ValueError('Unknown or empty GO query')
    s=np.asarray(scores[:,[lookup[t] for t in requested]].mean(axis=1)).ravel()
    return [(ids[i],float(s[i])) for i in np.argsort(-s,kind='stable')[:k]]
