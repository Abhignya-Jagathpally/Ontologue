"""GO-definition-conditioned classifier with frequency-adaptive term residuals.

The model shares semantic parameters for infrequent terms while retaining a
trainable term-specific residual for well-supported annotations. Text is from
the pinned ontology, never from query-protein annotations.
"""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


def definitions(path):
    result={}; fields=defaultdict(list); active=False
    def commit():
        if active and fields.get('id'):
            result[fields['id'][0]]=' '.join(fields['name']+fields['def']+fields['synonym'])
    with open(path) as f:
        for line in f:
            line=line.strip()
            if line.startswith('['):
                commit(); fields=defaultdict(list); active=line=='[Term]'
            elif active and ': ' in line:
                key,value=line.split(': ',1); fields[key].append(value)
    commit(); return result


def term_features(path, terms, ontology, width=128, seed=17, shuffled=False):
    descriptions=definitions(path)
    missing=[t for t in terms if not descriptions.get(t)]
    if missing: raise ValueError(f'Missing GO definitions: {missing[:5]}')
    text=[descriptions[t] for t in terms]
    if shuffled:
        perm=np.random.default_rng(seed).permutation(len(text))
        text=[text[i] for i in perm]
    tfidf=TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,max_features=65536).fit_transform(text)
    if min(tfidf.shape)<2:
        raise ValueError('Insufficient semantic vocabulary')
    width=min(width,tfidf.shape[0]-1,tfidf.shape[1]-1)
    x=TruncatedSVD(n_components=width,random_state=seed).fit_transform(tfidf).astype(np.float32)
    # One graph smoothing step, same ontology edges in both semantic controls.
    index={t:i for i,t in enumerate(terms)}; out=x.copy()
    for i,t in enumerate(terms):
        ids=[index[p] for p in sorted(ontology.parents[t]) if p in index]
        if ids: out[i]=.8*x[i]+.2*x[ids].mean(0)
    out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-8)
    return out


class SemanticHead(nn.Module):
    def __init__(self, dim, features, counts, annotated, rank=256, shrink=50.):
        super().__init__()
        self.nb_gos=len(counts)
        self.register_buffer('term_features',torch.as_tensor(features,dtype=torch.float32))
        c=torch.as_tensor(counts,dtype=torch.float32)
        self.register_buffer('residual_weight',torch.sqrt(c/(c+shrink)))
        self.protein=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,rank))
        self.function=nn.Sequential(nn.Linear(features.shape[1],rank),nn.GELU(),nn.Linear(rank,rank))
        self.residual=nn.Parameter(torch.zeros(len(counts),rank))
        self.bias=nn.Parameter(torch.logit(((c+.5)/(annotated+1)).clamp(.0001,.9999)))
        self.log_scale=nn.Parameter(torch.tensor(2.3))

    def logits(self,x):
        p=F.normalize(self.protein(x),dim=1)
        w=self.function(self.term_features)+self.residual_weight[:,None]*self.residual
        w=F.normalize(w,dim=1)
        return self.log_scale.exp().clamp(max=40.)*(p@w.T)+self.bias

    def predict(self,x): return self.logits(x).sigmoid()
