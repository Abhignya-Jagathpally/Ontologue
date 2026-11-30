import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from .util import log


class AspectCalibration:
    """Shared monotone Platt map preserves the same-aspect partial order."""
    def __init__(self,parameters=None):
        self.parameters=parameters or {}

    def fit(self,y,p,vocab,seed,max_pairs):
        rng=np.random.default_rng(seed)
        for aspect in sorted(set(vocab.aspects)):
            cols=np.flatnonzero(vocab.aspects==aspect)
            rows=np.flatnonzero(y[:,cols].any(1)); n=len(rows)*len(cols)
            if not n:
                self.parameters[aspect]=[1.,0.]; continue
            ids=rng.choice(n,size=min(n,max_pairs),replace=False)
            i,j=rows[ids//len(cols)],cols[ids%len(cols)]
            z=logit(np.clip(p[i,j].astype(np.float64),1e-6,1-1e-6)); target=y[i,j].astype(float)
            if target.sum()<10 or (1-target).sum()<10:
                self.parameters[aspect]=[1.,0.]
                log(f'[calibration] {aspect}: insufficient positive/unknown pairs; identity map'); continue
            def loss(theta):
                a,b=theta; value=a*z+b
                return float(np.mean(np.logaddexp(0,value)-target*value)+1e-4*((a-1)**2+b*b))
            result=minimize(loss,[1.,0.],bounds=[(.05,10),(-12,12)],method='L-BFGS-B')
            if not result.success or not np.isfinite(result.fun):
                raise RuntimeError(f'Calibration failed: {result.message}')
            self.parameters[aspect]=result.x.tolist()
            log(f'[calibration] {aspect}: pairs={len(ids):,}, positives={int(target.sum()):,}, slope={result.x[0]:.4f}, intercept={result.x[1]:.4f}')
        return self

    def predict(self,p,vocab):
        out=p.copy()
        for aspect,(a,b) in self.parameters.items():
            cols=vocab.aspects==aspect
            if a==1 and b==0:
                continue
            out[:,cols]=expit(a*logit(np.clip(p[:,cols],1e-6,1-1e-6))+b)
        return out
