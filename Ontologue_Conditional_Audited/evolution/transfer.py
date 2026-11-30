"""Bounded correction of evolutionary scores, preserving the independent neural floor."""
import numpy as np
import scipy.sparse as sp


def tilt(v,e,rho,beta,bound):
    v,e,rho,beta=np.broadcast_arrays(v,e,rho,beta)
    if not all(np.isfinite(a).all() for a in (v,e,rho,beta)) or not ((v>=0)&(v<=1)&(rho>=0)&(rho<=1)&(beta>=0)).all() or not np.isfinite(bound) or bound<0: raise ValueError('Invalid transfer input')
    d=rho*np.clip(beta*e,-bound,bound); w=np.exp(d)
    return np.where(d==0,v,v*w/(1-v+v*w))


def refine(sharp,evidence,reliability,namespace,beta,bound):
    if not sp.isspmatrix_csr(sharp) or not sharp.has_canonical_format:
        raise ValueError('Evidence requires canonical CSR; canonicalize before creating evidence arrays')
    s=sharp.copy()
    if not (len(evidence)==len(reliability)==s.nnz): raise ValueError('Sparse evidence misalignment')
    s.data=tilt(s.data,evidence,reliability,np.asarray(beta)[namespace[s.indices]],bound).astype(np.float32)
    return s
