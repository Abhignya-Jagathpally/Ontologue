"""Finite, prespecified controls for functional evidence transfer."""
import numpy as np
import scipy.sparse as sp

CANDIDATES = ('neural', 'sharp', 'embedding', 'fallback', 'max-sharp', 'mean-sharp', 'rare-sharp', 'max-all')


def combine(name, neural, sharp, embedding, counts, namespaces):
    if name == 'neural':
        return neural
    if name == 'sharp':
        return sharp
    if name == 'embedding':
        return embedding
    if name == 'max-sharp':
        return neural.maximum(sharp).tocsr()
    if name == 'mean-sharp':
        return (0.5 * neural + 0.5 * sharp).tocsr()
    if name == 'rare-sharp':
        # A bounded addition, never a learned gate. Counts are training-only.
        weight = np.where(counts <= 20, 1.0, np.where(counts <= 100, .5, .25))
        return neural.maximum(sharp.multiply(weight)).tocsr()
    if name == 'max-all':
        return neural.maximum(sharp).maximum(embedding).tocsr()
    if name == 'fallback':
        out = sp.csr_matrix(neural.shape, dtype=np.float32)
        for k in range(3):
            mask = (namespaces == k).astype(np.float32)
            h = sharp.multiply(mask).tocsr()
            h.eliminate_zeros()
            missing = (h.getnnz(axis=1) == 0).astype(np.float32)
            out += h + neural.multiply(mask).multiply(missing[:, None])
        return out.tocsr()
    raise ValueError(name)


def choose(calibration, baseline, min_delta):
    # Rank on calibration only. Independent screen may reject, never choose a runner-up.
    best = max(calibration, key=lambda n: (calibration[n]['mean_fixed_f'], n == baseline))
    if calibration[best]['mean_fixed_f'] < calibration[baseline]['mean_fixed_f'] + min_delta:
        return baseline
    return best


def group_split(rows, seed=17):
    groups = sorted({r['group'] for r in rows})
    if len(groups) < 2:
        raise ValueError('At least two independent development groups required')
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    first = set(groups[:len(groups)//2])
    return (np.array([i for i,r in enumerate(rows) if r['group'] in first]),
            np.array([i for i,r in enumerate(rows) if r['group'] not in first]))
