import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMRanker


class CandidateRanker:
    """Observed-label ranking on a reference-only candidate union."""
    def __init__(self, config, vocab, frequency, ia):
        self.cfg, self.vocab = config, vocab
        self.frequency = np.asarray(frequency)
        self.ia = np.asarray(ia)
        depth = np.zeros(len(vocab.terms), dtype=np.float32)
        for child, parent in reversed(vocab.edges):
            depth[child] = max(depth[child], depth[parent] + 1)
        self.depth = depth
        self.aspects = sorted(set(vocab.aspects))
        self.columns = {a: np.flatnonzero(vocab.aspects == a) for a in self.aspects}
        self.models, self.calibrators = {}, {}
        self.feature_names = ["homology", "embedding", "difference", "minimum", "maximum", "has_homology", "has_embedding", "frequency", "IA", "depth", "log_length", "identity", "qcov", "scov", "log_hits", "effective_hits", "top_weight", "log_bits"]

    @staticmethod
    def top(score, count):
        idx = np.flatnonzero(score > 0)
        return idx[np.lexsort((idx, -score[idx]))[:count]]

    def features(self, homology, embedding, summary, length, aspect):
        cols = self.columns[aspect]
        r, q = homology[cols], embedding[cols]
        # Keep every nonzero homology term; cap only added embedding candidates.
        ix = np.union1d(np.flatnonzero(r > 0), self.top(q, self.cfg['embedding_candidates']))
        t = cols[ix]
        if not len(t):
            return t, np.empty((0, 18), np.float32)
        a, b = r[ix], q[ix]
        x = np.column_stack([a, b, a-b, np.minimum(a,b), np.maximum(a,b),
            (a>0).astype(float), (b>0).astype(float),
            np.log1p(self.frequency[t]*10000), self.ia[t], self.depth[t],
            np.full(len(t), np.log1p(length)), np.broadcast_to(summary, (len(t),7))])
        return t, x.astype(np.float32)

    def fit(self, examples):
        for aspect in self.aspects:
            records = examples[aspect]
            if not records:
                raise ValueError(f'No informative training groups: {aspect}')
            x = np.concatenate([r[0] for r in records]); y = np.concatenate([r[1] for r in records]); groups = [len(r[1]) for r in records]
            print(f'[rank:{aspect}] before groups={len(groups):,}, candidates={len(y):,}, observed_positives={y.sum():,}', flush=True)
            model = LGBMRanker(objective='lambdarank', n_estimators=self.cfg['trees'], learning_rate=self.cfg['lr'],
                num_leaves=self.cfg['leaves'], min_child_samples=self.cfg['min_child_samples'],
                reg_lambda=1., random_state=self.cfg['seed'], n_jobs=self.cfg['threads'], verbosity=-1,
                deterministic=True, force_col_wise=True)
            # Ranking target is observed annotation, not a verified biological negative.
            model.fit(x, y, group=groups, eval_at=[10,20], feature_name=self.feature_names)
            self.models[aspect] = model
            print(f'[rank:{aspect}] after trees={model.booster_.current_iteration()}', flush=True)

    def calibrate(self, examples):
        for a in self.aspects:
            rows = examples[a]
            x = np.concatenate([r[0] for r in rows]); y = np.concatenate([r[1] for r in rows])
            if np.unique(y).size != 2:
                raise ValueError(f'Calibration requires both observed labels: {a}')
            z = self.models[a].booster_.predict(x, num_threads=self.cfg["threads"])
            model = LogisticRegression(C=1., max_iter=200).fit(z[:,None], y)
            # Monotone map; reject a model whose calibration inverts ranking.
            if model.coef_[0,0] <= 0:
                raise ValueError(f'Nonmonotone calibration: {a}')
            self.calibrators[a] = (float(model.coef_[0,0]),float(model.intercept_[0]))
            print(f'[calibration:{a}] pairs={len(y):,} coefficients={self.calibrators[a]}', flush=True)

    def predict_batch(self, h, e, summary, lengths):
        out = np.zeros_like(h)
        for i,a in enumerate(self.aspects):
            records = [self.features(r,q,s[i],n,a) for r,q,s,n in zip(h,e,summary,lengths)]
            sizes = [len(t) for t,_ in records]
            if not sum(sizes):
                continue
            x = np.concatenate([f for _,f in records])
            slope, intercept = self.calibrators[a]
            scores = expit(slope*self.models[a].booster_.predict(x,num_threads=self.cfg['threads'])+intercept)
            offset = 0
            for j,((t,_),size) in enumerate(zip(records,sizes)):
                out[j,t] = scores[offset:offset+size]
                offset += size
        return self.vocab.propagate(out)
