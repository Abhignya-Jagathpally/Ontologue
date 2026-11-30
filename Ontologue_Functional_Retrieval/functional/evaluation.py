from collections import defaultdict
import numpy as np


class CandidateAudit:
    def __init__(self, vocab, ia, budgets):
        self.vocab, self.ia, self.budgets = vocab, ia, budgets
        self.records = defaultdict(list)

    def update(self, models, truth, homology, rows, bins):
        for a in sorted(set(self.vocab.aspects)):
            c = np.flatnonzero(self.vocab.aspects == a)
            for i, p in enumerate(rows):
                y = truth[i, c].astype(bool)
                if not y.any():
                    continue
                missing = y & (homology[i, c] <= 0)
                w = self.ia[c]
                for k in self.budgets:
                    for name, score in models.items():
                        s = score[i, c]
                        # Deterministic tie-break by vocabulary order; never rank zero support.
                        order = np.lexsort((c, -s))[:k]
                        order = order[s[order] > 0]
                        hit = int(y[order].sum())
                        self.records[(a, k, name)].append((p.group, bins[i], hit / y.sum(),
                            hit / len(order) if len(order) else 0., float(w[order][y[order]].sum()), float(w[y].sum()),
                            int(missing[order].sum()), int(missing.sum()), len(order)))

    @staticmethod
    def summary(rows):
        a = np.array([r[2:] for r in rows], dtype=float)
        def ratio(i,j):
            return float(a[:,i].sum()/a[:,j].sum()) if a[:,j].sum() else None
        return {'proteins':len(rows), 'mean_observed_recall':float(a[:,0].mean()),
                'mean_observed_precision':float(a[:,1].mean()), 'ia_weighted_micro_recall':ratio(2,3),
                'unsupported_positive_recall':ratio(4,5), 'unsupported_positive_pairs':int(a[:,5].sum()),
                'mean_candidate_count':float(a[:,6].mean())}

    def report(self):
        out = {}
        for (a,k,name), rows in self.records.items():
            by_bin = {b:self.summary([r for r in rows if r[1]==b]) for b in sorted({r[1] for r in rows})}
            out.setdefault(a,{}).setdefault(str(k),{})[name] = {'all':self.summary(rows), 'identity_bins':by_bin}
        return out

    def paired(self, repeats, seed):
        result = {}
        for (a,k,name), rows in self.records.items():
            if name == 'homology':
                continue
            base = self.records[(a,k,'homology')]
            if len(rows)!=len(base) or any(r[:2]!=b[:2] for r,b in zip(rows,base)):
                raise ValueError('Unpaired evaluation rows')
            for scope in ['all', 'remote_or_no_hit']:
                clusters = defaultdict(lambda: [0.,0])
                for r,b in zip(rows,base):
                    if scope != 'all' and r[1] not in ('no_hit','remote_0_30','remote_30_50'):
                        continue
                    clusters[r[0]][0] += r[2]-b[2]; clusters[r[0]][1] += 1
                if not clusters:
                    continue
                vals = np.array(list(clusters.values()))
                rng = np.random.default_rng(seed)
                estimates = []
                for _ in range(repeats):
                    draw = vals[rng.integers(len(vals),size=len(vals))].sum(0)
                    estimates.append(draw[0]/draw[1])
                result.setdefault(a,{}).setdefault(str(k),{}).setdefault(name,{})[scope] = {
                    'delta_mean_observed_recall':float(vals[:,0].sum()/vals[:,1].sum()),
                    'ci95':np.quantile(estimates,[.025,.975]).tolist() if len(vals)>=2 else None,
                    'clusters':len(vals), 'proteins':int(vals[:,1].sum())}
        return result
