from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
import torch


def labels(rows, vocab):
    indices, offsets = [], [0]
    for p in rows:
        indices.extend(sorted(vocab.labels(p.labels)))
        offsets.append(len(indices))
    return csr_matrix((np.ones(len(indices), np.float32), indices, offsets), shape=(len(rows), len(vocab.terms)))


class Neighbours:
    def __init__(self, reference, k, device, temperature, metric="cosine"):
        self.metric = metric
        if metric not in ("cosine", "euclidean"):
            raise ValueError("Unknown distance metric")
        self.reference = torch.as_tensor(reference, device=device)
        if metric == "cosine":
            self.reference = torch.nn.functional.normalize(self.reference, dim=1)
        self.k, self.device, self.temperature = min(k, len(reference)), device, temperature
        if self.k < 1 or temperature <= 0:
            raise ValueError('Invalid retrieval configuration')

    @torch.inference_mode()
    def search(self, query):
        x = torch.as_tensor(query, device=self.device)
        if self.metric == "cosine":
            x = torch.nn.functional.normalize(x, dim=1)
            similarities, ids = (x @ self.reference.T).topk(self.k, dim=1)
            weights = torch.softmax(similarities / self.temperature, dim=1)
        else:
            distances, ids = torch.cdist(x, self.reference).topk(self.k, dim=1, largest=False)
            inverse = distances.clamp_min(1e-6).reciprocal()
            weights = inverse / inverse.sum(1, keepdim=True)
        return ids.cpu().numpy(), weights.cpu().numpy()


class AnnotationVote:
    def __init__(self, reference_labels, vocab):
        self.y, self.vocab = reference_labels, vocab
        self.cols = [np.flatnonzero(vocab.aspects == a) for a in sorted(set(vocab.aspects))]
        self.available = np.stack([np.asarray(self.y[:, c].sum(1)).ravel() > 0 for c in self.cols], axis=1)

    def predict(self, ids, weights):
        p = np.zeros((len(ids), self.y.shape[1]), np.float32)
        for i, (ix, w) in enumerate(zip(ids, weights)):
            for a, cols in enumerate(self.cols):
                mask = self.available[ix, a]
                if mask.any():
                    v = w[mask] / w[mask].sum()
                    p[i, cols] = np.asarray(self.y[ix[mask]][:, cols].T @ v).ravel()
        return self.vocab.propagate(np.clip(p, 0, 1))


def read_hits(path, queries, references, hit_type, top_k):
    query_ids = {p.key for p in queries}
    reference_ids = {p.key for p in references}
    hits = defaultdict(dict)
    with open(path) as f:
        for line in f:
            q, h, identity, bits, qc, sc = line.rstrip().split('\t')
            if h not in reference_ids:
                raise ValueError(f'Non-training reference: {h}')
            if q not in query_ids:
                raise ValueError(f'Unknown query key: {q}')
            hit = hit_type(h, float(identity)/100, float(bits), float(qc)/100, float(sc)/100)
            if not np.isfinite([hit.identity,hit.bits,hit.query_coverage,hit.subject_coverage]).all() or hit.bits <= 0 or not all(0 <= v <= 1 for v in (hit.identity,hit.query_coverage,hit.subject_coverage)):
                raise ValueError('Invalid alignment values')
            if h not in hits[q] or hit.bits > hits[q][h].bits:
                hits[q][h] = hit
    return {q:sorted(hits[q].values(), key=lambda h:(-h.bits,h.target))[:top_k] for q in query_ids}
