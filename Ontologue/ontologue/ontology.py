from collections import defaultdict, deque
from pathlib import Path
import numpy as np
from .util import log

ROOTS = {'GO:0003674', 'GO:0008150', 'GO:0005575'}


class Ontology:
    def __init__(self, path):
        self.parents, self.namespace, self.name, self.alias = {}, {}, {}, {}
        block = None
        def commit(b):
            if not b or 'id' not in b or b.get('is_obsolete') == ['true']:
                return
            term = b['id'][0]
            if 'namespace' not in b:
                return
            self.namespace[term] = b['namespace'][0]
            self.name[term] = b.get('name', [term])[0]
            parents = [v.split()[0] for v in b.get('is_a', [])]
            parents += [v.split()[1] for v in b.get('relationship', []) if v.startswith('part_of ')]
            self.parents[term] = parents
            for alias in b.get('alt_id', []):
                self.alias[alias] = term
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line.startswith('['):
                commit(block)
                block = defaultdict(list) if line == '[Term]' else None
            elif block is not None and ': ' in line:
                k, v = line.split(': ', 1)
                block[k].append(v)
        commit(block)
        for child, parents in self.parents.items():
            self.parents[child] = sorted({p for p in parents if p in self.namespace and self.namespace[p] == self.namespace[child]})
        incoming = dict.fromkeys(self.parents, 0)
        for parents in self.parents.values():
            for p in parents:
                incoming[p] += 1
        queue = deque(sorted(t for t, n in incoming.items() if n == 0))
        self.order = []
        while queue:
            child = queue.popleft()
            self.order.append(child)
            for p in self.parents[child]:
                incoming[p] -= 1
                if incoming[p] == 0:
                    queue.append(p)
        if len(self.order) != len(self.parents):
            raise ValueError('GO contains a cycle')
        log(f'[ontology] {len(self.parents):,} terms, {sum(map(len,self.parents.values())):,} safe same-aspect edges')

    def canonical(self, term):
        return self.alias.get(term, term)

    def closure(self, terms):
        result, stack = set(), [self.canonical(t) for t in terms]
        while stack:
            t = stack.pop()
            if t in self.parents and t not in result:
                result.add(t)
                stack.extend(self.parents[t])
        return result - ROOTS


class Vocabulary:
    def __init__(self, ontology, labels):
        self.terms = sorted(set().union(*labels) - ROOTS)
        if not self.terms:
            raise ValueError('Empty training vocabulary')
        self.index = {t: i for i, t in enumerate(self.terms)}
        self.aspects = np.array([ontology.namespace[t] for t in self.terms])
        self.edges = [(self.index[c], self.index[p]) for c in ontology.order if c in self.index for p in ontology.parents[c] if p in self.index]
        log(f'[vocabulary] {len(self.terms):,} train-supported terms, {len(self.edges):,} edges')

    def labels(self, terms):
        return [self.index[t] for t in terms if t in self.index]

    def propagate(self, scores):
        scores = scores.copy()
        for c, p in self.edges:
            np.maximum(scores[..., p], scores[..., c], out=scores[..., p])
        return scores

    def violations(self, scores):
        return sum(int(np.sum(scores[..., c] > scores[..., p] + 1e-6)) for c, p in self.edges)
