import subprocess
from collections import defaultdict
import numpy as np
from .data import fasta
from .util import log


class HomologyTransfer:
    def __init__(self, vocabulary, references, config, work):
        self.vocab, self.references, self.config, self.work = vocabulary, references, config, work
        self.ref = {p.key: p for p in references}
        self.ref_labels = {p.key: vocabulary.labels(p.labels) for p in references}
        self.aspect_indices = {a: np.flatnonzero(vocabulary.aspects == a) for a in set(vocabulary.aspects)}
        self.frequency = np.zeros(len(vocabulary.terms), np.float32)
        for labels in self.ref_labels.values():
            self.frequency[labels] += 1
        self.frequency /= len(references)
        if config['method'] == 'diamond':
            path = work/'reference.fasta'
            fasta(path, references)
            self.database = work/'reference'
            cmd = ['diamond','makedb','--in',str(path),'-d',str(self.database),'--threads',str(config['threads'])]
            log(f'[retrieval] building database {cmd}')
            subprocess.run(cmd, check=True)

    def hits(self, queries, name):
        hits = defaultdict(list)
        if self.config['method'] == 'fixture':
            for q in queries:
                for r in self.references:
                    if len(q.sequence) != len(r.sequence):
                        continue
                    identity = 100 * sum(a==b for a,b in zip(q.sequence,r.sequence))/len(q.sequence)
                    if identity >= 25:
                        hits[q.key].append((r.key, identity, identity,1.,1.))
        else:
            inp, out = self.work/f'{name}.fasta', self.work/f'{name}.hits.tsv'
            fasta(inp, queries)
            cmd = ['diamond','blastp','-q',str(inp),'-d',str(self.database),'-o',str(out),'--more-sensitive','-e','0.001','--max-target-seqs','50','--threads',str(self.config['threads']),'--outfmt','6','qseqid','sseqid','pident','bitscore','qcovhsp','scovhsp']
            log(f'[retrieval] search {cmd}')
            subprocess.run(cmd, check=True)
            for line in open(out):
                q,r,i,b,qc,sc = line.rstrip().split('\t')
                hits[q].append((r,float(i),float(b),float(qc)/100,float(sc)/100))
        return hits

    def predict(self, queries, name):
        log(f'[retrieval:{name}] before queries={len(queries):,}, references={len(self.references):,}')
        hits = self.hits(queries,name)
        out = np.zeros((len(queries),len(self.vocab.terms)),np.float32)
        identity = np.full(len(queries),-1.,np.float32)
        coverage = np.zeros(len(queries),np.float32)
        for i,q in enumerate(queries):
            unique = {}
            for hit in hits[q.key]:
                if hit[0] not in unique or hit[2] > unique[hit[0]][2]:
                    unique[hit[0]] = hit
            best = sorted(unique.values(), key=lambda h:(-h[2],h[0]))[:50]
            if not best:
                continue
            identity[i] = max(h[1] for h in best)/100
            coverage[i] = max(min(h[3],h[4]) for h in best if h[1]/100 >= identity[i]-1e-6)
            denom = dict.fromkeys(self.aspect_indices,0.)
            for ref,ident,bits,_,_ in best:
                w = bits*np.exp((ident-100*identity[i])/5.)
                labels = self.ref_labels[ref]
                if not labels:
                    continue
                out[i,labels] += w
                for aspect in set(self.vocab.aspects[labels]):
                    denom[aspect] += w
            for aspect, indices in self.aspect_indices.items():
                if denom[aspect]:
                    out[i,indices] /= denom[aspect]
        out = self.vocab.propagate(out)
        log(f'[retrieval:{name}] after shape={out.shape}, no_hit={int((identity<0).sum())}, max={out.max():.4f}, violations={self.vocab.violations(out)}')
        return out, identity, coverage
