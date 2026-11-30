from collections import defaultdict
from dataclasses import dataclass
import subprocess
import numpy as np
from .data import fasta
from .util import log


@dataclass(frozen=True)
class Hit:
    target: str
    identity: float
    bits: float
    query_coverage: float
    subject_coverage: float


@dataclass
class EvolutionaryEvidence:
    scores: np.ndarray
    summary: np.ndarray
    identity: np.ndarray
    coverage: np.ndarray

    # Aspect features: identity, query coverage, subject coverage, log hits,
    # effective independent vote count proxy, top weight fraction, log bitscore.
    feature_names = ('identity','qcov','scov','log_hits','effective_hits','top_weight','log_bits')


class HomologyTransfer:
    def __init__(self, vocab, references, config, work):
        self.vocab, self.config, self.work = vocab, config, work
        self.references = references
        self.labels = {p.key: np.array(vocab.labels(p.labels), dtype=np.int64) for p in references}
        self.aspects = sorted(set(vocab.aspects))
        self.columns = [np.flatnonzero(vocab.aspects == a) for a in self.aspects]
        self.aspect_index = {a:i for i,a in enumerate(self.aspects)}
        self.ref_aspects = {key: sorted({self.aspect_index[a] for a in vocab.aspects[ls]})
                            for key,ls in self.labels.items()}
        self.frequency = np.zeros(len(vocab.terms), np.float32)
        for ls in self.labels.values():
            self.frequency[ls] += 1
        self.frequency /= len(references)
        self.reference = {p.key:p for p in references}
        log(f'[homology] reference proteins={len(references):,}, terms={len(vocab.terms):,}')
        if config['method']=='diamond':
            self.database = work/'reference'
            path = work/'reference.fasta'
            fasta(path,references)
            self.run(['diamond','makedb','--in',str(path),'-d',str(self.database),'--threads',str(config['threads'])])

    @staticmethod
    def run(command):
        log(f'[homology] command={command}')
        subprocess.run(command,check=True)

    def search(self, queries, name):
        log(f'[homology:{name}] search before queries={len(queries):,}')
        hits = defaultdict(list)
        if self.config['method']=='fixture':
            for q in queries:
                for r in self.references:
                    if len(q.sequence)!=len(r.sequence):
                        continue
                    identity = sum(a==b for a,b in zip(q.sequence,r.sequence))/len(q.sequence)
                    if identity >= self.config.get('fixture_min_identity',.25):
                        hits[q.key].append(Hit(r.key,identity,identity*len(q.sequence),1.,1.))
        else:
            query, out = self.work/f'{name}.fasta', self.work/f'{name}.hits.tsv'
            fasta(query,queries)
            self.run(['diamond','blastp','-q',str(query),'-d',str(self.database),'-o',str(out),
                      '--more-sensitive','-e',str(self.config['evalue']),'--max-target-seqs',str(self.config['top_k']),
                      '--threads',str(self.config['threads']),'--outfmt','6','qseqid','sseqid','pident',
                      'bitscore','qcovhsp','scovhsp'])
            with out.open() as stream:
                for line in stream:
                    q,r,i,b,qc,sc = line.rstrip().split('\t')
                    hits[q].append(Hit(r,float(i)/100,float(b),float(qc)/100,float(sc)/100))
        result = {}
        for q in queries:
            unique = {}
            for hit in hits[q.key]:
                if hit.target not in self.reference or hit.bits <= 0 or not all(0<=x<=1 for x in (hit.identity,hit.query_coverage,hit.subject_coverage)):
                    raise ValueError('Invalid homology hit')
                if hit.target not in unique or unique[hit.target].bits < hit.bits:
                    unique[hit.target] = hit
            result[q.key] = sorted(unique.values(),key=lambda h:(-h.bits,h.target))[:self.config['top_k']]
        log(f'[homology:{name}] search after hits={sum(map(len,result.values())):,}, no_hit={sum(not v for v in result.values()):,}')
        return result

    def transfer(self, queries, hits, name, max_identity=1.):
        n, t = len(queries), len(self.vocab.terms)
        scores = np.zeros((n,t),np.float32)
        summary = np.zeros((n,len(self.aspects),len(EvolutionaryEvidence.feature_names)),np.float32)
        identity = np.full(n,-1.,np.float32); coverage = np.zeros(n,np.float32)
        for i,q in enumerate(queries):
            hs = [h for h in hits[q.key] if h.identity <= max_identity]
            if not hs:
                continue
            top = max(hs,key=lambda h:(h.identity,min(h.query_coverage,h.subject_coverage)))
            identity[i],coverage[i] = top.identity,min(top.query_coverage,top.subject_coverage)
            # Preserve original HiGO-R2 vote up to floating-point precision. Rescale
            # separately per aspect to avoid underflow; the ratio is unchanged.
            for a,cols in enumerate(self.columns):
                annotated = [h for h in hs if a in self.ref_aspects[h.target]]
                if not annotated:
                    continue
                best = max(annotated,key=lambda h:(h.identity,min(h.query_coverage,h.subject_coverage)))
                w = np.array([h.bits*np.exp((h.identity-best.identity)/self.config['identity_temperature']) for h in annotated],np.float64)
                w /= w.sum()
                for hit,weight in zip(annotated,w):
                    ls = self.labels[hit.target]
                    ls = ls[self.vocab.aspects[ls]==self.aspects[a]]
                    scores[i,ls] += weight
                summary[i,a] = (best.identity,best.query_coverage,best.subject_coverage,
                    np.log1p(len(w))/np.log1p(self.config['top_k']),
                    1/(np.square(w).sum()*self.config['top_k']),w.max(),np.log1p(best.bits)/10)
        scores = self.vocab.propagate(np.clip(scores,0,1))
        log(f'[homology:{name}] scores={scores.shape}, no_hit={int((identity<0).sum())}, aspect_missing={int((summary[:,:,3]==0).sum())}')
        return EvolutionaryEvidence(scores,summary,identity,coverage)
