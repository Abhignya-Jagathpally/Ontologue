"""Real DIAMOND HSPs, verified against the original protein sequences."""
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
import re
import tempfile
import subprocess
import numpy as np

AA = 'ACDEFGHIKLMNPQRSTVWY'
CODE = {a:i for i,a in enumerate(AA)}
FIELDS = 'qseqid sseqid pident bitscore qstart qend sstart send btop'.split()

@dataclass(frozen=True)
class Hit:
    reference: str
    identity: float
    bits: float
    qcov: float
    scov: float
    residues: np.ndarray


def _restore(token, original, kind, pid, pos):
    """Accept exact letters or DIAMOND soft-mask X; always keep the original residue."""
    token = token.upper()
    if token == '-' or token == original or token == 'X':
        return original
    raise ValueError(f'{kind} residue mismatch {pid}:{pos}')


def map_hsp(fields, queries, references):
    q,r,identity,bits,qs,qe,ss,se,qa,sa = fields
    x,y = queries[q],references[r]
    i,j = int(qs)-1,int(ss)-1
    if i<0 or j<0 or len(qa)!=len(sa) or not qa: raise ValueError('Invalid HSP')
    identity,bits=float(identity),float(bits)
    if not (0<=identity<=100 and np.isfinite(bits) and bits>0): raise ValueError('Invalid hit score')
    a=np.full(len(x),-1,np.int8); nq=ns=0
    for c,d in zip(qa.upper(),sa.upper()):
        if c==d=='-': raise ValueError('Double gap')
        if c!='-':
            if i>=len(x): raise ValueError(f'Query residue mismatch {q}:{i+1}')
            c=_restore(c,x[i],'Query',q,i+1); nq+=1
        if d!='-':
            if j>=len(y): raise ValueError(f'Reference residue mismatch {r}:{j+1}')
            d=_restore(d,y[j],'Reference',r,j+1); ns+=1
        if c!='-' and d!='-': a[i]=CODE.get(d,-1)
        i+=c!='-'; j+=d!='-'
    if i!=int(qe) or j!=int(se): raise ValueError('HSP endpoint mismatch')
    return q,Hit(r,identity,bits,nq/len(x),ns/len(y),a)


def map_btop(fields, queries, references):
    """Decode BLAST traceback against original sequences, not ungapped qseq/sseq.

    BTOP uses integer runs for identities and two symbols for substitutions
    or gaps. Ambiguous input residues are never used in functional profiles.

    DIAMOND soft-masking can emit X and can encode soft-masked stretches as
    identity runs even when the unmasked originals differ; residue letters are
    always taken from the original sequences.
    """
    q, r, identity, bits, qs, qe, ss, se, btop = fields
    x, y = queries[q], references[r]
    i, j = int(qs)-1, int(ss)-1
    if i < 0 or j < 0 or not btop:
        raise ValueError('Invalid BTOP start')
    tokens = re.findall(r'[0-9]+|[A-Za-z*\-]{2}', btop)
    if ''.join(tokens) != btop:
        raise ValueError(f'Invalid BTOP syntax: {btop}')
    qa, sa = [], []
    for token in tokens:
        if token.isdigit():
            n = int(token)
            if i+n > len(x) or j+n > len(y):
                raise ValueError('BTOP identity run exceeds sequence')
            # Soft-masked identity runs may cover differing originals; keep them.
            qa.append(x[i:i+n]); sa.append(y[j:j+n]); i += n; j += n
        else:
            c, d = token.upper()
            if c == d == '-':
                raise ValueError('BTOP double gap')
            if c != '-':
                if i >= len(x):
                    raise ValueError('BTOP query mismatch')
                c = _restore(c, x[i], 'BTOP query', q, i+1); i += 1
            if d != '-':
                if j >= len(y):
                    raise ValueError('BTOP subject mismatch')
                d = _restore(d, y[j], 'BTOP subject', r, j+1); j += 1
            qa.append(c); sa.append(d)
    if i != int(qe) or j != int(se):
        raise ValueError('BTOP endpoint mismatch')
    return map_hsp([q,r,identity,bits,qs,qe,ss,se,''.join(qa),''.join(sa)],queries,references)

class AlignmentSearch:
    def __init__(self,threads): self.threads=str(threads)
    @staticmethod
    def write(path, rows):
        with open(path,'w') as f:
            for k,s in sorted(rows.items()): f.write(f'>{k}\n{s}\n')
    def run(self,queries,references,folder):
        folder=Path(folder); folder.mkdir(); q=folder/'query.fasta'; r=folder/'ref.fasta'; db=folder/'ref'; out=folder/'hits.tsv'
        self.write(q,queries); self.write(r,references)
        # Default soft-masking kept so hit sets match the locked HiGO-R2 vote path.
        for cmd in [['diamond','makedb','--in',str(r),'--db',str(db),'--threads',self.threads],['diamond','blastp','--query',str(q),'--db',str(db),'--out',str(out),'--more-sensitive','--evalue','0.001','--max-target-seqs','51','--max-hsps','1','--threads',self.threads,'--outfmt','6',*FIELDS]]:
            print('[alignment]', ' '.join(cmd),flush=True); subprocess.run(cmd,check=True)
        return out
    def probe(self, parent):
        """Exercise the installed executable and real traceback before large work."""
        seq = 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQANLQDKPEM'
        queries = {'probe_query': seq}
        refs = {'probe_ref': seq[:18]+'GGG'+seq[18:]}
        with tempfile.TemporaryDirectory(prefix='diamond-probe-',dir=parent) as tmp:
            path = self.run(queries,refs,Path(tmp)/'search')
            hits = self.read(path,queries,refs)
            if not hits.get('probe_query'):
                raise RuntimeError('DIAMOND BTOP preflight did not return a hit')
            if not (hits['probe_query'][0].residues>=0).any():
                raise RuntimeError('DIAMOND BTOP preflight mapped no residues')
        print('[alignment] real DIAMOND traceback probe passed',flush=True)

    @staticmethod
    def read(path,queries,references):
        # DIAMOND groups query rows, but retaining the compact numeric HSPs also
        # handles unordered files. No accession labels enter this parser.
        by=defaultdict(dict)
        with open(path) as f:
            for line in f:
                if not line.endswith('\n'): raise ValueError('Truncated hit file')
                q,h=map_btop(line.rstrip('\n').split('\t'),queries,references)
                if q==h.reference: raise ValueError('Self hit in held-out cohort')
                if h.reference not in by[q] or h.bits>by[q][h.reference].bits: by[q][h.reference]=h
        return {q:sorted(h.values(),key=lambda x:(-x.bits,x.reference))[:50] for q,h in by.items()}
