"""Identity-sharpened reference transfer (PFA T5_k50_g0_na formula)."""
from collections import defaultdict
from pathlib import Path
import math
import subprocess
import numpy as np
from .io import write_fasta, table, log


class SharpTransfer:
    def __init__(self, references, ontology, terms):
        self.refs={r['protein_id']:r for r in references}; self.go=ontology
        self.terms={t:i for i,t in enumerate(terms)}
        self.aspect_labels={p:{a:[self.terms[t] for t in r['labels'] if self.go.aspect[t]==a] for a in set(self.go.aspect.values())} for p,r in self.refs.items()}

    def vote(self,queries,hits):
        qmap={r['protein_id']:i for i,r in enumerate(queries)}
        groups=defaultdict(dict)
        for q,h,identity,bits in table(hits,4):
            if q not in qmap or h not in self.refs: raise ValueError('Alignment outside matched reference/query cohort')
            if q==h: continue
            s,b=float(identity),float(bits)
            if not math.isfinite(s) or not math.isfinite(b) or not 0<=s<=100 or b<=0: raise ValueError('Invalid alignment')
            if h not in groups[q] or b>groups[q][h][1]: groups[q][h]=(s,b)
        out=np.zeros((len(queries),len(self.terms)),np.float32)
        for q,records in groups.items():
            best=sorted(records.items(),key=lambda p:(-p[1][1],p[0]))[:50]
            top=max(s for _,(s,b) in best); weights=[b*math.exp((s-top)/5.) for _,(s,b) in best]
            for a in set(self.go.aspect.values()):
                total=sum(w for (p,_),w in zip(best,weights) if self.aspect_labels[p][a])
                if total:
                    for (p,_),w in zip(best,weights):
                        out[qmap[q],self.aspect_labels[p][a]]+=w/total
        log(f'[sharp-KNN] before queries={len(queries):,} references={len(self.refs):,}; after hit_queries={len(groups):,} nonzero={np.count_nonzero(out):,}')
        return np.clip(out,0,1)

    def search(self,queries,out,threads):
        out.mkdir(parents=True,exist_ok=False)
        write_fasta(out/'reference.fasta',{p:r['sequence'] for p,r in self.refs.items()})
        write_fasta(out/'query.fasta',{r['protein_id']:r['sequence'] for r in queries})
        db=out/'reference'; hits=out/'hits.tsv'
        for cmd in [['diamond','makedb','--in',str(out/'reference.fasta'),'--db',str(db),'--threads',str(threads)],['diamond','blastp','--query',str(out/'query.fasta'),'--db',str(db),'--out',str(hits),'--more-sensitive','--evalue','0.001','--max-target-seqs','51','--max-hsps','1','--threads',str(threads),'--outfmt','6','qseqid','sseqid','pident','bitscore']]:
            log('[diamond] '+' '.join(cmd)); subprocess.run(cmd,check=True)
        return self.vote(queries,hits)
