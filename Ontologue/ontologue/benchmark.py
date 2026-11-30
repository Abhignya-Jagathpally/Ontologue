from pathlib import Path
import numpy as np
from .util import log


def load_comparator(spec,rows,vocab,ontology):
    path=Path(spec['path']); index={p.accession:i for i,p in enumerate(rows)}
    score=np.zeros((len(rows),len(vocab.terms)),np.float32)
    seen=set(); unknown_ids=0; out_of_vocab=0
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            acc,term,value=line.rstrip().split('\t'); p=float(value)
            if not np.isfinite(p) or not 0<=p<=1:
                raise ValueError(f'Invalid score in {path}')
            if acc not in index:
                unknown_ids+=1; continue
            seen.add(acc); canonical=ontology.canonical(term)
            if canonical not in vocab.index:
                out_of_vocab+=1
            for parent in ontology.closure([canonical]):
                if parent in vocab.index:
                    i,j=index[acc],vocab.index[parent]; score[i,j]=max(score[i,j],p)
    if not seen:
        raise ValueError(f'No matched proteins in {path}')
    log(f'[comparator:{spec["name"]}] proteins_with_predictions={len(seen)}/{len(rows)}, unknown_ids={unknown_ids}, out_of_vocab_lines={out_of_vocab}')
    return score
