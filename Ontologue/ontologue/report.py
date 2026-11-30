import subprocess
from pathlib import Path
import numpy as np
from .util import log


def weights(vocab, path):
    if not path:
        log('[metrics] unit weights; no official IA claim')
        return np.ones(len(vocab.terms),np.float64)
    ia = {}
    for line in Path(path).read_text().splitlines():
        row = line.split()
        if len(row)>=2 and row[0].startswith('GO:'):
            ia[row[0]] = float(row[1])
    if not ia or any(not np.isfinite(v) or v<0 for v in ia.values()):
        raise ValueError('Invalid IA file')
    log(f'[metrics] IA terms={len(ia):,}, supported={sum(t in ia for t in vocab.terms):,}/{len(vocab.terms):,}')
    missing=set(vocab.terms)-ia.keys()
    if missing:
        raise ValueError(f'IA missing {len(missing)} supported terms; align ontology and IA releases')
    return np.array([ia[t] for t in vocab.terms])


def export_predictions(path, proteins, vocab, scores):
    log(f'[export] before {path.name}: {scores.shape}')
    count=0
    with path.open('w') as out:
        for p,row in zip(proteins,scores):
            for j in np.flatnonzero(row>=.01):
                out.write(f'{p.accession}\t{vocab.terms[j]}\t{row[j]:.8f}\n')
                count+=1
    log(f'[export] after {path.name}: {count:,} records (scores >= 0.01)')


def official(config, work, proteins, ontology):
    truth = work/'truth.tsv'
    with truth.open('w') as out:
        for p in proteins:
            for term in sorted(ontology.closure(p.raw_labels)):
                out.write(f'{p.accession}\t{term}\n')
    cmd=['cafaeval',config['ontology'],str(work/'predictions'),str(truth),'-ia',config['ia'],'-norm','cafa','-prop','max','-no_orphans','-th_step','0.01','-threads',str(config['retrieval']['threads']),'-out_dir',str(work/'official')]
    log(f'[official] {cmd}')
    subprocess.run(cmd,check=True)
