import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .util import log, digest

GO = re.compile(r'GO:\d{7}')
AA = set('ACDEFGHIKLMNPQRSTVWYBXZJUO')


@dataclass(frozen=True)
class Protein:
    key: str
    accession: str
    sequence: str
    labels: frozenset
    raw_labels: frozenset
    group: str = ''


def read_records(spec):
    if 'path' in spec:
        log(f'[data] reading {spec["path"]}, sha256={digest(spec["path"])}')
        with open(spec['path']) as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset
    if not re.fullmatch(r'[0-9a-f]{40}', spec.get('revision', '')):
        raise ValueError('Pin the HF dataset to a full commit SHA')
    log(f'[data] loading {spec["repo"]}@{spec["revision"]} {spec["split"]}')
    return load_dataset(spec['repo'], split=spec['split'], revision=spec['revision'])


def load_proteins(spec, ontology, prefix):
    records = read_records(spec)
    log(f'[data:{prefix}] before cleaning rows={len(records):,}')
    proteins, rejected, seen = [], Counter(), set()
    for row in records:
        acc = str(row.get('protein_id') or '').strip()
        seq = str(row.get('sequence') or '').upper().strip()
        if not acc or not seq or not set(seq) <= AA:
            rejected['invalid_id_or_sequence'] += 1
            continue
        if acc in seen:
            raise ValueError(f'Duplicate accession {acc}; reconcile explicitly')
        seen.add(acc)
        if 'go_ids' not in row:
            raise ValueError('Missing required go_ids field')
        raw = frozenset(GO.findall(str(row['go_ids'])))
        labels = frozenset(ontology.closure(raw))
        if not labels:
            rejected['no_mapped_nonroot_labels'] += 1
            if prefix != 'external':
                continue
        proteins.append(Protein(f'{prefix}{len(proteins)}', acc, seq, labels, raw))
    if not proteins:
        raise ValueError(f'No valid {prefix} proteins')
    log(f'[data:{prefix}] after cleaning rows={len(proteins):,}, issues={dict(rejected)}, lengths={min(map(lambda p:len(p.sequence), proteins))}..{max(map(lambda p:len(p.sequence), proteins))}')
    return proteins


def fasta(path, proteins):
    with open(path, 'w') as out:
        for p in proteins:
            out.write(f'>{p.key}\n{p.sequence}\n')


def split_development(proteins, config, work):
    from dataclasses import replace
    from sklearn.model_selection import GroupShuffleSplit
    log(f'[split] before: {len(proteins):,} proteins')
    if config['method'] == 'fixture':
        groups = {p.key: str(i//2) for i,p in enumerate(proteins)}
    else:
        inp, prefix, tmp = work/'development.fasta', work/'clusters', work/'mmseqs_tmp'
        fasta(inp, proteins)
        # --single-step-clustering keeps connected-component mode (1) on current
        # MMseqs2 builds where linclust's align2clust rejects cluster-mode 1.
        command = ['mmseqs','easy-cluster',str(inp),str(prefix),str(tmp),'--min-seq-id',str(config['identity']),'-c',str(config['coverage']),'--cov-mode','0','--cluster-mode','1','--single-step-clustering','1','--threads',str(config['threads'])]
        log(f'[split] {command}')
        subprocess.run(command, check=True)
        groups = {}
        for line in Path(str(prefix)+'_cluster.tsv').read_text().splitlines():
            rep, member = line.rstrip().split('\t')
            if member in groups:
                raise ValueError('Duplicate cluster membership')
            groups[member] = rep
    if set(groups) != {p.key for p in proteins}:
        raise ValueError('Incomplete cluster map')
    # Identical sequences must never straddle a split, even if a clustering tool misses them.
    byseq = {}
    for p in proteins:
        if p.sequence in byseq and byseq[p.sequence] != groups[p.key]:
            raise ValueError('Identical sequence assigned to separate clusters')
        byseq[p.sequence] = groups[p.key]
    if config['method'] == 'fixture':
        groups = {p.key: byseq[p.sequence] for p in proteins}
    ix, iv = next(GroupShuffleSplit(n_splits=1,test_size=config['validation_fraction'],random_state=config['seed']).split(proteins,groups=[groups[p.key] for p in proteins]))
    train = [replace(proteins[i],group=groups[proteins[i].key]) for i in ix]
    val = [replace(proteins[i],group=groups[proteins[i].key]) for i in iv]
    assert not ({p.group for p in train} & {p.group for p in val})
    log(f'[split] after: train={len(train):,}, val={len(val):,}, clusters={len(set(groups.values())):,}')
    return train, val


def audit_overlap(reference, query):
    ids = {p.accession for p in reference}
    seq = {p.sequence for p in reference}
    counts = {'accession_overlap':sum(p.accession in ids for p in query),'exact_sequence_overlap':sum(p.sequence in seq for p in query),'query_rows':len(query)}
    log(f'[overlap] {counts}')
    return counts
