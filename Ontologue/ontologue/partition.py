import json
from dataclasses import replace
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from .data import split_development
from .util import log, write_json


class Cohorts:
    names = ('train', 'early', 'route', 'calibrate', 'audit')

    @classmethod
    def build(cls, rows, config, work):
        if config['method'] == 'fixture':
            manifest = json.loads(Path(config['manifest']).read_text())
            splits = {name: [] for name in cls.names}
            for row in rows:
                item = manifest[row.accession]
                splits[item['cohort']].append(replace(row, group=item['group']))
        else:
            train, remaining = split_development(rows, config, work)
            splits = {'train': train}
            for i, name in enumerate(cls.names[1:-1]):
                groups = [p.group for p in remaining]
                ix, iy = next(GroupShuffleSplit(n_splits=1, test_size=(3-i)/(4-i),
                    random_state=config['seed']+i+1).split(remaining, groups=groups))
                splits[name] = [remaining[j] for j in ix]
                remaining = [remaining[j] for j in iy]
            splits['audit'] = remaining
        cls.validate(splits)
        write_json(work/'splits.json', {name: [{'id':p.accession,'group':p.group} for p in rs]
                                      for name,rs in splits.items()})
        return splits

    @classmethod
    def validate(cls, splits):
        seen = [set(), set(), set()]
        for name in cls.names:
            rows = splits[name]
            if not rows:
                raise ValueError(f'Empty cohort {name}')
            for previous, values in zip(seen, ({p.accession for p in rows},
                    {p.sequence for p in rows}, {p.group for p in rows})):
                if previous & values:
                    raise ValueError(f'Cross-cohort overlap: {name}')
                previous.update(values)
            log(f'[cohort:{name}] proteins={len(rows):,}, groups={len({p.group for p in rows}):,}')

    @classmethod
    def restore(cls, rows, path):
        index = {p.accession:p for p in rows}
        splits = {k:[replace(index[r['id']],group=r['group']) for r in v]
                  for k,v in json.loads(Path(path).read_text()).items()}
        cls.validate(splits)
        return splits


def query_groups(rows,config,work):
    """Independent test-set cluster labels for paired bootstrap, not model inputs."""
    import subprocess
    from .data import fasta
    path=work/'bootstrap_query.fasta'; prefix=work/'bootstrap_clusters'
    fasta(path,rows)
    command=['mmseqs','easy-cluster',str(path),str(prefix),str(work/'bootstrap_tmp'),
             '--min-seq-id',str(config['identity']),'-c',str(config['coverage']),
             '--cov-mode','0','--cluster-mode','1','--threads',str(config['threads'])]
    log(f'[bootstrap] command={command}'); subprocess.run(command,check=True)
    groups={}
    with Path(str(prefix)+'_cluster.tsv').open() as stream:
        for line in stream:
            representative,member=line.rstrip().split('\t')
            if member in groups:
                raise ValueError('Repeated external cluster member')
            groups[member]=representative
    if set(groups)!={p.key for p in rows}:
        raise ValueError('Incomplete external cluster map')
    result=np.array([groups[p.key] for p in rows])
    log(f'[bootstrap] after query groups={len(set(result)):,}, proteins={len(rows):,}')
    return result
