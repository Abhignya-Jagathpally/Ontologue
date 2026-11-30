import json
from pathlib import Path
import hashlib
from .util import log, digest

FIELDS = {'residue_contact_map','residue_distance_matrix','residue_conservation_scores','active_site_positions','ligand_binding_residues'}


class EvidenceTable:
    """Join precomputed, versioned evidence on accession and exact sequence hash."""
    def __init__(self, specifications, cutoff):
        self.specifications = specifications
        self.cutoff = cutoff

    def join(self, proteins, output):
        proteins_by_id = {p.accession:p for p in proteins}
        merged = {p.accession:{} for p in proteins}
        coverage = {}
        for spec in self.specifications:
            name = spec['field']
            if name not in FIELDS or name in coverage:
                raise ValueError(f'Invalid or repeated evidence field {name}')
            path = Path(spec['path'])
            log(f'[evidence] before {name}: {len(proteins):,} proteins; file={path}; sha256={digest(path)}')
            stats = {'matched':0,'not_in_cohort':0,'sequence_mismatch':0,'post_cutoff':0,'missing':0}
            seen = set()
            for line in path.read_text().splitlines():
                row = json.loads(line)
                acc = row['protein_id']
                if acc not in proteins_by_id:
                    stats['not_in_cohort'] += 1
                    continue
                if acc in seen:
                    raise ValueError(f'Duplicate evidence for {acc}: {name}')
                seen.add(acc)
                protein = proteins_by_id[acc]
                if row['sequence_sha256'] != hashlib.sha256(protein.sequence.encode()).hexdigest():
                    stats['sequence_mismatch'] += 1
                    continue
                if row['release_date'] > self.cutoff:
                    stats['post_cutoff'] += 1
                    continue
                if not row.get('source') or not row.get('release'):
                    raise ValueError('Missing source provenance')
                value = row.get('value')
                if value is None:
                    continue
                if name.endswith('_positions') or name=='ligand_binding_residues':
                    if not isinstance(value,list) or any(not isinstance(i,int) or not 1<=i<=len(protein.sequence) for i in value):
                        raise ValueError(f'Invalid 1-based residue coordinates for {acc}')
                if name=='residue_conservation_scores' and len(value)!=len(protein.sequence):
                    raise ValueError(f'Conservation coordinate mismatch for {acc}')
                if name in ('residue_contact_map','residue_distance_matrix'):
                    if not isinstance(value,dict) or value.get('shape')!=[len(protein.sequence)]*2:
                        raise ValueError(f'Structure shape mismatch for {acc}')
                    matrix = Path(value['path'])
                    if not matrix.is_absolute():
                        matrix = path.parent/matrix
                    if digest(matrix)!=value['sha256']:
                        raise ValueError(f'Structure file hash mismatch for {acc}')
                    value = dict(value,path=str(matrix.resolve()))
                merged[acc][name] = {'value':value,'source':row['source'],'release':row['release'],'release_date':row['release_date']}
                stats['matched'] += 1
            stats['missing'] = len(proteins)-stats['matched']
            coverage[name] = stats
            log(f'[evidence] after {name}: {stats}')
        with open(output,'w') as out:
            for acc,features in merged.items():
                out.write(json.dumps({'protein_id':acc,**{name:features.get(name) for name in sorted(FIELDS)}})+'\n')
        log(f'[evidence] wrote {len(merged):,} rows; absent fields are null, not negative labels')
        return coverage
