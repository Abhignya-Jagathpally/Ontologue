#!/usr/bin/env python3
"""Extract exact-sequence archival evidence for the existing Unified data pipeline."""
import argparse
from collections import Counter
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
import re

from Bio import SwissProt
from Bio.SeqFeature import ExactPosition
import yaml


def log(message):
    print(message, flush=True)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def reader(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def seqhash(seq):
    return hashlib.sha256(seq.encode()).hexdigest()


def load_fasta(path):
    records = {}
    key = None
    with reader(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                key = line[1:].split()[0]
                if key in records:
                    raise ValueError(f'Duplicate accession {key}')
                records[key] = ''
            elif key is None:
                raise ValueError('Invalid FASTA')
            else:
                records[key] += line.upper()
    if not records or any(not s for s in records.values()):
        raise ValueError('Empty FASTA or sequence')
    return records


def experimental_sites(record):
    """Conservative subset: singleton, canonical, exact, ECO:0000269 + PubMed."""
    positions = {'active_site_positions': set(), 'ligand_binding_residues': set()}
    evidence = []
    kinds = {'ACT_SITE': 'active_site_positions', 'BINDING': 'ligand_binding_residues'}
    for feature in record.features:
        if feature.type not in kinds or feature.location is None:
            continue
        loc = feature.location
        if loc.ref is not None or type(loc.start) is not ExactPosition or type(loc.end) is not ExactPosition:
            continue
        i, j = int(loc.start), int(loc.end)
        if j != i + 1 or not 0 <= i < j <= len(record.sequence):
            continue
        annotation = feature.qualifiers.get('evidence', '')
        if isinstance(annotation, list):
            annotation = ','.join(annotation)
        refs = re.findall(r'ECO:0000269\|PubMed:(\d+)', annotation)
        if not refs:
            continue
        positions[kinds[feature.type]].add(j)
        evidence.append({'type': feature.type, 'position': j, 'pubmed': sorted(set(refs))})
    return {k: sorted(v) for k, v in positions.items()}, evidence


def extract(base, partitions, dat_paths, out):
    stats = Counter()
    matched = set()
    with open(out / 'matched.fasta', 'w') as fasta, open(out / 'sites.jsonl', 'w') as sites:
        for path in dat_paths:
            log(f'[archive] scanning {path}')
            with reader(path) as handle:
                for record in SwissProt.parse(handle):
                    stats['archive_entries'] += 1
                    # Primary accession only: do not guess aliases or isoforms.
                    p = record.accessions[0]
                    if p not in base:
                        continue
                    stats['accession_matches'] += 1
                    if record.sequence != base[p]:
                        stats['sequence_mismatches'] += 1
                        continue
                    if p in matched:
                        raise ValueError(f'Duplicate matched archive record: {p}')
                    matched.add(p)
                    fasta.write(f'>{p}\n{record.sequence}\n')
                    stats[f'matched_{partitions[p]}'] += 1
                    if partitions[p] != 'train':
                        continue
                    payload, evidence = experimental_sites(record)
                    if not evidence:
                        continue
                    row = {'protein_id': p, 'sequence_sha256': seqhash(record.sequence),
                           'reference': {'uniprot': p, 'features': evidence}, 'payload': payload}
                    sites.write(json.dumps(row, separators=(',', ':')) + '\n')
                    stats['site_proteins_train'] += 1
                    for key, values in payload.items():
                        stats[key] += len(values)
            log(f'[archive] cumulative {dict(stats)}')
    return matched, stats


def filter_gaf(path, matched, output, cutoff):
    counts = Counter()
    with reader(path) as source, gzip.open(output, 'wt') as target:
        for line in source:
            if line.startswith('!'):
                target.write(line)
                continue
            cols = line.rstrip('\r\n').split('\t')
            if len(cols) != 17:
                raise ValueError('Expected GAF 2.x with 17 columns')
            if cols[0] != 'UniProtKB' or cols[1] not in matched:
                continue
            counts['matched_rows'] += 1
            d = date(int(cols[13][:4]), int(cols[13][4:6]), int(cols[13][6:8]))
            if d > cutoff:
                counts['post_cutoff_excluded'] += 1
                continue
            target.write(line if line.endswith('\n') else line + '\n')
            counts['retained_rows'] += 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--uniprot', nargs='+', required=True, help='Archived UniProt flat files (.dat or .dat.gz)')
    p.add_argument('--uniprot-release', required=True, help='Verified release date YYYY-MM-DD')
    p.add_argument('--uniprot-source', required=True, help='Original archive URL/release identifier')
    p.add_argument('--gaf', required=True)
    p.add_argument('--gaf-release', required=True)
    p.add_argument('--gaf-source', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    c = cfg['data']; cutoff = date.fromisoformat(c['cutoff'])
    for release in (a.uniprot_release, a.gaf_release):
        if date.fromisoformat(release) > cutoff:
            raise ValueError(f'Archive release {release} exceeds cutoff {cutoff}')
    lock_path = Path(c['split_lock']); lock = json.loads(lock_path.read_text())
    base_path = lock_path.parent / 'base.fasta'; part_path = Path(c['partitions'])
    for path, key in ((base_path, 'base.fasta'), (part_path, 'partitions.tsv')):
        if digest(path) != lock[key]:
            raise ValueError(f'Changed locked input: {path}')
    base = load_fasta(base_path); partitions = {}
    with open(part_path) as handle:
        for line in handle:
            protein, _, part = line.rstrip('\n').split('\t')
            if protein in partitions or part not in {'train', 'validation', 'audit'}:
                raise ValueError(f'Invalid partition {protein}')
            partitions[protein] = part
    if set(base) != set(partitions):
        raise ValueError('Partition/base mismatch')
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    log(f'[input] locked accessions={len(base):,}; cutoff={cutoff}')
    input_hashes = {str(Path(x).resolve()): digest(x) for x in [*a.uniprot, a.gaf]}
    matched, stats = extract(base, partitions, a.uniprot, out)
    gaf_path = out / 'matched.gaf.gz'
    gaf_stats = filter_gaf(a.gaf, matched, gaf_path, min(cutoff, date.fromisoformat(a.gaf_release)))
    report = {'cutoff': str(cutoff), 'source_identifiers': {'uniprot': a.uniprot_source, 'gaf': a.gaf_source},
              'release_dates': {'uniprot': a.uniprot_release, 'gaf': a.gaf_release}, 'base_count': len(base),
              'archive_counts': dict(stats), 'gaf_counts': dict(gaf_stats),
              'input_sha256': input_hashes,
              'output_sha256': {x: digest(out / x) for x in ('matched.fasta', 'sites.jsonl', 'matched.gaf.gz')},
              'limitations': ['Archive source authenticity and dates are supplied by operator; hashes lock bytes, not authenticity.',
                              'Primary canonical accession and exact sequence only; no alias or isoform remapping.',
                              'UniProt experimental sites are not a reproduction of M-CSA or BioLiP2.',
                              'Site supervision only; structures and conservation still require acquisition.']}
    (out / 'archive_report.json').write_text(json.dumps(report, indent=2) + '\n')
    if not matched or not gaf_stats['retained_rows']:
        raise RuntimeError('No verified join inputs; inspect archive_report.json')
    c['annotation_verification'] = {'gaf': str(gaf_path), 'gaf_sha256': digest(gaf_path), 'release': a.gaf_release,
                                    'fasta': str(out / 'matched.fasta'), 'fasta_sha256': digest(out / 'matched.fasta'),
                                    'sequence_release': a.uniprot_release, 'restrict_to_verified': True,
                                    'allow_unverified_development': False}
    c['evidence']['sites'] = {'path': str(out / 'sites.jsonl'), 'source': a.uniprot_source,
                              'release': a.uniprot_release, 'sha256': digest(out / 'sites.jsonl')}
    # Preserve existing evidence minima: do not silently waive missing channels or start training.
    c['minimum_evidence_train']['sites'] = max(30, c['minimum_evidence_train'].get('sites', 0))
    (out / 'archive_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    log(f'[done] matched={len(matched):,}/{len(base):,}; sites={stats["site_proteins_train"]:,}; GAF rows={gaf_stats["retained_rows"]:,}')
    log('[next] Inspect archive_report.json; do not start training from this configuration until coverage and all evidence gates are reviewed.')


if __name__ == '__main__':
    main()
