"""GO-GPT base rows and sequence-coordinate evidence, with strict joins."""
import ast
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .io import Ontology, ROOTS, digest, dump, log, table, text, fasta, gaf, day

AMINO = set('ACDEFGHIKLMNPQRSTVWYXBZUO')
ASPECTS = {'go_mf': 'molecular_function', 'go_bp': 'biological_process',
           'go_cc': 'cellular_component'}
CHANNELS = {'structure': ('residue_contact_map', 'residue_distance_matrix'),
            'conservation': ('residue_conservation_scores',),
            'sites': ('active_site_positions', 'ligand_binding_residues')}


def seqhash(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def jsonlines(path):
    with text(path) as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    with open(path, 'w') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')


def _go_list(value, protein, field):
    """Normalize GO ID fields; BioReason-Pro ships stringified Python lists."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text_value = value.strip()
        if not text_value:
            return []
        try:
            parsed = ast.literal_eval(text_value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f'Expected GO ID list: {protein} ({field})') from exc
        if not isinstance(parsed, (list, tuple)):
            raise ValueError(f'Expected GO ID list: {protein} ({field})')
        return list(parsed)
    raise ValueError(f'Expected GO ID list: {protein} ({field})')


class BaseTable:
    def __init__(self, ontology):
        self.go = ontology
        self.stats = Counter()

    def load(self, spec, split):
        if spec.get('path'):
            source = jsonlines(spec['path'])
        else:
            from datasets import load_dataset
            import re
            revision = spec.get('revision', '') or ''
            if not re.fullmatch('[0-9a-f]{40}', revision):
                raise ValueError('Require immutable Hugging Face dataset revision')
            source = load_dataset(spec['dataset'], split=spec['split'], revision=revision)
        rows = {}
        for raw in source:
            self.stats[f'{split}.input'] += 1
            protein = str(raw['protein_id']).strip()
            sequence = str(raw['sequence']).strip().upper()
            if not protein or any(c.isspace() for c in protein) or not sequence or set(sequence)-AMINO:
                raise ValueError(f'Invalid protein or amino acid alphabet: {protein}')
            if raw.get('length') is not None and float(raw['length']) != len(sequence):
                raise ValueError(f'Length mismatch: {protein}')
            labels = set()
            go_ids = _go_list(raw['go_ids'], protein, 'go_ids')
            for t in go_ids:
                t = self.go.alias.get(t, t)
                if t not in self.go.parents:
                    self.stats[f'{split}.unknown_go_pairs'] += 1
                    continue
                labels.add(t)
            for col, aspect in ASPECTS.items():
                for t in _go_list(raw.get(col), protein, col):
                    t = self.go.alias.get(t,t)
                    if t in self.go.aspect and self.go.aspect[t] != aspect:
                        raise ValueError(f'GO namespace mismatch: {protein} {t}')
            closed = set(self.go.close(dict.fromkeys(labels, 1))) - ROOTS
            # Retain raw biological metadata separately, never use label-bearing text as input.
            row = {'protein_id': protein, 'sequence': sequence, 'sequence_sha256': seqhash(sequence),
                   'labels': sorted(closed), 'base_labels': sorted(labels-ROOTS), 'source_split': split,
                   'organism': raw.get('organism'), 'evidence': {},
                   'metadata': {k: raw.get(k) for k in ('protein_names','protein_function','subcellular_location','structure_path','string_id','interaction_partners','interpro_ids','interpro_location','ppi_formatted')}}
            if protein in rows:
                if rows[protein]['sequence'] != sequence or rows[protein]['labels'] != row['labels']:
                    raise ValueError(f'Conflicting duplicate accession: {protein}')
                self.stats[f'{split}.duplicate_accession'] += 1
                continue
            rows[protein] = row
            self.stats[f'{split}.no_nonroot_label'] += not bool(closed)
        if not rows:
            raise ValueError(f'Empty source: {split}')
        self.stats[f'{split}.unique_accessions'] = len(rows)
        self.stats[f'{split}.unique_sequences'] = len({r['sequence_sha256'] for r in rows.values()})
        log(f'[base:{split}] {dict(self.stats)}')
        return rows


class EvidenceJoin:
    def __init__(self, cutoff, production):
        self.cutoff = date.fromisoformat(cutoff)
        self.production = production
        self.stats = {}

    @staticmethod
    def positions(values, length):
        if not isinstance(values, list) or any(type(p) is not int or not 1 <= p <= length for p in values):
            raise ValueError('Invalid 1-based residue positions')
        if len(set(values)) != len(values):
            raise ValueError('Duplicate residue positions')

    def validate(self, channel, payload, length):
        if channel == 'conservation':
            a = payload['residue_conservation_scores']
            if len(a) != length or any(v is not None and (not math.isfinite(v) or not 0 <= v <= 1) for v in a):
                raise ValueError('Conservation must be length-aligned, null or in [0,1]')
        elif channel == 'structure':
            seen = set()
            for i,j,d in payload['residue_distance_matrix']:
                self.positions([i,j], length)
                if i >= j or (i,j) in seen or not math.isfinite(d) or d <= 0:
                    raise ValueError('Invalid/duplicate sparse distance pair')
                seen.add((i,j))
            expected = {(i,j) for i,j,d in payload['residue_distance_matrix'] if d < 8.0}
            actual = {tuple(p) for p in payload['residue_contact_map']}
            if actual != expected or len(actual)!=len(payload['residue_contact_map']):
                raise ValueError('Contact map must match observed distances <8 Angstrom')
        else:
            for field in CHANNELS[channel]:
                self.positions(payload[field], length)
        if set(payload) != set(CHANNELS[channel]):
            raise ValueError('Unexpected/missing evidence fields')

    def attach(self, rows, channel, spec):
        counts = Counter()
        if not spec or not spec.get('path'):
            self.stats[channel] = {'status':'missing', 'matched':0, 'denominator':len(rows)}
            return
        if not spec.get('release') or not spec.get('source') or not spec.get('sha256'):
            raise ValueError(f'{channel}: source, release and SHA256 required')
        if date.fromisoformat(spec['release']) > self.cutoff or digest(spec['path']) != spec['sha256']:
            raise ValueError(f'{channel}: post-cutoff or changed evidence source')
        seen = set()
        log(f'[join:{channel}] before proteins={len(rows):,}')
        for record in jsonlines(spec['path']):
            counts['source_rows'] += 1
            key = record['protein_id']
            if key in seen:
                raise ValueError(f'{channel}: duplicate evidence accession {key}')
            seen.add(key)
            if key not in rows:
                counts['unmatched_source'] += 1
                continue
            row = rows[key]
            if record['sequence_sha256'] != row['sequence_sha256']:
                counts['sequence_mismatch'] += 1
                continue
            if not record.get('reference'):
                raise ValueError('Evidence row requires original reference identifier')
            self.validate(channel, record['payload'], len(row['sequence']))
            row['evidence'][channel] = {'payload': record['payload'], 'reference':record['reference'],
                                        'source':spec['source'], 'release':spec['release']}
            counts['matched'] += 1
        self.stats[channel] = {**counts, 'matched':counts['matched'], 'denominator':len(rows),
                               'status':'present','sha256':spec['sha256']}
        log(f'[join:{channel}] after {self.stats[channel]}')
        if self.production and counts['sequence_mismatch']:
            raise ValueError(f'{channel}: sequence-coordinate mismatches; repair or quarantine upstream')


class DataPipeline:
    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def verify_annotations(rows,go,c):
        spec=c.get('annotation_verification') or {}
        if not spec.get('gaf'):
            if c.get('mode')!='fixture' and not spec.get('allow_unverified_development',False):
                raise ValueError('Archived GAF and sequence provenance required; unverified exploration needs explicit opt-in')
            return {'status':'unverified_supplied_labels'}
        if day(spec['release'])>day(c['cutoff']) or day(spec['sequence_release'])>day(c['cutoff']):
            raise ValueError('Annotation/sequence archive postdates cutoff')
        for k in ('gaf','fasta'):
            if digest(spec[k])!=spec[k+'_sha256']: raise ValueError(f'Changed {k} archive')
        seq=fasta(spec['fasta'])
        eligible={p for p,r in rows.items() if p in seq and seq[p]==r['sequence']}
        labels,stats=gaf(spec['gaf'],eligible,day(spec['release']),experimental=False,ontology=go)
        n_before=sum(len(r['labels']) for r in rows.values()); retained=0; negatives=0
        for p,r in rows.items():
            direct=labels.get(p,{})
            positive=set(); negative=set()
            for (t,rel),items in direct.items():
                if any(x[0]==1 for x in items): positive.add(t)
                if any(x[0]==0 for x in items): negative.add(t)
            positive={t for t in positive if not (go.ancestors(t)&negative)}
            supported=set(go.close(dict.fromkeys(positive,1)))
            # A NOT parent must not be retained via any descendant; no NOT propagation through part_of is asserted as truth.
            r['verified_go_labels']=sorted(set(r['labels'])&supported)
            r['explicit_not_go_terms']=sorted(negative); negatives+=len(negative)
            if spec.get('restrict_to_verified',True): r['labels']=r['verified_go_labels']
            retained+=len(r['verified_go_labels'])
        report={'status':'archived_GAF_crosscheck','sequence_exact_matches':len(eligible),'base_pairs':n_before,'verified_pairs':retained,'direct_NOT_terms':negatives,'gaf_statistics':stats,'restricted':spec.get('restrict_to_verified',True),'note':'Evidence relations collapsed conservatively; annotation date is not necessarily experimental date.'}
        log(f'[annotation] {report}')
        return report

    def execute(self, out):
        c = self.cfg
        if date.fromisoformat(c['ontology_release']) > date.fromisoformat(c['cutoff']):
            raise ValueError('Ontology postdates annotation cutoff')
        if c.get('mode') != 'fixture' and any(spec.get('path') and digest(spec['path'])!=spec.get('sha256') for spec in (c['base'],c['historical_test'])): raise ValueError('Local base/test requires recorded SHA256')
        if c.get('mode') != 'fixture' and digest(c['ontology']) != c['ontology_sha256']:
            raise ValueError('Ontology digest mismatch')
        base = BaseTable(Ontology(c['ontology']))
        train = base.load(c['base'], 'base')
        annotation_report = self.verify_annotations(train,base.go,c)
        test = base.load(c['historical_test'], 'historical_test')
        overlap_id = set(train)&set(test)
        hashes = {r['sequence_sha256'] for r in train.values()}
        nonoverlap = {p:r for p,r in test.items() if p not in overlap_id and r['sequence_sha256'] not in hashes}
        log(f'[overlap] historical={len(test):,}, shared_accessions={len(overlap_id):,}, strict_nonoverlap={len(nonoverlap):,}')
        if c.get('mode')!='fixture':
            lock_path=c.get('split_lock')
            if not lock_path: raise ValueError('Provide split_lock.json from cluster stage')
            lock=json.loads(Path(lock_path).read_text())
            for k in ('groups','partitions'):
                if digest(c[k])!=lock[k+'.tsv']: raise ValueError(f'Split lock mismatch: {k}')
            report_path=Path(lock_path).parent/'split_report.json'
            if digest(report_path)!=lock['split_report.json'] or any(json.loads(report_path.read_text())['verification'].values()):
                raise ValueError('Cross-partition search not verified')
            from .io import fasta
            expected=fasta(Path(lock_path).parent/'base.fasta')
            if digest(Path(lock_path).parent/'base.fasta')!=lock['base.fasta'] or expected!={p:r['sequence'] for p,r in train.items()}:
                raise ValueError('Cluster lock does not match base sequences')
        groups = {}
        for p,g in table(c['groups'],2):
            if p in groups:
                raise ValueError(f'Duplicate group entry: {p}')
            groups[p] = g
        if set(train)-set(groups):
            raise ValueError('Missing cluster assignment; no random fallback')
        group_to_partition = {}
        for p,g,part in table(c['partitions'],3):
            if p not in train or groups[p]!=g or part not in {'train','validation','audit'}:
                raise ValueError(f'Invalid partition row: {p}')
            if 'partition' in train[p]:
                raise ValueError(f'Duplicate partition entry: {p}')
            if g in group_to_partition and group_to_partition[g]!=part:
                raise ValueError(f'Cluster crosses split: {g}')
            group_to_partition[g]=part
            train[p].update(group=g,partition=part)
        if any('partition' not in r for r in train.values()):
            raise ValueError('Incomplete partition')
        by_sequence = defaultdict(set)
        for r in train.values():
            by_sequence[r['sequence_sha256']].add(r['partition'])
        if any(len(v)>1 for v in by_sequence.values()):
            raise ValueError('Exact sequence crosses development partitions')
        join = EvidenceJoin(c['cutoff'], c.get('mode')!='fixture')
        for channel in CHANNELS:
            join.attach(train,channel,c.get('evidence',{}).get(channel))
        partitions = Counter(r['partition'] for r in train.values())
        coverage = {part:{channel:sum(channel in r['evidence'] for r in train.values() if r['partition']==part) for channel in CHANNELS} for part in partitions}
        report = {'annotation_provenance':annotation_report,'base':dict(base.stats),'partitions':dict(partitions),'evidence':join.stats,'evidence_by_partition':coverage,'historical_overlap_accessions':len(overlap_id),'historical_overlap_sequences':sum(r['sequence_sha256'] in hashes for r in test.values()),'historical_nonoverlap':len(nonoverlap),'limitations':['See annotation_provenance for the distinction between supplied and archived-GAF verified labels.','Cluster assignment alone is not an exhaustive cross-split alignment audit.','Historical test is descriptive only.','Evidence is attached for audit/auxiliary supervision, never used as query input by the sequence model.']}
        out.mkdir(parents=True,exist_ok=False)
        for part in ('train','validation','audit'):
            rows = [r for r in train.values() if r['partition']==part]
            if not rows: raise ValueError(f'Empty partition {part}')
            write_rows(out/f'{part}.jsonl', rows)
        write_rows(out/'historical_nonoverlap.jsonl',nonoverlap.values())
        dump(out/'quality.json',report)
        files = ['train.jsonl','validation.jsonl','audit.jsonl','historical_nonoverlap.jsonl','quality.json']
        dump(out/'manifest.json',{'config':c,'outputs':{p:digest(out/p) for p in files},'inputs':{k:digest(c[k]) for k in ('ontology','groups','partitions')},'annotation_archive_sha256':{k:digest(c['annotation_verification'][k]) for k in ('gaf','fasta') if c.get('annotation_verification',{}).get(k)},'base_local_sha256':{k:digest(c[k]['path']) for k in ('base','historical_test') if c[k].get('path')}})
        log(f'[data] partitions={dict(partitions)} evidence={coverage}')
        missing=[k for k,n in c.get('minimum_evidence_train',{}).items() if coverage.get('train',{}).get(k,0)<n]
        if missing:
            raise RuntimeError(f'Evidence below predeclared coverage: {missing}; inspect quality.json')
        return report
