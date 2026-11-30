#!/usr/bin/env python3
"""Run a matched site-supervision experiment using the repaired Unified code."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import random
import json

import numpy as np
import yaml
from ontologue.data import jsonlines
from ontologue.io import digest, dump, fasta, log
from ontologue.pilot import Pilot

EXPECTED = {
    'pilot.py': '74b5aa64df40635160a5677af53c9e07ff3539f791a0632808b0301099640b4a',
    'model.py': '054e05c49720930bc66906ef0c92019072d85ae842e577a88f5e02224b5e6111',
    'sampling.py': 'ed49a3dfa959831e99005fcbeaef3e1dc4cc65c83ecb2689ebe5fe5f67035cde',
}


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def require_repair():
    import ontologue.pilot as module
    for name, sha in EXPECTED.items():
        if digest(Path(module.__file__).parent / name) != sha:
            raise ValueError(f'{name} differs from successful repaired run; review source before proceeding')


def configure(archive, repaired, output, train, validation, min_sites, epochs, seeds, weight):
    require_repair()
    cfg, previous = read_yaml(archive), read_yaml(repaired)
    c, old = cfg['data'], previous['data']
    for key in ('base', 'historical_test', 'cutoff', 'ontology', 'ontology_sha256', 'groups', 'partitions', 'split_lock'):
        if c[key] != old[key]:
            raise ValueError(f'Archive and successful loss-control configurations differ: {key}')
    spec = c['annotation_verification']
    for key in ('gaf', 'fasta'):
        if digest(spec[key]) != spec[key + '_sha256']:
            raise ValueError(f'Archive {key} checksum mismatch: recover original complete file')
    site = c['evidence']['sites']
    if digest(site['path']) != site['sha256']:
        raise ValueError('Site sidecar checksum mismatch')
    seq = fasta(spec['fasta'])
    log(f'[archive] verified hashes, exact FASTA accessions={len(seq):,}')
    if train < min_sites or min_sites < 1 or validation < 1 or epochs < 1 or weight <= 0:
        raise ValueError('Invalid experiment size or site weight')
    spec['restrict_to_verified'] = False
    spec['allow_unverified_development'] = False
    # Preserve supplied GO-GPT labels in ALL arms; verification is reported, not used to change labels.
    c['minimum_evidence_train'] = {'structure': 0, 'conservation': 0, 'sites': min_sites}
    p = deepcopy(previous['pilot'])
    if p.get('loss_mode') != 'importance_corrected' or not p.get('prior_init') or p['unknown_weight'] != 1.0:
        raise ValueError('Use the successful corrected loss-control configuration')
    template = next(e for e in p['experiments'] if e['name'] == 'lora-mean')
    p['experiments'] = []
    for name, value, shuffle in [('lora-go-only', 0., False), ('lora-site-aligned', weight, False), ('lora-site-shuffled', weight, True)]:
        e = deepcopy(template)
        e.update(name=name, readout='mean', aux_weights={'structure': 0., 'conservation': 0., 'sites': value}, shuffle_evidence=shuffle)
        p['experiments'].append(e)
    p.update(max_rows={'train': train, 'validation': validation, 'audit': 96}, epochs=epochs,
             seeds=seeds, sharp_retrieval=False)
    cfg['pilot'] = p
    cfg['site_stage'] = {'minimum_selected_sites': min_sites, 'design': 'site-enriched training; identical GO labels and sampling in all arms; uniform validation sample',
                         'scope': 'development only; supplied annotations not all independently verified'}
    output = Path(output)
    with output.open('x') as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    log(f'[config] {output}; train={train}, validation={validation}, minimum_sites={min_sites}, epochs={epochs}, seeds={seeds}, site_weight={weight}')


def same_labels(original, enriched):
    def index(path):
        result = {}
        for r in jsonlines(path):
            p = r['protein_id']
            if p in result:
                raise ValueError(f'Duplicate {p}')
            result[p] = (r['sequence_sha256'], tuple(sorted(r['labels'])), r['group'])
        return result
    for part in ('train', 'validation'):
        name = f'{part}.jsonl'
        if index(original / name) != index(enriched / name):
            raise ValueError(f'Original and site-enriched {part} differ in accessions, sequences, labels or groups')
        log(f'[match] {part}: unchanged accessions, sequence hashes, GO labels and clusters')


class SitePilot(Pilot):
    def __init__(self, cfg, prepared, minimum):
        super().__init__(cfg, prepared)
        eligible = [r for r in jsonlines(self.path / 'train.jsonl') if r['labels'] and len(r['sequence']) <= cfg['max_residues']]
        rng = random.Random(cfg['sample_seed'])
        rng.shuffle(eligible)
        sites = [r for r in eligible if self.supervised(r, 'sites')]
        cap = cfg['max_rows']['train']
        if len(sites) < minimum or len(eligible) < cap:
            raise ValueError(f'Insufficient eligible data: {len(eligible)} rows, {len(sites)} with sites; requested {cap}, minimum {minimum}')
        forced = sites[:minimum]
        ids = {r['protein_id'] for r in forced}
        selected = forced + [r for r in eligible if r['protein_id'] not in ids][:cap-minimum]
        rng.shuffle(selected)
        self.rows['train'] = selected
        if {r['group'] for r in selected} & {r['group'] for r in self.rows['validation']}:
            raise ValueError('Group leakage')
        counts = Counter(t for r in selected for t in r['labels'])
        self.terms = sorted(t for t, n in counts.items() if n >= cfg['min_term_count'])
        self.index = {t: i for i, t in enumerate(self.terms)}
        self.freq = np.array([counts[t] / len(selected) for t in self.terms], np.float32)
        self.aspects = np.array([self.go.aspect[t] for t in self.terms])
        self.edges = [(self.index[t], self.index[p]) for t in self.terms for p in self.go.parents[t] if p in self.index]
        self.coverage = {'eligible': len(eligible), 'eligible_with_sites': len(sites), 'selected': len(selected),
                         'selected_with_sites': sum(self.supervised(r, 'sites') for r in selected),
                         'selected_with_active_sites': sum(bool(r.get('evidence', {}).get('sites', {}).get('payload', {}).get('active_site_positions')) for r in selected),
                         'selected_with_binding_sites': sum(bool(r.get('evidence', {}).get('sites', {}).get('payload', {}).get('ligand_binding_residues')) for r in selected),
                         'validation': len(self.rows['validation']), 'terms': len(self.terms)}
        self.site_stats = {k: Counter() for k in ('aligned', 'shuffled')}
        log(f'[site selection] {self.coverage}')

    def loss(self, model, rows, rng, aux_weights, shuffle):
        loss, parts = super().loss(model, rows, rng, aux_weights, shuffle)
        if model.training and aux_weights.get('sites', 0):
            stats = self.site_stats['shuffled' if shuffle else 'aligned']
            stats['batches'] += 1
            n = sum(self.supervised(r, 'sites') for r in rows)
            if n:
                stats['supervised_batches'] += 1
                stats['supervised_examples'] += n
                stats['site_loss_sum'] += parts['sites']
                stats['weighted_site_loss_sum'] += parts['sites'] * aux_weights['sites']
                stats['go_loss_on_supervised_batches_sum'] += parts['go']
        return loss, parts


def run(cfg, prepared, original, out):
    pc = cfg['pilot']
    if pc['mode'] != 'fixture':
        require_repair()
        if pc.get('loss_mode') != 'importance_corrected' or not pc.get('prior_init') or pc['unknown_weight'] != 1.0:
            raise ValueError('Corrected objective required')
        if cfg['data']['annotation_verification']['restrict_to_verified']:
            raise ValueError('Site-only ablation must preserve the original labels')
    experiments = {e['name']: e for e in pc['experiments']}
    if set(experiments) != {'lora-go-only', 'lora-site-aligned', 'lora-site-shuffled'}:
        raise ValueError('Require all three matched arms')
    if pc.get('sharp_retrieval'):
        raise ValueError('Use the separate full-reference retrieval stage')
    plain, aligned, shuffled = (experiments[n] for n in ('lora-go-only', 'lora-site-aligned', 'lora-site-shuffled'))
    shared = lambda e: {k:v for k,v in e.items() if k not in ('name', 'aux_weights', 'shuffle_evidence')}
    if not shared(plain) == shared(aligned) == shared(shuffled) or plain['readout'] != 'mean':
        raise ValueError('Unmatched model configuration')
    w = aligned['aux_weights']['sites']
    if w <= 0 or plain['aux_weights'] != {'structure':0., 'conservation':0., 'sites':0.} or aligned['aux_weights'] != {'structure':0., 'conservation':0., 'sites':w} or shuffled['aux_weights'] != aligned['aux_weights'] or plain['shuffle_evidence'] or aligned['shuffle_evidence'] or not shuffled['shuffle_evidence']:
        raise ValueError('Invalid matched auxiliary objective')
    prepared, original, out = map(Path, (prepared, original, out))
    # Check both manifests before any training; do not alter historical artifacts.
    for directory in (prepared, original):
        manifest = json.loads((directory / 'manifest.json').read_text())
        for name, sha in manifest['outputs'].items():
            if digest(directory / name) != sha:
                raise ValueError(f'Changed prepared artifact {directory / name}')
    same_labels(original, prepared)
    pilot = SitePilot(cfg['pilot'], prepared, cfg['site_stage']['minimum_selected_sites'])
    pilot.run(out)
    stats = {k: dict(v) for k, v in pilot.site_stats.items()}
    for k, v in stats.items():
        if not v.get('supervised_batches') or v.get('site_loss_sum', 0) <= 0:
            raise ValueError(f'No nonzero biological training signal: {k}')
    for k in ('batches', 'supervised_batches', 'supervised_examples'):
        if stats['aligned'][k] != stats['shuffled'][k]:
            raise ValueError(f'Unmatched exposure between auxiliary arms: {k}')
    metrics = json.loads((out / 'metrics.json').read_text())
    summary = {name: float(np.mean([v['internal_ia_fmax'] for v in aspects.values()])) for name, aspects in metrics.items()}
    comparisons = {}
    for seed in cfg['pilot']['seeds']:
        aligned, plain, shuffled = (summary[f'{name}-{seed}'] for name in ('lora-site-aligned', 'lora-go-only', 'lora-site-shuffled'))
        comparisons[str(seed)] = {'aligned_minus_plain': aligned-plain, 'aligned_minus_shuffled': aligned-shuffled,
                                  'passes_proposed_point_gate': aligned-plain >= .005 and aligned-shuffled >= .005}
    report = {'scope': 'development validation only; not SOTA, not a statistical confirmation', 'mode': cfg['pilot']['mode'], 'coverage': pilot.coverage,
              'training_exposure': stats, 'mean_internal_ia_fmax': summary, 'comparisons': comparisons,
              'helper_sha256': digest(__file__), 'original_manifest_sha256': digest(original/'manifest.json'),
              'enriched_manifest_sha256': digest(prepared/'manifest.json'), 'pilot_lock_sha256': digest(out/'pilot_lock.json'),
              'limitations': ['Supplied GO-GPT labels are retained, not all independently verified.', 'Site-enriched train sample changes training prevalence equally across arms.', 'Site localization is not proof of GO-specific causality.', 'Pilot thresholds are descriptive; audit and external benchmark remain separate.']}
    dump(out/'site_stage_report.json', report)
    log(f'[site report] {report}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    c = sub.add_parser('configure')
    c.add_argument('--archive-config', required=True)
    c.add_argument('--loss-config', required=True)
    c.add_argument('--out-config', required=True)
    c.add_argument('--train', type=int, default=4096)
    c.add_argument('--validation', type=int, default=512)
    c.add_argument('--min-sites', type=int, default=512)
    c.add_argument('--epochs', type=int, default=3)
    c.add_argument('--seeds', type=int, nargs='+', default=[17])
    c.add_argument('--site-weight', type=float, default=.005)
    r = sub.add_parser('run')
    r.add_argument('--config', required=True)
    r.add_argument('--prepared', required=True)
    r.add_argument('--original-prepared', required=True)
    r.add_argument('--out', required=True)
    a = p.parse_args()
    if a.stage == 'configure':
        configure(a.archive_config, a.loss_config, a.out_config, a.train, a.validation, a.min_sites, a.epochs, a.seeds, a.site_weight)
    else:
        run(read_yaml(a.config), a.prepared, a.original_prepared, a.out)


if __name__ == '__main__':
    main()
