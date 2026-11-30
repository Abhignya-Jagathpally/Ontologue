"""Checkpoint-only external evaluation; never fits any model or threshold."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import shutil
import joblib
import numpy as np
from scipy.sparse import csr_matrix, vstack
import torch
import yaml
from functional.representation import MeanResidues
from functional.retrieval import AnnotationVote, Neighbours, labels
from functional.ranking import CandidateRanker

METHODS = ('homology', 'embedding', 'max', 'fallback', 'ranker', 'frequency')


def cache_path(cfg, rows, fallback):
    if not cfg['cache'].get('shared_root'):
        return fallback
    sequences = sorted({hashlib.sha256(p.sequence.encode()).hexdigest() for p in rows})
    key = hashlib.sha256(json.dumps([cfg['encoder'], sequences], sort_keys=True).encode()).hexdigest()
    return Path(cfg['cache']['shared_root']) / key


def score_batch(ranker, transfer, vote, neighbours, embeddings, batch, hits):
    ev = transfer.transfer(batch, hits, 'external')
    r = ev.scores
    q = vote.predict(*neighbours.search(embeddings))
    fallback = r.copy()
    for i, a in enumerate(ranker.aspects):
        missing = ev.summary[:, i, 3] == 0
        cols = ranker.columns[a]
        fallback[np.ix_(missing, cols)] = q[np.ix_(missing, cols)]
    freq = np.zeros_like(r)
    for cols in ranker.columns.values():
        t = cols[ranker.top(transfer.frequency[cols], ranker.cfg['embedding_candidates'])]
        freq[:, t] = transfer.frequency[t]
    pred = ranker.predict_batch(r, q, ev.summary, [len(p.sequence) for p in batch])
    result = dict(zip(METHODS, (r, q, np.maximum(r, q), fallback, pred, ranker.vocab.propagate(freq))))
    for m, p in result.items():
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1.000001:
            raise ValueError(f'Invalid scores: {m}')
    return result, ev


def export_batch(handle, rows, terms, scores):
    # Match parent evaluator grid. Internal metrics retain untruncated scores.
    for p, row in zip(rows, scores):
        for j in np.flatnonzero(row >= .01):
            handle.write(f'{p.accession}\t{terms[j]}\t{row[j]:.8f}\n')


def check_parent(repo, run, cfg, lock, digest):
    for path, expected in lock['files'].items():
        if digest(run / path) != expected:
            raise ValueError(f'Parent artifact changed: {path}')
    for path, expected in lock['source'].items():
        if digest(repo / path) != expected:
            raise ValueError(f'Parent source changed: {path}')
    if digest(cfg['ontology']) != lock['ontology_sha256'] or (cfg['ia'] and digest(cfg['ia']) != lock['ia_sha256']):
        raise ValueError('Ontology or IA changed')


def validate_thresholds(thresholds, aspects):
    if set(thresholds) != set(METHODS):
        raise ValueError('Threshold method mismatch')
    for m, values in thresholds.items():
        if set(values) != set(aspects) or any(not np.isfinite(v) or not 0 < v <= 1 for v in values.values()):
            raise ValueError(f'Invalid thresholds: {m}')


class ExternalEvaluation:
    def __init__(self, args):
        self.args = args
        self.repo, self.parent, self.ranked, self.out = (Path(getattr(args, k)).resolve() for k in ('repo', 'run', 'ranked', 'out'))
        if any(self.out == p or p in self.out.parents for p in (self.parent, self.ranked)):
            raise ValueError('Output must be outside locked runs')
        self.dev_cache = Path(args.cache).resolve() if args.cache else None
        self.query_cache = Path(args.query_cache).resolve() if args.query_cache else None
        self.benchmark = Path(args.benchmark).resolve() if args.benchmark else None
        sys.path.insert(0, str(self.repo))
        spec = importlib.util.spec_from_file_location('legacy_ontologue_main', self.repo / 'main.py')
        self.legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.legacy)

    def execute(self):
        from ontologue.util import digest, seed_everything, write_json
        from ontologue.data import load_proteins, audit_overlap
        from ontologue.partition import Cohorts, query_groups
        from ontologue.ontology import Ontology, Vocabulary
        from ontologue.report import weights, official
        from ontologue.retrieval import HomologyTransfer
        from ontologue.routing import identity_bins
        from ontologue.sequence import ResidueStore
        from ontologue.metrics import evaluate, paired_group_ci
        from contextlib import ExitStack
        os.chdir(self.repo)
        cfg = yaml.safe_load((self.parent / 'config.yaml').read_text())
        lock = json.loads((self.parent / 'lock.json').read_text())
        check_parent(self.repo, self.parent, cfg, lock, digest)
        manifest = json.loads((self.ranked / 'manifest.json').read_text())
        if manifest['parent_lock_sha256'] != digest(self.parent / 'lock.json') or manifest['external_opened']:
            raise ValueError('Ranker parent mismatch or unexpected external status')
        if cfg['mode'] != 'real' and not self.args.fixture_replay:
            raise ValueError('Real locked run required')
        if self.args.fixture_replay and (cfg['mode'] != 'fixture' or self.benchmark):
            raise ValueError('Fixture replay is restricted to the synthetic audit')
        if not self.args.trust_checkpoint:
            raise ValueError('Only load a checkpoint you created and trust; pass --trust-checkpoint')
        if not self.args.fixture_replay and not shutil.which('cafaeval'):
            raise RuntimeError('Install cafaeval before execution')
        thresholds = json.loads((self.ranked / 'thresholds.json').read_text())
        rank_cfg = manifest['configuration']
        seed_everything(rank_cfg['seed']); torch.set_num_threads(rank_cfg['threads'])
        device = torch.device(self.args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        ontology = Ontology(cfg['ontology'])
        rows = load_proteins(cfg['data']['development'], ontology, 'dev')
        if self.legacy.Pipeline.fingerprint(rows) != lock['development_fingerprint']:
            raise ValueError('Development data changed')
        cohorts = Cohorts.restore(rows, self.parent / 'splits.json'); train = cohorts['train']
        vocab = Vocabulary(ontology, [p.labels for p in train]); ia = weights(vocab, cfg['ia'])
        if vocab.terms != json.loads((self.parent / 'vocabulary.json').read_text()):
            raise ValueError('Vocabulary changed')
        # The source experiment saved joblib; load only a trusted user-generated checkpoint.
        checkpoint = joblib.load(self.ranked / 'ranker.joblib')
        if checkpoint['terms'] != vocab.terms or checkpoint['config'] != rank_cfg:
            raise ValueError('Checkpoint vocabulary/configuration mismatch')
        self.out.mkdir(parents=True, exist_ok=False)
        # Freeze these inputs before opening benchmark labels; original ranker manifest
        # did not store checkpoint hashes, so this is a new snapshot, not retrospective proof.
        write_json(self.out / 'input_manifest.json', {
            'parent_lock': digest(self.parent / 'lock.json'), 'ranker_manifest': digest(self.ranked / 'manifest.json'),
            'checkpoint': digest(self.ranked / 'ranker.joblib'), 'thresholds': digest(self.ranked / 'thresholds.json'),
            'evaluator_sources': {str(p.relative_to(Path(__file__).resolve().parent)): digest(p) for p in [Path(__file__).resolve(), *sorted((Path(__file__).resolve().parent/'functional').glob('*.py'))]},
            'benchmark_spec': str(self.benchmark) if self.benchmark else cfg['data'].get('external'),
            'benchmark_spec_sha256': digest(self.benchmark) if self.benchmark else None,
            'status': 'synthetic replay' if self.args.fixture_replay else 'inference only; historical benchmark descriptive unless independently held out'})
        if self.args.fixture_replay:
            query = cohorts['audit']
        else:
            ext = yaml.safe_load(self.benchmark.read_text()) if self.benchmark else cfg['data']['external']
            if 'path' in ext:
                ext['path'] = str((self.benchmark.parent / ext['path']).resolve()) if self.benchmark else str(Path(ext['path']).resolve())
                write_json(self.out/'benchmark_data_hash.json', {'sha256': digest(ext['path'])})
            query = load_proteins(ext, ontology, 'external')
            if not self.benchmark and len(query) < cfg['data']['min_external_rows']:
                raise ValueError('External dataset unexpectedly small')
        ids = {p.accession for p in rows}; seqs = {p.sequence for p in rows}
        nonoverlap = np.array([p.accession not in ids and p.sequence not in seqs for p in query])
        if self.args.fixture_replay: nonoverlap[:] = False
        write_json(self.out/'overlap.json', {**audit_overlap(rows, query), 'strict_nonoverlap': int(nonoverlap.sum())})
        write_json(self.out/'label_coverage.json', {'known_truth_pairs': sum(len(p.labels) for p in query), 'out_of_vocabulary_pairs': sum(len(p.labels - vocab.index.keys()) for p in query), 'unmapped_raw_terms': sum(sum(ontology.canonical(t) not in ontology.parents for t in p.raw_labels) for p in query)})
        dev_cache = self.dev_cache or cache_path(cfg, rows, self.parent/'residue_cache')
        if not (dev_cache/'manifest.json').exists():
            if not self.args.fixture_replay: raise FileNotFoundError(f'Development residue cache missing: {dev_cache}')
            dev_cache = self.out/'fixture_cache'; ResidueStore(dev_cache, rows, cfg['encoder'], device, cfg['cache']['batch_size'])
        query_cache = self.query_cache or (dev_cache if self.args.fixture_replay else cache_path(cfg, query, self.out/'query_cache'))
        if not (query_cache/'manifest.json').exists():
            if not self.args.build_query_cache: raise FileNotFoundError(f'Query residue cache missing: {query_cache}; pass --build-query-cache to encode')
            ResidueStore(query_cache, query, cfg['encoder'], device, cfg['cache']['batch_size'])
        x = MeanResidues(dev_cache, train, cfg['encoder']).pool(train)
        q = MeanResidues(query_cache, query, cfg['encoder']).pool(query)
        neighbours = Neighbours(x, rank_cfg['neighbours'], device, rank_cfg['temperature'])
        vote = AnnotationVote(labels(train,vocab),vocab)
        # Recompute DIAMOND hits against the locked training reference (avoid stale cached hit mappings).
        transfer = HomologyTransfer(vocab, train, cfg['retrieval'], self.out)
        hits = transfer.search(query, 'external')
        ranker = CandidateRanker(rank_cfg,vocab,transfer.frequency,ia)
        ranker.models, ranker.calibrators = checkpoint['models'],checkpoint['calibrators']
        validate_thresholds(thresholds, ranker.aspects)
        if set(ranker.models) != set(ranker.aspects) or set(ranker.calibrators) != set(ranker.aspects):
            raise ValueError('Missing trained aspect')
        for a in ranker.aspects:
            if ranker.models[a].booster_.feature_name() != ranker.feature_names or ranker.calibrators[a][0] <= 0:
                raise ValueError('Checkpoint feature or calibration mismatch')
        print('[inference] before',len(query),'proteins; no fit or threshold selection',flush=True)
        predictions = {m: [] for m in METHODS}; bins = []
        pred_dir = self.out/'predictions'; pred_dir.mkdir()
        strict_dir = self.out/'nonoverlap'
        if nonoverlap.any(): (strict_dir/'predictions').mkdir(parents=True)
        with ExitStack() as stack:
            handles = {m:stack.enter_context((pred_dir/f'{m}.tsv').open('w')) for m in METHODS}
            strict = {m:stack.enter_context((strict_dir/'predictions'/f'{m}.tsv').open('w')) for m in METHODS} if nonoverlap.any() else {}
            for start in range(0,len(query),rank_cfg['query_batch']):
                end=min(start+rank_cfg['query_batch'],len(query)); batch=query[start:end]; mask=nonoverlap[start:end]
                scores, ev = score_batch(ranker,transfer,vote,neighbours,q[start:end],batch,hits)
                names=np.full(len(batch),'unassigned',object)
                for b,m in identity_bins(ev).items(): names[m]=b
                if (names=='unassigned').any(): raise ValueError('Unassigned identity bin')
                bins.extend(names)
                for m,p in scores.items():
                    predictions[m].append(csr_matrix(p)); export_batch(handles[m],batch,vocab.terms,p)
                    if strict: export_batch(strict[m],[r for r,k in zip(batch,mask) if k],vocab.terms,p[mask])
                print(f'[inference] {end:,}/{len(query):,}',flush=True)
        predictions={m:vstack(v,format='csr') for m,v in predictions.items()}; truth=labels(query,vocab); bins=np.asarray(bins)
        groups=np.array([p.group for p in query]) if self.args.fixture_replay else query_groups(query,cfg['split'],self.out)
        write_json(self.out/'thresholds.json',thresholds)
        results={}; comparisons={}
        subsets={'all':np.ones(len(query),bool),'nonoverlap':nonoverlap}
        for scope,mask in subsets.items():
            if not mask.any(): continue
            results[scope]={m:{} for m in METHODS}; comparisons[scope]={}
            for a,cols in ranker.columns.items():
                y=truth[mask][:,cols].toarray().astype(bool); w=ia[cols]; v=SimpleNamespace(aspects=vocab.aspects[cols]); g=groups[mask]; b=bins[mask]
                for m,p in predictions.items(): results[scope][m].update(evaluate(y,p[mask][:,cols].toarray(),v,w,thresholds[m]))
                p=predictions['ranker'][mask][:,cols].toarray(); comparisons[scope][a]={}
                for m in METHODS:
                    if m=='ranker': continue
                    base=predictions[m][mask][:,cols].toarray(); comparisons[scope][a][m]={}
                    for name,sel in [('all',np.ones(len(y),bool)),('no_hit',b=='no_hit'),('remote_hit',np.isin(b,['remote_0_30','remote_30_50'])),('close_covered',b=='close_covered')]:
                        comparisons[scope][a][m][name]=paired_group_ci(y[sel],p[sel],base[sel],w,thresholds['ranker'][a],thresholds[m][a],g[sel],rank_cfg['bootstrap'],rank_cfg['seed'])
                    del base
                del p,y
                print(f'[metrics] {scope} {a} complete',flush=True)
        write_json(self.out/'metrics.json',results); write_json(self.out/'paired_fixed_f.json',comparisons)
        if not self.args.fixture_replay:
            official(cfg,self.out,query,ontology)
            if nonoverlap.any(): official(cfg,strict_dir,[p for p,k in zip(query,nonoverlap) if k],ontology)
        write_json(self.out/'complete.json',{'rows':len(query),'fixture_replay':self.args.fixture_replay,'trained':False,'thresholds_changed':False,'official_completed':not self.args.fixture_replay})
        print('[complete] checkpoint-only evaluation',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','run','ranked','out'): p.add_argument('--'+name,required=True)
    p.add_argument('--device',default='cpu'); p.add_argument('--cache'); p.add_argument('--query-cache'); p.add_argument('--benchmark',help='Optional YAML dataset specification (path or pinned repo/split/revision)')
    p.add_argument('--trust-checkpoint',action='store_true'); p.add_argument('--build-query-cache',action='store_true'); p.add_argument('--fixture-replay',action='store_true')
    ExternalEvaluation(p.parse_args()).execute()

if __name__=='__main__': main()
