"""Score the existing validation sample against ALL development training references."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from ontologue.data import jsonlines
from ontologue.io import digest, dump, log
from ontologue.pilot import Pilot
from ontologue.retrieval import SharpTransfer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--prepared', required=True)
    parser.add_argument('--pilot-dir', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())['pilot']
    path = Path(args.pilot_dir)
    lock = json.loads((path/'pilot_lock.json').read_text())
    if lock['configuration'] != cfg or lock['prepared_manifest_sha256'] != digest(Path(args.prepared)/'manifest.json'):
        raise ValueError('Original configuration or prepared data changed')
    for name, sha in lock['files'].items():
        if digest(path/name) != sha:
            raise ValueError(f'Original artifact mismatch: {name}')
    pilot = Pilot(cfg, args.prepared)
    selected = json.loads((path/'selection.json').read_text())
    rows = pilot.rows['validation']
    if [r['protein_id'] for r in rows] != selected['validation']:
        raise ValueError('Validation selection changed')
    refs = [r for r in jsonlines(Path(args.prepared)/'train.jsonl') if r['labels']]
    assert not ({r['group'] for r in refs} & {r['group'] for r in rows}), 'Group leakage'
    counts = Counter(t for r in refs for t in r['labels'])
    pilot.terms = sorted(counts)
    pilot.index = {t:i for i,t in enumerate(pilot.terms)}
    pilot.aspects = np.array([pilot.go.aspect[t] for t in pilot.terms])
    pilot.load_ia()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    log(f'[reference] full train={len(refs):,} validation={len(rows):,} terms={len(counts):,}')
    scores = SharpTransfer(refs, pilot.go, pilot.terms).search(rows, out/'diamond', cfg['threads'])
    freq = np.array([counts[t]/len(refs) for t in pilot.terms], dtype=np.float32)
    metrics = {'full-sharp-vote':pilot.metrics(scores, rows, out, 'full-sharp-vote'),
               'full-frequency':pilot.metrics(np.broadcast_to(freq,scores.shape), rows, out, 'full-frequency')}
    dump(out/'metrics.json', metrics)
    dump(out/'status.json', {'scope':'same validation sample; full-reference control, not native HiGO-R2', 'reference_count':len(refs), 'query_count':len(rows), 'vocabulary':len(counts), 'historical_test_used':False, 'prepared_manifest':lock['prepared_manifest_sha256']})
    log('[reference] complete')

if __name__ == '__main__': main()
