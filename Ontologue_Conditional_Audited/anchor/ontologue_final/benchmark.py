"""Pinned public benchmark; scored aspects and both label tiers explicitly preserved."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re

DATASET = 'wanglab/bioreason-pro-v2'
REVISION = '26c5b0c34a8a416b13f10dc8e2801192d2b9c941'
ROOTS = {'GO:0003674','GO:0008150','GO:0005575'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def prepare(out, revision=REVISION):
    from datasets import load_dataset
    out=Path(out)
    if not re.fullmatch('[0-9a-f]{40}',revision): raise ValueError('Require pinned HF revision')
    if out.exists():
        manifest=json.loads((out/'manifest.json').read_text())
        if manifest['revision']!=revision or manifest['truth_policy']!='tier1_union_tier2_scored_aspects': raise ValueError('Wrong benchmark cache')
        for n,v in manifest['files'].items():
            if sha(out/n)!=v: raise ValueError(f'Corrupt benchmark: {n}')
        return manifest
    print(f'[benchmark] streaming pinned {DATASET}@{revision} test configurations',flush=True)
    proteins=list(load_dataset(DATASET,'proteins_extra',split='test',revision=revision,streaming=True))
    preds=list(load_dataset(DATASET,'proteins_extra_preds',split='test',revision=revision,streaming=True))
    ids=[r['protein_id'] for r in proteins]; by={r['protein_id']:r for r in preds}
    if len(ids)!=6112 or len(set(ids))!=len(ids) or len(by)!=len(preds) or set(by)!=set(ids): raise ValueError('Benchmark join mismatch')
    out.mkdir(parents=True,exist_ok=False)
    counts=Counter(); seen=[]; unknown_seen=0
    with (out/'queries.fasta').open('w') as fa,(out/'truth.tsv').open('w') as gt,(out/'gogpt-ep75.tsv').open('w') as gp:
        for r in proteins:
            pid=r['protein_id']; seq=r['sequence'].upper(); pred=by[pid]
            if not pid or any(c.isspace() for c in pid) or not re.fullmatch('[ACDEFGHIKLMNPQRSTVWYBXZOU]+',seq): raise ValueError(f'Invalid protein {pid}')
            fa.write(f'>{pid}\n{seq}\n')
            if 'gogpt_seen_in_train' not in pred: unknown_seen+=1
            elif pred['gogpt_seen_in_train']: seen.append(pid)
            if 'scored_aspects' not in r: raise ValueError('Missing scored_aspects')
            allowed={a.upper() for a in (r['scored_aspects'] or [])}
            if allowed-{'MF','BP','CC'}: raise ValueError(f'Unexpected aspects {allowed}')
            for asp in ('mf','bp','cc'):
                for key in (f'go_{asp}',f'go_{asp}_tier2'):
                    if key not in r: raise ValueError(f'Missing {key}; refusing silent tier-1 scoring')
                terms=(set(r[f'go_{asp}'] or [])|set(r[f'go_{asp}_tier2'] or []))-ROOTS
                if asp.upper() in allowed:
                    counts[asp]+=bool(terms)
                    counts['truth_pairs']+=len(terms)
                    for t in sorted(terms): gt.write(f'{pid}\t{t}\n')
                key=f'go_{asp}_gogpt_ep75'
                if key not in pred: raise ValueError(f'Missing published {key}')
                for t in sorted(set(pred[key] or [])-ROOTS): gp.write(f'{pid}\t{t}\t1.000\n')
    (out/'gogpt_seen_ids.txt').write_text(''.join(p+'\n' for p in sorted(seen)))
    manifest={'revision':revision,'dataset':DATASET,'proteins':len(ids),'counts':dict(counts),'truth_policy':'tier1_union_tier2_scored_aspects','gogpt_score_policy':'released ep75 binary','gogpt_seen':len(seen),'gogpt_seen_field_missing':unknown_seen}
    manifest['files']={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)
    return manifest
