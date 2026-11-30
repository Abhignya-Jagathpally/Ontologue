"""Reuse only verified sequence-matched embeddings of the same pinned encoder."""
import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from ontologue.io import digest, dump, log
from ontologue.data import jsonlines
import competitive_stage as native


class ReusableFeatures:
    def __init__(self, cache, old_prepared, old_cache):
        self.cache=cache; self.old={}; self.by_hash={}
        old_prepared=Path(old_prepared); root=Path(old_cache)/cache.spec['key']
        if not (root/'identity.json').exists():
            log('[reuse] no historical embedding cache; extracting all'); return
        identity=json.loads((root/'identity.json').read_text())
        expected=cache.identity
        if any(identity.get(k)!=expected[k] for k in ('model','pooling')):
            log('[reuse] incompatible encoder or pooling; extracting all'); return
        if identity['prepared']!=digest(old_prepared/'manifest.json'):
            raise ValueError('Historical feature cache prepared identity mismatch')
        manifest=json.loads((old_prepared/'manifest.json').read_text())
        for part in ('train','validation'):
            if not (root/f'{part}.json').exists(): continue
            path=old_prepared/f'{part}.jsonl'
            if digest(path)!=manifest['outputs'][path.name]: raise ValueError('Historical data changed')
            rows=list(jsonlines(path)); meta=json.loads((root/f'{part}.json').read_text()); file=root/f'{part}.npy'
            if meta['ids']!=[r['protein_id'] for r in rows] or digest(file)!=meta['sha256']:
                raise ValueError('Historical feature order/hash mismatch')
            x=np.load(file,mmap_mode='r',allow_pickle=False)
            if list(x.shape)!=meta['shape'] or not np.isfinite(x).all(): raise ValueError('Invalid historical features')
            self.old[part]=x
            for i,r in enumerate(rows): self.by_hash.setdefault(r['sequence_sha256'],(part,i))
        log(f'[reuse] verified {len(self.by_hash):,} unique sequence embeddings')

    def extract(self,part,device,budget):
        c=self.cache; root=c.root; target=root/f'{part}.npy'; meta=root/f'{part}.json'
        if meta.exists(): c.load(part); return
        if target.exists(): raise ValueError(f'Uncommitted cache array {target}; preserve/inspect before removal')
        rows=c.cohort.rows[part]; missing=[i for i,r in enumerate(rows) if r['sequence_sha256'] not in self.by_hash]
        log(f'[reuse:{part}] reused={len(rows)-len(missing):,} new={len(missing):,}')
        if len(missing)==len(rows): c.extract(part,device,budget); return
        dim=next(iter(self.old.values())).shape[1]
        new=None
        if missing:
            cohort=SimpleNamespace(sha=c.cohort.sha+':missing:'+part,rows={part:[rows[i] for i in missing]})
            extra=native.FeatureCache(root/'missing'/part,c.spec,cohort)
            extra.extract(part,device,budget); new=extra.load(part)
            if new.shape[1]!=dim: raise ValueError('Feature width mismatch')
        tmp=root/f'{part}.tmp.npy'; x=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(rows),dim))
        mi=0
        for i,r in enumerate(rows):
            match=self.by_hash.get(r['sequence_sha256'])
            if match: x[i]=self.old[match[0]][match[1]]
            else: x[i]=new[mi]; mi+=1
        x.flush(); del x; tmp.rename(target)
        dump(meta,{'sha256':digest(target),'shape':[len(rows),dim],'ids':[r['protein_id'] for r in rows],'reused':len(rows)-len(missing),'new':len(missing)})
        c.load(part)
