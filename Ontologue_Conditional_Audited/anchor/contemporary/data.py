"""Released annotation corpora, strict sequence joins, cluster-disjoint partitions."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random
import re
import subprocess

from ontologue.io import Ontology, ROOTS, digest, dump, log, table, write_fasta
from ontologue.data import jsonlines, write_rows

DATASET = 'wanglab/bioreason-pro-v2'
NAMESPACES = {'mf': 'molecular_function', 'bp': 'biological_process', 'cc': 'cellular_component'}
ALPHABET = set('ACDEFGHIKLMNPQRSTVWYXBZUO')


def seqhash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def identity(row):
    p, s = row.get('protein_id'), row.get('sequence')
    if not isinstance(p, str) or not p or any(c.isspace() or c=='|' for c in p):
        raise ValueError(f'Invalid accession: {p!r}')
    if not isinstance(s, str) or not s or set(s.upper())-ALPHABET:
        raise ValueError(f'Invalid sequence: {p}')
    return p, s.upper()


class Corpus:
    def __init__(self, ontology):
        self.go = Ontology(ontology)
        self.rows, self.conflicts, self.stats = {}, set(), Counter()

    def add(self, raw, source, blocked_ids, blocked_hashes, historical=False):
        self.stats[f'{source}.read'] += 1
        if not raw.get('sequence'):
            self.stats[f'{source}.missing_sequence'] += 1
            return
        p, s = identity(raw); h = seqhash(s)
        if p in blocked_ids or h in blocked_hashes:
            self.stats[f'{source}.excluded_test_overlap'] += 1
            return
        if p in self.conflicts:
            self.stats[f'{source}.conflicting_accession'] += 1
            return
        labels = set(); direct = set()
        if historical:
            raw_terms = [(t, None) for t in raw['labels']]
        else:
            raw_terms = []
            for asp, ns in NAMESPACES.items():
                for key in (f'go_{asp}', f'go_{asp}_tier2'):
                    if key not in raw:
                        raise ValueError(f'Missing {key} in {source}')
                    terms = raw[key] or []
                    if not isinstance(terms, (list, tuple)):
                        raise ValueError(f'Invalid {key}: {p}')
                    raw_terms.extend((t, ns) for t in terms)
        for t, ns in raw_terms:
            t = self.go.alias.get(t,t)
            if t not in self.go.parents:
                self.stats[f'{source}.unknown_go'] += 1
                continue
            if ns and self.go.aspect[t] != ns:
                raise ValueError(f'Namespace mismatch: {p}, {t}, {ns}')
            direct.add(t)
            labels.update(self.go.ancestors(t))
        labels -= ROOTS
        if not labels:
            self.stats[f'{source}.empty_labels'] += 1
            return
        old = self.rows.get(p)
        if old and old['sequence'] != s:
            del self.rows[p]; self.conflicts.add(p)
            self.stats[f'{source}.conflicting_accession'] += 1
            return
        if old:
            old['labels'] = sorted(set(old['labels']) | labels)
            old['base_labels'] = sorted(set(old['base_labels']) | (direct-ROOTS))
            old['sources'] = sorted(set(old['sources']) | {source})
            self.stats[f'{source}.merged_accession'] += 1
        else:
            self.rows[p] = {'protein_id':p,'sequence':s,'sequence_sha256':h,'labels':sorted(labels),'base_labels':sorted(direct-ROOTS),'sources':[source],'organism':raw.get('organism'),'evidence':raw.get('evidence',{}) if historical else {}}
            self.stats[f'{source}.new_accession'] += 1
        self.stats[f'{source}.mapped_label_pairs'] += len(labels)

    @classmethod
    def acquire(cls, cfg, historic, dest):
        from datasets import load_dataset
        rev = cfg['revision']
        if not re.fullmatch('[a-f0-9]{40}',rev): raise ValueError('Pin dataset revision')
        manifest = json.loads((historic/'manifest.json').read_text())
        for part in ('train','validation','audit'):
            if digest(historic/f'{part}.jsonl') != manifest['outputs'][f'{part}.jsonl']:
                raise ValueError(f'Historical partition changed: {part}')
        # No test annotation fields are consumed. IDs/sequences only for quarantine.
        test = load_dataset(DATASET,'proteins_extra',split='test',revision=rev,streaming=True)
        blocked_ids, blocked_hashes = set(), set()
        for row in test:
            p,s=identity(row); blocked_ids.add(p); blocked_hashes.add(seqhash(s))
        if len(blocked_ids)!=6112: raise ValueError(f'Unexpected test count {len(blocked_ids)}')
        log(f'[data] quarantined {len(blocked_ids):,} external accessions and {len(blocked_hashes):,} sequences; labels unused')
        corpus=cls(cfg['ontology'])
        # Historical development base: do not add old audit labels independently.
        for part in ('train','validation'):
            for row in jsonlines(historic/f'{part}.jsonl'):
                corpus.add(row,'gogpt_base',blocked_ids,blocked_hashes,True)
        for name in ('proteins','proteins_extra'):
            for i,row in enumerate(load_dataset(DATASET,name,split='train',revision=rev,streaming=True),1):
                corpus.add(row,name,blocked_ids,blocked_hashes)
                if i%10000==0: log(f'[data:{name}] read={i:,} retained={len(corpus.rows):,}')
        if not corpus.rows: raise ValueError('Empty corpus')
        dest.mkdir(parents=True,exist_ok=False)
        write_rows(dest/'rows.jsonl', sorted(corpus.rows.values(),key=lambda r:r['protein_id']))
        report={'revision':rev,'sources':['historical GO-GPT train+validation','proteins/train','proteins_extra/train'],'historical_manifest_sha256':digest(historic/'manifest.json'),'ontology_sha256':digest(cfg['ontology']),'counts':dict(corpus.stats),'proteins':len(corpus.rows),'unique_sequences':len({r['sequence_sha256'] for r in corpus.rows.values()}),'conflict_accessions':len(corpus.conflicts),'quarantined_ids':len(blocked_ids),'annotation_provenance':'Released supplied GO tiers; not independently date/evidence verified. Not a 2023 temporal training track.'}
        dump(dest/'quality.json',report)
        dump(dest/'manifest.json',{'config':cfg,'rows_sha256':digest(dest/'rows.jsonl'),'quality_sha256':digest(dest/'quality.json'),'historical_manifest_sha256':report['historical_manifest_sha256'],'ontology_sha256':report['ontology_sha256']})
        log(f'[data] {report}'); return corpus.rows


class Partitions:
    def __init__(self, cfg): self.cfg=cfg

    @staticmethod
    def assign(rows, groups, seed, fraction):
        # Merge exact sequences even when MMseqs returns separate clusters.
        parent={g:g for g in set(groups.values())}
        def root(g):
            while parent[g]!=g:
                parent[g]=parent[parent[g]]; g=parent[g]
            return g
        seen={}
        for p,r in rows.items():
            h=r['sequence_sha256']; g=groups[p]
            if h in seen: parent[root(g)]=root(seen[h])
            else: seen[h]=g
        groups={p:root(g) for p,g in groups.items()}
        sizes=Counter(groups.values()); order=sorted(sizes); random.Random(seed).shuffle(order)
        counts=Counter(); assignment={}; target=len(rows)*fraction
        for g in order:
            k='validation' if counts['validation']<target else 'audit' if counts['audit']<target else 'train'
            assignment[g]=k; counts[k]+=sizes[g]
        return groups,assignment

    def build(self, rows, out, ontology, provenance):
        out.mkdir(parents=True,exist_ok=False); work=out/'cluster'; work.mkdir()
        fa=work/'all.fasta'; write_fasta(fa,{p:r['sequence'] for p,r in rows.items()})
        c=self.cfg; opt=['--min-seq-id',str(c['identity']),'-c',str(c['coverage']),'--cov-mode','0','--threads',str(c['threads'])]
        prefix=work/'clusters'
        cmd=['mmseqs','easy-cluster',str(fa),str(prefix),str(work/'tmp'),*opt,'--cluster-mode','1']
        log('[cluster] '+' '.join(cmd)); subprocess.run(cmd,check=True)
        groups={}
        for g,p in table(str(prefix)+'_cluster.tsv',2):
            if p in groups: raise ValueError('Duplicate cluster assignment')
            groups[p]=g
        if set(groups)!=set(rows): raise ValueError('Incomplete clusters')
        groups,parts=self.assign(rows,groups,c['seed'],c['fraction']); rounds=[]
        # Remove every held-out group implicated in a cross-partition hit from holdout.
        # Re-run searches after repair; never silently accept remaining hits.
        for step in range(4):
            seq={k:{p:r['sequence'] for p,r in rows.items() if parts[groups[p]]==k} for k in ('train','validation','audit')}
            if min(map(len,seq.values()))<c['minimum_partition']: raise ValueError('Partition too small after homology repair')
            for k,v in seq.items(): write_fasta(work/f'{k}.fasta',v)
            repairs=set(); counts={}
            for a,b in [('validation','train'),('audit','train'),('audit','validation')]:
                hit=work/f'{a}-{b}-{step}.tsv'
                cmd=['mmseqs','easy-search',str(work/f'{a}.fasta'),str(work/f'{b}.fasta'),str(hit),str(work/f'tmp-{a}-{b}-{step}'),*opt,'-s','7.5','--max-seqs','1000','--format-output','query,target,pident,qcov,tcov']
                log('[verify] '+' '.join(cmd)); subprocess.run(cmd,check=True); n=0
                for p,q,*_ in table(hit,5):
                    if p not in seq[a] or q not in seq[b]: raise ValueError('Unexpected verification hit')
                    repairs.add(groups[p]); n+=1
                    if b!='train': repairs.add(groups[q])
                counts[f'{a}-{b}']=n
            rounds.append({'round':step,'counts':{k:len(v) for k,v in seq.items()},'hits':counts,'groups_to_move':len(repairs)})
            log(f'[split] {rounds[-1]}')
            if not repairs: break
            for g in repairs: parts[g]='train'
        else: raise RuntimeError('Cross-partition hits remain; refusing fit')
        for k in ('train','validation','audit'):
            selected=[]
            for p in sorted(rows):
                if parts[groups[p]]==k: selected.append({**rows[p],'group':groups[p],'partition':k})
            write_rows(out/f'{k}.jsonl',selected)
        report={'rounds':rounds,'identity':c['identity'],'coverage':c['coverage'],'groups':len(set(groups.values())),'limitation':'Heuristic search, not exhaustive homology proof; previously accessed external benchmark excluded only by ID and exact sequence.'}
        dump(out/'quality.json',report)
        dump(out/'manifest.json',{'config':{'ontology':str(ontology)},'inputs':{'ontology':digest(ontology),'corpus':digest(provenance)},'outputs':{p.name:digest(p) for p in out.glob('*.jsonl')},'split_report_sha256':digest(out/'quality.json')})
        return report
