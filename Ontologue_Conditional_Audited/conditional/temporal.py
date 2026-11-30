"""Fresh experimental-GOA cohort construction from pinned archive inputs.

This prepares a benchmark, not a temporal model or proof of release eligibility.
Before/after GAF files must be genuine dated snapshots, not current-GAF slices.
Only unchanged pre-existing sequences with new experimental annotation evidence
are used. Known data are excluded by accession, aliases and sequence hash.
"""
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import subprocess
from ontologue.io import (Ontology, ROOTS, digest, dump, fasta, gaf, log, table,
                         write_fasta)
from evolution.alignment import AlignmentSearch


def sequence_hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def positive_terms(states):
    """Conservatively exclude terms with contradictory applicable assertions.
    GAF relation-level states are not converted into biological negatives."""
    positive=set(); negative=set()
    for (term,relation),events in states.items():
        if any(e[0] for e in events): positive.add(term)
        if any(not e[0] for e in events): negative.add(term)
    return positive-negative


def identity_bin(identity):
    if identity is None: return 'no-hit'
    if not 0<=identity<=100: raise ValueError('Identity must be a percentage')
    for boundary,name in [(30,'lt30'),(50,'30-50'),(80,'50-80'),(95,'80-95')]:
        if identity<boundary: return name
    return 'ge95'


def expand_aliases(ids, pairs):
    graph=defaultdict(set)
    for a,b in pairs:
        graph[a].add(b); graph[b].add(a)
    seen=set(ids); queue=list(seen)
    while queue:
        for p in graph[queue.pop()]:
            if p not in seen: seen.add(p); queue.append(p)
    return seen


class TemporalCohort:
    def __init__(self, registry, out):
        self.path=Path(registry).resolve(); self.root=self.path.parent
        self.reg=json.loads(self.path.read_text()); self.out=Path(out).resolve()

    def source(self, rec):
        if not all(rec.get(k) for k in ('path','sha256','source','release')):
            raise ValueError('Every temporal input needs source, release, path, SHA256')
        path=(self.root/rec['path']).resolve()
        if digest(path)!=rec['sha256']: raise ValueError(f'Input checksum mismatch: {path}')
        return path

    def build(self, align=True):
        r=self.reg; cutoff=date.fromisoformat(r['cutoff']); end=date.fromisoformat(r['end'])
        if cutoff<date(2024,2,9) or end<=cutoff: raise ValueError('Need a post-Feb-2024 ordered temporal window')
        for k,expected in [('before_gaf',cutoff),('before_fasta',cutoff),('after_gaf',end),('after_fasta',end)]:
            release=date.fromisoformat(r[k]['release_date'])
            if ('before' in k and release>expected) or (k=='after_gaf' and release!=end) or (k=='after_fasta' and not cutoff<=release<=end):
                raise ValueError(f'Incompatible archive release date: {k}')
        # Before snapshots must represent the actual registered cutoff, not an
        # arbitrarily older database that would turn old annotations into gains.
        if date.fromisoformat(r['before_gaf']['release_date'])!=cutoff:
            raise ValueError('Before GAF must be the registered cutoff release')
        if not r.get('archive_eligibility_attestation'):
            raise ValueError('Missing archive and training eligibility attestation')
        old=fasta(self.source(r['before_fasta'])); new=fasta(self.source(r['after_fasta']))
        if date.fromisoformat(r['ontology']['release_date'])>cutoff: raise ValueError('Future ontology release')
        ontology=Ontology(self.source(r['ontology']))
        # A separate historical reference set must be eligible at the cutoff.
        ref=fasta(self.source(r['reference']))
        if date.fromisoformat(r['reference']['release_date'])>cutoff: raise ValueError('Future reference release')
        if not set(ref)<=set(old) or any(old[p]!=s for p,s in ref.items()): raise ValueError('Historical reference FASTA does not match before snapshot')
        exclusions=r['exclude_fastas']
        mandatory={'train','validation','audit','opened_external'}
        if not mandatory<=set(exclusions): raise ValueError('Missing previous-cohort exclusions')
        blocked=set(ref); hashes={sequence_hash(s) for s in ref.values()}
        for name,records in exclusions.items():
            if not isinstance(records,list) or not records: raise ValueError(f'Missing exclusion sources: {name}')
            for rec in records:
                x=fasta(self.source(rec))
                if not x: raise ValueError(f'Empty exclusion FASTA: {name}')
                blocked.update(x); hashes.update(sequence_hash(s) for s in x.values())
        aliases=list(table(self.source(r['aliases']),2)); blocked=expand_aliases(blocked,aliases)
        org={}
        for p,taxon in table(self.source(r['organisms']),2):
            if p in org or not taxon: raise ValueError('Invalid organism mapping')
            org[p]=taxon
        stats=Counter(); allowed={}
        for p,s in new.items():
            if p in blocked or sequence_hash(s) in hashes: stats['previous_overlap']+=1; continue
            if p not in old or old[p]!=s: stats['new_or_changed_sequence']+=1; continue
            if p not in org: stats['missing_organism']+=1; continue
            allowed[p]=s
        log(f'[temporal] stable eligible sequences={len(allowed):,} exclusions={dict(stats)}')
        before,bstat=gaf(self.source(r['before_gaf']),set(allowed),cutoff,experimental=False,ontology=ontology)
        after,astat=gaf(self.source(r['after_gaf']),set(allowed),end,experimental=True,ontology=ontology)
        # The later events are a subset of the verified after-release rows;
        # no second traversal of the potentially enormous GAF archive.
        gain={p:{k:{e for e in events if date.fromisoformat(e[3])>cutoff} for k,events in states.items()} for p,states in after.items()}
        gstat={'unique_relation_events_after_cutoff':sum(len(events) for states in gain.values() for events in states.values())}
        selected={}; known={}; gained={}; full={}; direct={}
        for p,s in allowed.items():
            old_terms=set(ontology.close(dict.fromkeys(positive_terms(before.get(p,{})),1.)))
            after_terms=positive_terms(after.get(p,{})); later=positive_terms(gain.get(p,{})) & after_terms
            post=set(ontology.close(dict.fromkeys(after_terms,1.)))
            novel=set(ontology.close(dict.fromkeys(later,1.)))-old_terms
            if not novel: stats['no_new_experimental_term']+=1; continue
            selected[p]=s; known[p]=old_terms; gained[p]=novel; full[p]=post; direct[p]=later-old_terms
        if not selected: raise ValueError('No eligible fresh experimental annotation gains')
        self.out.mkdir(parents=True,exist_ok=False)
        write_fasta(self.out/'queries.fasta',selected)
        for fname,values in [('known_before.tsv',known),('novel_terms.tsv',gained),('truth_full.tsv',full),('new_direct_experimental.tsv',direct)]:
            with (self.out/fname).open('w') as f:
                for p,terms in sorted(values.items()):
                    for t in sorted(terms): f.write(f'{p}\t{t}\n')
        with (self.out/'organisms.tsv').open('w') as f:
            for p in sorted(selected): f.write(f'{p}\t{org[p]}\n')
        if align:
            threads=int(r.get('threads',16)); search=AlignmentSearch(threads)
            hit=search.run(selected,ref,self.out/'reference_alignment'); values=search.read(hit,selected,ref)
            strata=Counter()
            with (self.out/'identity.tsv').open('w') as f:
                f.write('protein_id\torganism\tmax_retained_identity_pct\tidentity_bin\tquery_coverage\treference_coverage\n')
                for p in sorted(selected):
                    hs=values.get(p,[]); h=max(hs,key=lambda x:(x.identity,x.bits)) if hs else None
                    b=identity_bin(h.identity if h else None); strata[b]+=1
                    f.write(f'{p}\t{org[p]}\t{h.identity if h else ""}\t{b}\t{h.qcov if h else ""}\t{h.scov if h else ""}\n')
            prefix=self.out/'groups'; tmp=self.out/'mmseqs_tmp'
            cmd=['mmseqs','easy-cluster',str(self.out/'queries.fasta'),str(prefix),str(tmp),'--min-seq-id','0.3','-c','0.8','--cov-mode','0','--cluster-mode','1','--threads',str(threads)]
            log('[temporal] '+' '.join(cmd)); subprocess.run(cmd,check=True)
            groups={}
            for g,p in table(str(prefix)+'_cluster.tsv',2):
                if p in groups: raise ValueError('Repeated cluster member')
                groups[p]=g
            if set(groups)!=set(selected): raise ValueError('Incomplete fresh cluster assignments')
            # Enforce exact-sequence grouping even if heuristic clustering missed it.
            group_parent={g:g for g in groups.values()}; seq_groups={}
            def root(g):
                while group_parent[g]!=g: g=group_parent[g]
                return g
            for p,s in selected.items():
                h=sequence_hash(s); g=groups[p]
                if h in seq_groups: group_parent[root(g)]=root(seq_groups[h])
                else: seq_groups[h]=g
            with (self.out/'groups.tsv').open('w') as f:
                for p,g in sorted(groups.items()): f.write(f'{p}\t{root(g)}\n')
        else: strata=Counter()
        report={'cutoff':cutoff.isoformat(),'end':end.isoformat(),'proteins':len(selected),'no_known_before':sum(not x for x in known.values()),'gained_pairs':sum(map(len,gained.values())),'exclusions':dict(stats),'gaf_before':bstat,'gaf_after':astat,'gaf_gains':gstat,'identity_bins':dict(strata),'identity_definition':'maximum identity among retained DIAMOND hits, not exhaustive maximum across all possible alignments','registry_sha256':digest(self.path),'output_hashes':{p.name:digest(p) for p in self.out.iterdir() if p.is_file()},'native_alignment_completed':align,'temporal_training_eligibility_established':False,'scope':'Benchmark construction only. Registry is an attestation; independently verify source dates, aliases and comparator training membership. Do not use ordinary CAFA propagation on novel_terms.tsv without masking known-before terms.'}
        dump(self.out/'manifest.json',report); log(f'[temporal] {len(selected):,} proteins, {report["gained_pairs"]:,} novel pairs')
        return report
