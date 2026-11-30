"""Construct a temporally filtered observed-state panel without invented negatives."""
from collections import defaultdict, Counter
from pathlib import Path
import json, hashlib
from .io import *

def prepare(cfg,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    for k in ('reference_gaf_release','target_gaf_release','sequence_release','family_release','ontology_release'):
        if not cfg[k]: raise ValueError(f'Missing release date: {k}')
    start,end=day(cfg['cutoff']),day(cfg['target_end'])
    if not (day(cfg['reference_gaf_release'])<=start<day(cfg['target_gaf_release'])<=end): raise ValueError('Invalid GAF release window')
    if any(day(cfg[k])>start for k in ('sequence_release','family_release','ontology_release')): raise ValueError('Evidence release postdates cutoff')
    seq=fasta(cfg['fasta']); go=Ontology(cfg['ontology']); family={}
    for p,g in table(cfg['families'],2):
        if p in family and family[p]!=g: raise ValueError(f'Conflicting family for {p}')
        family[p]=g
    eligible=set(seq)&set(family)
    log(f'[prepare] sequences={len(seq):,}; mapped families={len(eligible):,}; GO terms={len(go.parents):,}')
    prior,ps=gaf(cfg['reference_gaf'],eligible,day(cfg['reference_gaf_release']),experimental=False,ontology=go)
    after,ts=gaf(cfg['target_gaf'],eligible,day(cfg['target_gaf_release']),start=start,ontology=go)
    # Direct state only; remove contradictory state or prior known annotation (including inherited positives).
    states={}; conflicts=0; prior_excluded=0
    for p,terms in after.items():
        for (t,r),rows in terms.items():
            old=prior.get(p,{})
            if any(r==rr and ((any(y==1 for y,*_ in records) and t in go.ancestors(tt)) or (any(y==0 for y,*_ in records) and tt in go.ancestors(t))) for (tt,rr),records in old.items()):
                prior_excluded+=1; continue
            if len({x[0] for x in rows})!=1: conflicts+=1; continue
            states.setdefault(p,{})[t+'|'+r]=sorted(rows)
    refs={}
    query_hash={seq[p] for p in states}
    for p,terms in prior.items():
        if p in states or seq[p] in query_hash: continue
        for (t,r),rows in terms.items():
            if any(x[0]==0 for x in rows): continue
            positive=[x for x in rows if x[0]==1 and x[2] in EXPERIMENTAL]
            if positive: refs.setdefault(p,{})[t+'|'+r]=sorted(positive)
    # Reject cross-family identical sequences rather than permit obvious leakage.
    groups={}; conflict_seq=set()
    for p in set(refs)|set(states):
        s=seq[p]; g=family[p]
        if s in groups and groups[s]!=g: conflict_seq.add(s)
        groups[s]=g
    states={p:v for p,v in states.items() if seq[p] not in conflict_seq}
    refs={p:v for p,v in refs.items() if seq[p] not in conflict_seq}
    write_fasta(out/'query.fasta',{p:seq[p] for p in states}); write_fasta(out/'reference.fasta',{p:seq[p] for p in refs})
    dump(out/'states.json',states); dump(out/'references.json',refs); dump(out/'families.json',{p:family[p] for p in set(states)|set(refs)})
    counts=Counter(str(v[0][0]) for terms in states.values() for v in terms.values())
    report={'query_proteins':len(states),'reference_proteins':len(refs),'query_states':dict(counts),'prior_excluded':prior_excluded,'contradictory_states':conflicts,'cross_family_exact_sequences_excluded':len(conflict_seq),'prior_gaf':ps,'target_gaf':ts,'interpretation':'Observed direct experimental state; not a demonstrated ancestral gain/loss event.'}
    dump(out/'coverage.json',report)
    files=['query.fasta','reference.fasta','states.json','references.json','families.json','coverage.json']
    inputs=['fasta','families','ontology','reference_gaf','target_gaf']
    dump(out/'manifest.json',{'configuration':cfg,'inputs':{k:digest(cfg[k]) for k in inputs},'outputs':{k:digest(out/k) for k in files}})
    log(f'[prepare] {report}')
    if not states or not refs: raise RuntimeError('No eligible queries/references; inspect coverage.json')
