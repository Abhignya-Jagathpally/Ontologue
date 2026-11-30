"""Matched external evaluation of already-produced native prediction files.

No training, no threshold selection from external truth, no synthetic native
scores. The registry's provenance is a researcher attestation, not proof of
training eligibility. This evaluator cannot establish eligibility on its own.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import competitive_stage as native
from ontologue.io import digest, dump, fasta, predictions, ROOTS, log
from evolution.pipeline import Anchor, metrics_mean
from evolution.statistics import paired_cluster


class Benchmark:
    def __init__(self, config, registry, out):
        self.cfg=config; self.registry_path=Path(registry).resolve(); self.root=self.registry_path.parent; self.reg=json.loads(self.registry_path.read_text()); self.out=Path(out).resolve(); self.anchor=Anchor(config)

    def artifact(self, rec):
        path=(self.root/rec['path']).resolve()
        if digest(path)!=rec['sha256']: raise ValueError(f'Benchmark artifact checksum mismatch: {path}')
        return path

    def run(self):
        a=self.anchor; r=self.reg
        if r['ontology_sha256']!=digest(a.cohort.ontology) or r['ia_sha256']!=digest(a.cfg['ia']): raise ValueError('Comparator protocol differs from locked ontology/IA')
        sequences=fasta(self.artifact(r['fasta'])); known={x['protein_id'] for x in a.refs+a.rows}; hashes={x['sequence_sha256'] for x in a.refs+a.rows}
        # Exclude the previously opened audit and BioReason-Pro benchmark too.
        audit=a.run/'prepared/audit.jsonl'
        if digest(audit)!=a.cohort.manifest['outputs']['audit.jsonl']: raise ValueError('Audit identity changed')
        for x in native.jsonlines(audit): known.add(x['protein_id']); hashes.add(x['sequence_sha256'])
        for p,s in fasta(a.run/'benchmark/queries.fasta').items(): known.add(p); hashes.add(hashlib.sha256(s.encode()).hexdigest())
        if set(sequences)&known or any(hashlib.sha256(s.encode()).hexdigest() in hashes for s in sequences.values()): raise ValueError('Previously used accession or exact sequence in confirmation')
        truth={p:set() for p in sequences}; group={}
        with open(self.artifact(r['truth'])) as f:
            for line in f:
                p,t=line.rstrip('\n').split('\t');
                if p not in truth or t not in a.onto.parents: raise ValueError('Truth outside fixed cohort or ontology')
                truth[p].add(t)
        with open(self.artifact(r['groups'])) as f:
            for line in f:
                p,g=line.rstrip('\n').split('\t')
                if p in group or p not in sequences: raise ValueError('Invalid group mapping')
                group[p]=g
        if set(group)!=set(sequences) or any(not x for x in truth.values()): raise ValueError('Incomplete truth or cluster mapping')
        rows=[{'protein_id':p,'sequence':s,'labels':sorted(a.onto.close(dict.fromkeys(truth[p],1.))),'group':group[p]} for p,s in sequences.items()]; ev=a.model.evaluator(rows)
        required=set(r['required_methods']); methods=r['methods']
        if set(methods)!=required|{'ontologue'} or not required: raise ValueError('Missing preregistered comparator')
        if not r.get('protocol') or not r.get('training_eligibility_attestation'): raise ValueError('Missing benchmark provenance')
        self.out.mkdir(); (self.out/'predictions').mkdir(); results={}; ext={}; matrices={}; thresholds={}
        for name,rec in methods.items():
            if not all(rec.get(k) for k in ('source','revision','information_track','eligibility','thresholds')): raise ValueError(f'Missing native provenance: {name}')
            if rec['information_track']!=r['information_track']: raise ValueError('Incompatible information track')
            values,meta=predictions(self.artifact(rec),set(sequences)); rr=[]; cc=[]; vv=[]
            for p,terms in values.items():
                for t,v in terms.items():
                    if t not in ev.o.idx: raise ValueError(f'Unknown prediction term {t}')
                    rr.append(ev.ix[p]); cc.append(ev.o.idx[t]); vv.append(v)
            q=sp.csr_matrix((vv,(rr,cc)),shape=(len(rows),len(ev.o.terms)),dtype=np.float32); matrices[name]=q
            t=rec['thresholds'];
            if set(t)!=set(native.ASPECTS) or not all(0<float(x)<=1 for x in t.values()): raise ValueError('Invalid preregistered thresholds')
            thresholds[name]=t; results[name]=ev.score(q,t); ext[name]=metrics_mean(native.extended_metrics(ev,q,t)); ev.export(self.out/'predictions'/f'{name}.tsv',q)
            log(f'[benchmark:{name}] {results[name]["mean_fixed_f"]:.6f}')
        ev.truth.to_csv(self.out/'truth.tsv',sep='\t',header=False,index=False); native.official(a.cfg,self.out)
        df=pd.read_csv(self.out/'official/evaluation_all.tsv',sep='\t'); by=df.groupby(['filename','ns']).agg(Fmax=('f','max'),IA_Fmax=('f_w','max'),Smin=('s','min'),IA_Smin=('s_w','min')).reset_index(); means=by.groupby('filename')[['Fmax','IA_Fmax','Smin','IA_Smin']].mean(); means.to_csv(self.out/'official_means.tsv',sep='\t'); official={str(k).removesuffix('.tsv'):v for k,v in means.to_dict('index').items()}
        if set(official)!=set(methods) or not np.isfinite(means.to_numpy()).all() or any(df[df.filename==f'{n}.tsv'].ns.nunique()!=3 for n in methods): raise ValueError('Official evaluation incomplete')
        components=native.components(ev,matrices['ontologue'],thresholds['ontologue']); paired={n:paired_cluster(components,native.components(ev,matrices[n],thresholds[n]),self.cfg['bootstrap'],len(required),self.cfg['seed']) for n in sorted(required)}
        gates={k:all(ext['ontologue'][k]>ext[n][k] for n in required) for k in ext['ontologue']}; gates.update({k:all(official['ontologue'][k]>official[n][k] if k.endswith('Fmax') else official['ontologue'][k]<official[n][k] for n in required) for k in official['ontologue']}); gates['fixed_ia_f_ci']=all(v['delta']['mean']['lo']>0 for v in paired.values())
        dump(self.out/'metrics.json',results); dump(self.out/'extended.json',ext); dump(self.out/'paired.json',paired); dump(self.out/'status.json',{'registered_metric_gate_passed':all(gates.values()),'checks':gates,'registry_sha256':digest(self.registry_path),'sota_established':False,'reason':'Native execution and complete temporal/biological eligibility require independent verification; this code compares provided outputs only.'})
