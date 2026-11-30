"""Checkpoint-only query prediction. Ground truth is not an inference argument."""
from pathlib import Path
import hashlib
import json
import numpy as np
import scipy.sparse as sp
import torch
from ontologue.io import digest, dump, fasta, log, ROOTS
from .pipeline import Study, ROOT
from .biology import BiologicalStore
from .encoders import ResidueEncoder
from .data import ProteinEvidence
from .trainer import Trainer
from .frontier import reverse_rank, FrontierDecoder


class Inference:
    def __init__(self, run, out, device=None, biological_manifest=None):
        self.run=Path(run).resolve(); self.out=Path(out).resolve()
        self.manifest=json.loads((self.run/'model_manifest.json').read_text()); self.lock=json.loads((self.run/'run_lock.json').read_text())
        if self.manifest['selection_sha256']!=digest(self.run/'selection.json') or self.manifest['run_lock_sha256']!=digest(self.run/'run_lock.json'): raise ValueError('Model or selection lock mismatch')
        for file,sha in self.lock['source'].items():
            if digest(ROOT/file)!=sha: raise ValueError(f'Inference source changed: {file}')
        for file,sha in self.manifest['checkpoints'].items():
            if digest(self.run/'fit'/file)!=sha: raise ValueError(f'Checkpoint changed: {file}')
        if digest(self.run/'frontier.json')!=self.manifest['frontier_sha256']: raise ValueError('Frontier calibration changed')
        self.selection=json.loads((self.run/'selection.json').read_text()); cfg=dict(self.lock['config']); cfg['output']=str(self.out)
        if device: cfg['device']=device
        if biological_manifest: cfg['biological_manifest']=str(Path(biological_manifest).resolve())
        if cfg['biology_mode']=='required' and not biological_manifest: raise ValueError('Supply query-specific eligible biological manifest for this full-biology model')
        self.study=Study(cfg); self.cfg=cfg; self.study.check(); self.anchor=self.study.anchor
        if digest(self.anchor.run/'policy_lock.json')!=self.lock['anchor_policy_sha256']: raise ValueError('Anchor changed')

    def run_queries(self, fasta_path, reverse=None):
        rows=[{'protein_id':p,'sequence':s,'sequence_sha256':hashlib.sha256(s.encode()).hexdigest(),'labels':[],'group':p} for p,s in fasta(fasta_path).items()]
        if not rows: raise ValueError('Empty query FASTA')
        self.out.mkdir(); a=self.anchor; cfg=self.cfg
        features=a.model.query_features(rows,self.out/'query_features')
        refs,hits,terms,ns,y,priors,baselines=self.study.prepare(rows,features,self.out/'context')
        if terms!=self.manifest['terms']: raise ValueError('Vocabulary changed')
        winner=self.selection['winner']
        if winner=='anchor':
            prediction=baselines['anchor']; log('[predict] rejected candidate; original anchor and thresholds preserved')
        elif winner in ('full','full-sites'):
            cache=Path(cfg['cache']); path=cache/'functions'/'functions.npy'
            if digest(path)!=self.manifest['text_features_sha256']: raise ValueError('GO representations changed')
            tfeat=np.load(path,allow_pickle=False); residue=ResidueEncoder(a.cfg['encoders']['esm650'],cfg['device'],cache/'residues'); residue.materialize(rows)
            bio=BiologicalStore(cfg.get('biological_manifest'),refs,cfg['biology_mode']=='required'); data=ProteinEvidence(rows,features,priors,y,ns,hits,terms,a.onto,refs,residue,bio,{**cfg,'profile_directory':str(self.out/'profiles')}); counts=np.array([a.model.counts[a.model.go.idx[t]] for t in terms]); trainer=Trainer(data,tfeat,counts,len(refs),cfg,cfg['device'])
            indices=np.arange(len(rows)); seed=cfg['seed']; model=trainer.new(seed); model.load_state_dict(torch.load(self.run/'fit'/f'global-{seed}.pt',map_location=cfg['device'],weights_only=True)); data.proposals,_=trainer.predict(model,indices,'global',False); del model
            models=trainer.load_ensemble(winner,self.run/'fit',cfg['seeds'])
            score,_=trainer.predict_ensemble(models,indices,winner,False)
            prediction=a.model.evaluator(rows).lift(score,terms)
        else: raise ValueError(f'Unexpected selection {winner}')
        ev=a.model.evaluator(rows); ev.export(self.out/'predictions.tsv',prediction)
        # Export true-path closed score matrix for deterministic annotation sets
        # and reverse retrieval; raw CAFA export remains unchanged.
        from cafa6.knn_sharp import to_submission
        closed=[]
        for i in range(0,len(rows),128):
            p=to_submission(prediction[i:i+128],top_k=1500,min_score=.01); closed.append(ev.o.propagate_max(p) if p.nnz else p)
        closed=sp.vstack(closed,format='csr'); thresholds=self.selection['thresholds']; by_ns=np.asarray(ev.o.ns)
        with (self.out/'annotations.tsv').open('w') as f:
            for i,r in enumerate(rows):
                p=closed.getrow(i)
                for j,s in zip(p.indices,p.data):
                    from competitive_stage import ASPECTS
                    t=ev.o.terms[j]
                    if t not in ROOTS and s>=thresholds[ASPECTS[by_ns[j]]]: f.write(f'{r["protein_id"]}\t{t}\t{s:.6f}\n')
        # Separate calibrated frontier output, using exactly the raw score
        # representation it was fitted on (before CAFA export/propagation).
        fspec=json.loads((self.run/'frontier.json').read_text())
        if fspec['winner']!=winner: raise ValueError('Frontier winner differs from selected predictor')
        decoder=FrontierDecoder(a.onto,terms).restore(fspec['coef'],fspec['intercept'])
        raw=prediction[:,[ev.o.idx[t] for t in terms]].tocsr()
        with (self.out/'frontier.tsv').open('w') as f:
            for i in range(0,len(rows),64):
                for row,selected in zip(rows[i:i+64],decoder.decode(raw[i:i+64].toarray())):
                    for t in sorted(selected): f.write(f'{row["protein_id"]}\t{t}\n')
        if reverse: dump(self.out/'reverse.json',reverse_rank(closed,ev.o.terms,[r['protein_id'] for r in rows],reverse))
        dump(self.out/'manifest.json',{'fasta_sha256':digest(fasta_path),'predictions_sha256':digest(self.out/'predictions.tsv'),'annotations_sha256':digest(self.out/'annotations.tsv'),'frontier_sha256':digest(self.out/'frontier.tsv'),'training_run_lock_sha256':digest(self.run/'run_lock.json'),'winner':winner,'thresholds':thresholds,'scope':'checkpoint-only predictions; no truth input; not an independent benchmark by itself'})
        log(f'[predict] exported {len(rows)} proteins; winner={winner}')
