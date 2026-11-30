import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from functional.representation import MeanResidues, ProjectionTrainer
from functional.retrieval import AnnotationVote, Neighbours, labels, read_hits
from functional.evaluation import CandidateAudit


class Experiment:
    def __init__(self, args):
        self.args = args
        self.repo = Path(args.repo).resolve()
        self.run = Path(args.run).resolve()
        self.out = Path(args.out).resolve()
        if self.out == self.run or self.run in self.out.parents:
            raise ValueError('Output must be outside the locked run')
        self.cfg = yaml.safe_load(Path(args.config).read_text())
        sys.path.insert(0, str(self.repo))
        spec = importlib.util.spec_from_file_location('legacy_ontologue_main', self.repo/'main.py')
        self.legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.legacy)

    def execute(self):
        from ontologue.util import digest, seed_everything, write_json
        from ontologue.partition import Cohorts
        from ontologue.retrieval import HomologyTransfer, Hit
        from ontologue.routing import identity_bins
        from ontologue.sequence import ResidueStore
        from ontologue.report import weights
        from ontologue.ontology import Ontology, Vocabulary
        from ontologue.data import load_proteins
        import os
        os.chdir(self.repo)
        cfg = yaml.safe_load((self.run/'config.yaml').read_text())
        lock = json.loads((self.run/'lock.json').read_text())
        for name, expected in lock['files'].items():
            if digest(self.run/name)!=expected:
                raise ValueError(f'Locked artifact changed: {name}')
        for name, expected in lock['source'].items():
            if digest(self.repo/name)!=expected:
                raise ValueError(f'Locked source changed: {name}')
        if digest(cfg['ontology'])!=lock['ontology_sha256'] or (cfg['ia'] and digest(cfg['ia'])!=lock['ia_sha256']):
            raise ValueError('Ontology or IA changed')
        if cfg['mode'] not in ('real','fixture'):
            raise ValueError('Use full real or fixture run')
        self.out.mkdir(parents=True, exist_ok=False)
        seed_everything(self.cfg['seed']); torch.set_num_threads(self.cfg['torch_threads'])
        device = torch.device(self.args.device)
        if device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        ontology = Ontology(cfg['ontology'])
        rows = load_proteins(cfg['data']['development'], ontology, 'dev')
        if self.legacy.Pipeline.fingerprint(rows)!=lock['development_fingerprint']:
            raise ValueError('Development data changed')
        cohorts = Cohorts.restore(rows, self.run/'splits.json')
        train, early, audit = (cohorts[x] for x in ('train','early','audit'))
        vocab = Vocabulary(ontology,[p.labels for p in train]); ia = weights(vocab,cfg['ia'])
        if vocab.terms!=json.loads((self.run/'vocabulary.json').read_text()):
            raise ValueError('Vocabulary changed')
        if self.args.cache:
            cache = Path(self.args.cache).resolve()
        elif cfg['cache'].get('shared_root'):
            import hashlib
            key = hashlib.sha256(json.dumps([cfg['encoder'], sorted({hashlib.sha256(p.sequence.encode()).hexdigest() for p in rows})],sort_keys=True).encode()).hexdigest()
            cache = Path(cfg['cache']['shared_root'])/key
        else:
            cache = self.run/'residue_cache'
        if not (cache/'manifest.json').exists():
            if cfg['mode']!='fixture':
                raise FileNotFoundError(f'Residue cache missing: {cache}; pass --cache')
            cache = self.out/'fixture_cache'
            ResidueStore(cache,rows,cfg['encoder'],device,cfg['cache']['batch_size'])
        store = MeanResidues(cache,train+early+audit,cfg['encoder'])
        x, v, z = (store.pool(c) for c in (train,early,audit))
        y, vy, zy = (labels(c,vocab) for c in (train,early,audit))
        print(f'[labels] training={y.shape}, nnz={y.nnz}; early={vy.shape}; audit={zy.shape}',flush=True)
        settings = dict(self.cfg['projection'],seed=self.cfg['seed'])
        trainer = ProjectionTrainer(settings,vocab,device)
        model, history = trainer.fit(x,y,v,vy)
        torch.save(model.state_dict(),self.out/'projection.pt'); write_json(self.out/'history.json',history)
        px,pz = trainer.encode(model,x),trainer.encode(model,z)
        r_cfg = dict(cfg['retrieval'])
        if cfg['mode']=='real':
            r_cfg['method']='cached'
        transfer=HomologyTransfer(vocab,train,r_cfg,self.out)
        if cfg['mode']=='real':
            hits=read_hits(self.run/'audit.hits.tsv',audit,train,Hit,r_cfg['top_k'])
        else:
            hits=transfer.search(audit,'audit')
        k=self.cfg['neighbours']; temp=self.cfg['temperature']
        raw,projected=Neighbours(x,k,device,temp),Neighbours(px,k,device,temp)
        raw_l2=Neighbours(x,self.cfg["euclidean_neighbours"],device,temp,"euclidean")
        projected_l2=Neighbours(px,self.cfg["euclidean_neighbours"],device,temp,"euclidean")
        vote=AnnotationVote(y,vocab); report=CandidateAudit(vocab,ia,self.cfg['budgets'])
        for start in range(0,len(audit),self.cfg['query_batch']):
            end=min(start+self.cfg['query_batch'],len(audit)); batch=audit[start:end]
            ev=transfer.transfer(batch,hits,'audit_batch')
            a=vote.predict(*raw.search(z[start:end])); b=vote.predict(*projected.search(pz[start:end]))
            # Max is a fixed diagnostic ranker, not a calibrated ensemble.
            models={'homology':ev.scores,'raw_embedding':a,'projected_embedding':b,
                    'raw_embedding_l2':vote.predict(*raw_l2.search(z[start:end])),
                    'projected_embedding_l2':vote.predict(*projected_l2.search(pz[start:end])),
                    'homology_plus_raw_max':np.maximum(ev.scores,a), 'homology_plus_projected_max':np.maximum(ev.scores,b)}
            if any(vocab.violations(p) for p in models.values()):
                raise ValueError('Hierarchy violation')
            bins=np.full(len(batch),'unassigned',dtype=object)
            for name, mask in identity_bins(ev).items():
                bins[mask]=name
            if 'unassigned' in bins:
                raise ValueError('Unassigned identity bin')
            report.update(models,zy[start:end].toarray(),ev.scores,batch,bins)
            print(f'[audit] {end:,}/{len(audit):,} queries; scores={ev.scores.shape}',flush=True)
        write_json(self.out/'candidate_metrics.json',report.report())
        write_json(self.out/'paired_recall.json',report.paired(self.cfg['bootstrap'],self.cfg['seed']))
        write_json(self.out/'manifest.json',{'mode':cfg['mode'],'parent_lock_sha256':digest(self.run/'lock.json'),
            'configuration':self.cfg,'train':len(train),'early':len(early),'audit':len(audit),'external_opened':False,
            'status':'exploratory candidate retrieval; not official CAFA or SOTA'})
        print(f'[complete] {self.out}; no external test loaded',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True); p.add_argument('--run',required=True)
    p.add_argument('--out',required=True); p.add_argument('--config',default='configs/pilot.yaml')
    p.add_argument('--cache'); p.add_argument('--device',default='cpu')
    Experiment(p.parse_args()).execute()


if __name__=='__main__':
    main()
