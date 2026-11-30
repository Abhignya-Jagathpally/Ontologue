import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import numpy as np
import torch
import yaml
from ontologue.audit import assess, diagnostics, select_global
from ontologue.benchmark import load_comparator
from ontologue.calibration import AspectCalibration
from ontologue.data import load_proteins, audit_overlap
from ontologue.evidence import EvidenceTable
from ontologue.metrics import fixed_thresholds, report, paired_group_ci
from ontologue.ontology import Ontology, Vocabulary
from ontologue.partition import Cohorts, query_groups
from ontologue.report import export_predictions, official, weights
from ontologue.retrieval import HomologyTransfer
from ontologue.routing import EvidenceRouter, fallback, global_mix, identity_bins
from ontologue.sequence import ResidueStore, GOFunctionHead
from ontologue.training import SequenceTrainer, targets
from ontologue.util import digest, log, seed_everything, write_json


class Pipeline:
    def __init__(self,config_path,run,stage):
        self.cfg=yaml.safe_load(os.path.expandvars(Path(config_path).read_text()))
        self.work=Path(run).resolve(); self.stage=stage
        if re.search(r'\$\{[^}]+\}',yaml.safe_dump(self.cfg)):
            raise ValueError('Unresolved environment variable in configuration')
        self.fixture=self.cfg['mode']=='fixture'
        if self.cfg['mode'] not in ('fixture','real','pilot'):
            raise ValueError('Unknown mode')
        if any(self.fixture!=(value=='fixture') for value in (self.cfg['split']['method'],self.cfg['retrieval']['method'],self.cfg['encoder']['kind'])):
            raise ValueError('Do not mix fixture and real stages')
        if not self.fixture and not self.cfg['ia']:
            raise ValueError('Real and pilot configurations require matching IA')
        if stage=='develop':
            self.work.mkdir(parents=True,exist_ok=False)
            (self.work/'config.yaml').write_text(yaml.safe_dump(self.cfg,sort_keys=False))
        elif self.cfg!=yaml.safe_load((self.work/'config.yaml').read_text()):
            raise ValueError('Configuration differs from locked development run')
        self.device=torch.device(self.cfg['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        torch.set_num_threads(self.cfg['torch_threads']); seed_everything(self.cfg['seed'])
        self.ontology=Ontology(self.cfg['ontology'])

    @staticmethod
    def fingerprint(rows):
        h=hashlib.sha256()
        for p in sorted(rows,key=lambda p:p.accession):
            h.update(json.dumps([p.accession,p.sequence,sorted(p.raw_labels)],separators=(',',':')).encode()+b'\n')
        return h.hexdigest()

    def load(self):
        rows=load_proteins(self.cfg['data']['development'],self.ontology,'dev')
        if len(rows)<self.cfg['data']['min_rows']:
            raise ValueError(f'Insufficient development proteins: {len(rows)}')
        if self.cfg['mode']=='pilot':
            count=self.cfg['data']['pilot_rows']
            if count<10000 or count>len(rows):
                raise ValueError('Invalid pilot sample count')
            idx=np.sort(np.random.default_rng(self.cfg['seed']).choice(len(rows),count,replace=False))
            rows=[rows[i] for i in idx]; log(f'[data] pilot sample={len(rows):,}; not full-scale evidence')
        return rows

    def init_vocabulary(self,train):
        self.vocab=Vocabulary(self.ontology,[p.labels for p in train]); self.ia=weights(self.vocab,self.cfg['ia'])
        if not np.isfinite(self.ia).all() or any(self.ia[self.vocab.aspects==a].sum()<=0 for a in set(self.vocab.aspects)):
            raise ValueError('Invalid IA weights by aspect')

    def make_trainer(self,rows,root):
        cache_root=root/'residue_cache'
        if self.cfg['cache'].get('shared_root'):
            key=hashlib.sha256(json.dumps([self.cfg['encoder'],sorted({hashlib.sha256(p.sequence.encode()).hexdigest() for p in rows})],sort_keys=True).encode()).hexdigest()
            cache_root=Path(self.cfg['cache']['shared_root'])/key
        store=ResidueStore(cache_root,rows,self.cfg['encoder'],self.device,self.cfg['cache']['batch_size'])
        model=GOFunctionHead(store.dimension,self.vocab,self.cfg['model'])
        return SequenceTrainer(model,store,self.vocab,self.cfg['training'],self.device)

    def cohort_evidence(self,transfer,trainer,rows,name):
        hits=transfer.search(rows,name); ev=transfer.transfer(rows,hits,name)
        q=trainer.predict(rows,name); y=targets(rows,self.vocab)
        log(f'[cohort:{name}] label_pairs={y.shape}, positive_pairs={int(y.sum()):,}, identity_bins={ {k:int(v.sum()) for k,v in identity_bins(ev).items()} }')
        return hits,ev,q,y

    def predictions(self,transfer,router,q,ev,alpha):
        routed,gates=router.predict(q,ev,self.vocab,self.device)
        return {'frequency':np.broadcast_to(transfer.frequency,q.shape), 'retrieval_raw':ev.scores,
                'sequence':q,'fallback':fallback(q,ev,self.vocab), 'global':global_mix(q,ev,self.vocab,alpha), 'router':routed},gates

    def calibrate(self,models,y):
        parameters={}; thresholds={}
        for name,p in models.items():
            cal=AspectCalibration()
            if name not in ('frequency','retrieval_raw'):
                cal.fit(y,p,self.vocab,self.cfg['seed'],self.cfg['calibration']['max_pairs'])
            parameters[name]=cal.parameters
            thresholds[name]=fixed_thresholds(y,cal.predict(p,self.vocab),self.vocab,self.ia)
            log(f'[calibrate:{name}] thresholds={thresholds[name]}')
        return parameters,thresholds

    def apply_calibration(self,models,parameters):
        for name in models:
            models[name]=AspectCalibration(parameters[name]).predict(models[name],self.vocab)
        return models

    def deployed(self,models,decision,thresholds):
        p=models['global'].copy(); cut={}
        for aspect,name in decision.items():
            cols=self.vocab.aspects==aspect; p[:,cols]=models[name][:,cols]; cut[aspect]=thresholds[name][aspect]
        if self.vocab.violations(p):
            raise ValueError('Final hierarchy violation')
        return p,cut

    def evaluate(self,models,y,ev,thresholds,root):
        result={}
        for name,p in models.items():
            if not np.isfinite(p).all() or p.min()<0 or p.max()>1 or self.vocab.violations(p):
                raise ValueError(f'Invalid predictions: {name}')
            result[name]={'all':report(y,p,self.vocab,self.ia,thresholds.get(name))}
            for binname,mask in identity_bins(ev).items():
                if mask.any():
                    result[name][binname]={'n':int(mask.sum()),'aspects':report(y[mask],p[mask],self.vocab,self.ia,thresholds.get(name))}
            log(f'[evaluate:{name}] { {a:round(v["fixed_f"],4) for a,v in result[name]["all"].items()} }')
        write_json(root/'metrics.json',result)

    def development(self):
        cfg=self.cfg; root=self.work
        log('[01] load development data only; external closed')
        rows=self.load(); splits=Cohorts.build(rows,cfg['split'],root); train=splits['train']
        self.init_vocabulary(train); write_json(root/'vocabulary.json',self.vocab.terms)
        coverage=EvidenceTable(cfg['evidence'],cfg['cutoff']).join(rows,root/'evidence.jsonl') if cfg.get('evidence') else {'status':'not configured; not used in model'}
        write_json(root/'evidence_coverage.json',coverage)
        log('[02] cache frozen residues; fit sequence head using train and early cohorts')
        trainer=self.make_trainer(rows,root); trainer.fit(train,splits['early'],root,cfg['seed'])
        log('[03] build training-only reference; learn router on route cohort')
        transfer=HomologyTransfer(self.vocab,train,cfg['retrieval'],root)
        hits,ev,q,y=self.cohort_evidence(transfer,trainer,splits['route'],'route')
        router=EvidenceRouter(self.vocab,transfer.frequency,cfg['router']).to(self.device)
        views={'natural':ev}
        if cfg['router']['masked_weight']>0:
            views['masked']=transfer.transfer(splits['route'],hits,'route_masked',cfg['router']['mask_identity'])
        history=router.fit(y,q,views,self.device,cfg['seed'])
        torch.save(router.state_dict(),root/'router.pt'); write_json(root/'router_history.json',history)
        alpha=select_global(y,q,ev,self.vocab,self.ia)
        del hits,ev,q,y,views
        log('[04] fit monotone calibration and freeze thresholds on separate cohort')
        _,ev,q,y=self.cohort_evidence(transfer,trainer,splits['calibrate'],'calibrate')
        models,_=self.predictions(transfer,router,q,ev,alpha)
        parameters,thresholds=self.calibrate(models,y)
        del ev,q,y,models,_
        log('[05] development audit; compare candidate with conservative alternatives')
        _,ev,q,y=self.cohort_evidence(transfer,trainer,splits['audit'],'audit')
        models,gates=self.predictions(transfer,router,q,ev,alpha)
        models=self.apply_calibration(models,parameters)
        decision,checks=assess(y,models,thresholds,ev,splits['audit'],self.vocab,self.ia,cfg['audit'],cfg['seed'])
        write_json(root/'safety_audit.json',{'decision':decision,'comparisons':checks,'status':'development selection, not final validation'})
        write_json(root/'routing_diagnostics.json',diagnostics(y,models['router'],gates,ev,q,self.vocab))
        models['ontologue'],thresholds['ontologue']=self.deployed(models,decision,thresholds)
        self.evaluate(models,y,ev,thresholds,root)
        row=splits['audit'][0]; x,mask=trainer.store.batch([row],self.device); term=int(q[0].argmax())
        explanation=trainer.model.explain(x,mask,term)
        explanation.update(protein_id=row.accession,term=self.vocab.terms[term],raw_homology_score=float(ev.scores[0,term]),
                           raw_router_weight=float(gates[0,term]),deployed_score=float(models['ontologue'][0,term]),
                           deployed_branch=decision[self.vocab.aspects[term]])
        write_json(root/'example_explanation.json',explanation)
        policy={'alpha':alpha,'calibration':parameters,'thresholds':thresholds,'decision':decision}
        write_json(root/'policy.json',policy)
        base=Path(__file__).resolve().parent
        files=['config.yaml','splits.json','vocabulary.json','sequence.pt','router.pt','policy.json','safety_audit.json']
        lock={'mode':cfg['mode'],'development_fingerprint':self.fingerprint(rows),'ontology_sha256':digest(cfg['ontology']),
              'ia_sha256':digest(cfg['ia']) if cfg['ia'] else None,'files':{name:digest(root/name) for name in files},
              'software':{'python':sys.version,'torch':str(torch.__version__),'numpy':np.__version__},
              'source':{str(p.relative_to(base)):digest(p) for p in [base/'main.py',*sorted((base/'ontologue').glob('*.py'))]}}
        write_json(root/'lock.json',lock); log(f'[06] locked run; decision={decision}; no SOTA claim')

    def external(self):
        cfg=self.cfg; root=self.work
        if cfg['mode']!='real':
            raise ValueError('Only full real development may run external evaluation')
        lock=json.loads((root/'lock.json').read_text())
        for name,expected in lock['files'].items():
            if digest(root/name)!=expected:
                raise ValueError(f'Locked file changed: {name}')
        for name,expected in lock['source'].items():
            if digest(Path(__file__).parent/name)!=expected:
                raise ValueError(f'Source changed: {name}')
        if digest(cfg['ontology'])!=lock['ontology_sha256'] or digest(cfg['ia'])!=lock['ia_sha256']:
            raise ValueError('Ontology or IA changed')
        if not shutil.which('cafaeval'):
            raise RuntimeError('Install cafaeval before external evaluation')
        rows=self.load()
        if self.fingerprint(rows)!=lock['development_fingerprint']:
            raise ValueError('Development data changed')
        splits=Cohorts.restore(rows,root/'splits.json'); train=splits['train']; self.init_vocabulary(train)
        if self.vocab.terms!=json.loads((root/'vocabulary.json').read_text()):
            raise ValueError('Vocabulary changed')
        policy=json.loads((root/'policy.json').read_text()); out=root/'external'; out.mkdir(exist_ok=False)
        log('[external] locked one-shot descriptive benchmark; no training or tuning')
        query=load_proteins(cfg['data']['external'],self.ontology,'external')
        if len(query)<cfg['data']['min_external_rows']:
            raise ValueError('External data below declared size')
        write_json(out/'overlap.json',audit_overlap(rows,query))
        all_ids={p.accession for p in rows}; all_sequences={p.sequence for p in rows}
        nonoverlap=np.array([p.accession not in all_ids and p.sequence not in all_sequences for p in query])
        transfer=HomologyTransfer(self.vocab,train,cfg['retrieval'],out)
        trainer=self.make_trainer(query,out); trainer.model.load_state_dict(torch.load(root/'sequence.pt',map_location=self.device,weights_only=True))
        router=EvidenceRouter(self.vocab,transfer.frequency,cfg['router']).to(self.device)
        router.load_state_dict(torch.load(root/'router.pt',map_location=self.device,weights_only=True))
        _,ev,q,y=self.cohort_evidence(transfer,trainer,query,'external')
        models,gates=self.predictions(transfer,router,q,ev,policy['alpha']); models=self.apply_calibration(models,policy['calibration'])
        thresholds=policy['thresholds']; models['ontologue'],thresholds['ontologue']=self.deployed(models,policy['decision'],thresholds)
        write_json(out/'routing_diagnostics.json',diagnostics(y,models['router'],gates,ev,q,self.vocab))
        write_json(out/'label_coverage.json',{'known_truth_pairs':sum(len(p.labels) for p in query),'out_of_vocabulary_pairs':sum(len(p.labels-self.vocab.index.keys()) for p in query),
                   'unmapped_raw_terms':sum(sum(self.ontology.canonical(t) not in self.ontology.parents for t in p.raw_labels) for p in query),
                   'nonoverlap_rows':int(nonoverlap.sum())})
        pred=out/'predictions'; pred.mkdir()
        for name,p in models.items():
            export_predictions(pred/f'{name}.tsv',query,self.vocab,p)
        for spec in cfg.get('comparators',[]):
            name=spec['name']
            if name in models or not re.fullmatch(r'[A-Za-z0-9_-]+',name):
                raise ValueError('Invalid comparator name')
            if digest(spec['path'])!=spec['sha256']:
                raise ValueError('Comparator hash mismatch')
            models[name]=load_comparator(spec,query,self.vocab,self.ontology)
            thresholds[name]=spec.get('development_thresholds',{a:.5 for a in set(self.vocab.aspects)})
            shutil.copyfile(spec['path'],pred/f'{name}.tsv')
        self.evaluate(models,y,ev,thresholds,out)
        groups=query_groups(query,cfg['split'],out)
        contrasts={}
        for aspect in sorted(set(self.vocab.aspects)):
            cols=self.vocab.aspects==aspect; contrasts[aspect]={}
            for baseline in ('retrieval_raw','sequence','fallback','global'):
                contrasts[aspect][baseline]={}
                for label,mask in [('all',np.ones(len(query),bool)),('nonoverlap',nonoverlap),*identity_bins(ev).items()]:
                    contrasts[aspect][baseline][label]=paired_group_ci(y[mask][:,cols],models['ontologue'][mask][:,cols],models[baseline][mask][:,cols],self.ia[cols],thresholds['ontologue'][aspect],thresholds[baseline][aspect],groups[mask],cfg['audit']['bootstrap'],cfg['seed'])
        write_json(out/'paired_fixed_f_intervals.json',contrasts)
        if nonoverlap.any():
            strict=out/'nonoverlap'; strict.mkdir(); (strict/'predictions').mkdir()
            strict_rows=[p for p,keep in zip(query,nonoverlap) if keep]; strict_ids={p.accession for p in strict_rows}
            for file in pred.glob('*.tsv'):
                with file.open() as source,(strict/'predictions'/file.name).open('w') as target:
                    for line in source:
                        if line.split('\t',1)[0] in strict_ids:
                            target.write(line)
            official(cfg,strict,strict_rows,self.ontology)
        official(cfg,out,query,self.ontology)
        log('[external] complete; previously inspected BioReason benchmark is descriptive')


def main():
    parser=argparse.ArgumentParser(description='Ontologue evolutionary evidence routing')
    parser.add_argument('--config',required=True); parser.add_argument('--run',required=True)
    parser.add_argument('--stage',choices=('develop','external'),default='develop')
    args=parser.parse_args(); pipeline=Pipeline(args.config,args.run,args.stage)
    if args.stage=='develop':
        pipeline.development()
    else:
        pipeline.external()


if __name__=='__main__':
    main()
