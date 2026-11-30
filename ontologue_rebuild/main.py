import argparse
import json
import os
from pathlib import Path
import shutil
import numpy as np
import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit
from ontologue.data import load_proteins, split_development, audit_overlap
from ontologue.evidence import EvidenceTable
from ontologue.metrics import TransferPolicy, evaluate, curves
from ontologue.model import build_model
from ontologue.ontology import Ontology, Vocabulary
from ontologue.report import weights, export_predictions, official
from ontologue.retrieval import HomologyTransfer
from ontologue.training import Trainer, targets
from ontologue.util import log, seed_everything, write_json, digest


def partition(rows, fraction, seed):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed).split(rows,groups=[p.group for p in rows]))
    return [rows[i] for i in a],[rows[i] for i in b]


class Pipeline:
    def __init__(self, config_path, run, stage):
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(os.path.expandvars(self.config_path.read_text()))
        self.work = Path(run).resolve()
        self.stage = stage
        self.fixture = self.config['mode']=='fixture'
        if self.fixture != (self.config['model']['encoder']['kind']=='fixture') or self.fixture != (self.config['retrieval']['method']=='fixture') or self.fixture != (self.config['split']['method']=='fixture'):
            raise ValueError('Fixture and real modes cannot be mixed')
        if not self.fixture and (not self.config.get('ia') or self.config['data']['min_rows']<10000):
            raise ValueError('Real mode requires IA and >=10,000 development records')
        if stage=='develop':
            self.work.mkdir(parents=True,exist_ok=False)
            (self.work/'config.yaml').write_text(yaml.safe_dump(self.config,sort_keys=False))
        self.device = torch.device(self.config['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; change config explicitly')
        torch.set_num_threads(self.config.get('torch_threads',4))
        seed_everything(self.config['seed'])
        self.ontology = Ontology(self.config['ontology'])

    def development(self):
        cfg=self.config
        log('[stage 1] prepare development data; external test is not loaded')
        rows=load_proteins(cfg['data']['development'],self.ontology,'dev')
        if len(rows)<cfg['data']['min_rows']:
            raise ValueError(f'Unexpected row count: {len(rows)}')
        log('[stage 2] grouped split, label vocabulary and enrichment')
        train,holdout=split_development(rows,cfg['split'],self.work)
        early,rest=partition(holdout,2/3,cfg['seed']+1)
        policy_rows,confirm=partition(rest,.5,cfg['seed']+2)
        splits={'train':train,'early':early,'policy':policy_rows,'confirm':confirm}
        for key,rs in splits.items():
            log(f'[split] {key}={len(rs):,}, clusters={len({p.group for p in rs}):,}')
        write_json(self.work/'splits.json',{key:[p.accession for p in rs] for key,rs in splits.items()})
        coverage=EvidenceTable(cfg.get('evidence',[]),cfg['cutoff']).join(rows,self.work/'evidence.jsonl')
        write_json(self.work/'evidence_coverage.json',coverage)
        self.vocab=Vocabulary(self.ontology,[p.labels for p in train])
        write_json(self.work/'vocabulary.json',self.vocab.terms)
        ia=weights(self.vocab,cfg.get('ia'))
        log('[stage 3] fit independent learned predictor')
        model=build_model(cfg['model'],len(self.vocab.terms))
        trainer=Trainer(model,self.vocab,cfg['training'],self.device)
        history=trainer.fit(train,early,self.work/'model.pt')
        write_json(self.work/'history.json',history)
        log('[stage 4] build training-only homology reference; select on policy cohort')
        transfer=HomologyTransfer(self.vocab,train,cfg['retrieval'],self.work)
        r,i,c=transfer.predict(policy_rows,'policy')
        l=trainer.predict(policy_rows)
        y=targets(policy_rows,self.vocab).numpy().astype(bool)
        policy=TransferPolicy(self.vocab,cfg['policy']).fit(y,r,l,i,c,ia)
        policy_cutoffs={}
        mixed=policy.predict(r,l,i,c)
        for aspect in policy.weights:
            cols=self.vocab.aspects==aspect
            remote=policy.bins(i,c)['remote']
            for name,scores in [('retrieval',r),('ontologue',mixed)]:
                rr=curves(y[remote][:,cols],scores[remote][:,cols],ia[cols])
                if rr:
                    policy_cutoffs[aspect,name]=max(rr,key=lambda x:x['f'])['threshold']
        del r,l,y,mixed
        log('[stage 5] independent confirmation; reject unsupported fusion per aspect')
        r,i,c=transfer.predict(confirm,'confirm')
        l=trainer.predict(confirm)
        y=targets(confirm,self.vocab).numpy().astype(bool)
        remote=policy.bins(i,c)['remote']
        fused=policy.predict(r,l,i,c)
        for aspect,w in policy.weights.items():
            if not w:
                continue
            cols=self.vocab.aspects==aspect
            a=y[remote][:,cols]; wt=ia[cols]
            base=curves(a,r[remote][:,cols],wt,[policy_cutoffs[aspect,'retrieval']])
            new=curves(a,fused[remote][:,cols],wt,[policy_cutoffs[aspect,'ontologue']])
            gain=max(x['f'] for x in new)-max(x['f'] for x in base) if base and new else -1.
            if (a@wt>0).sum()<cfg['policy']['min_remote'] or gain<cfg['policy']['min_gain']:
                policy.weights[aspect]=0.
            log(f'[confirm] {aspect} gain={gain:.5f}, retained={policy.weights[aspect]}')
        fused=policy.predict(r,l,i,c)
        close=policy.bins(i,c)['close']
        if not np.array_equal(fused[close],r[close]):
            raise AssertionError('Close homolog anchor changed')
        log('[stage 6] report confirmation; lock policy and checkpoint')
        results={}
        naive=np.broadcast_to(transfer.frequency,r.shape)
        for name,scores in [('frequency',naive),('retrieval',r),('learned',l),('ontologue',fused)]:
            results[name]=evaluate(y,scores,self.vocab,ia)
            log(f'[metrics:confirm] {name}: {results[name]}')
        # Thresholds are selected on policy cohort only, after the confirmation safety veto.
        rr,ii,cc=transfer.predict(policy_rows,'policy_thresholds')
        ll=trainer.predict(policy_rows)
        yy=targets(policy_rows,self.vocab).numpy().astype(bool)
        thresholds={}
        for name,scores in [('frequency',np.broadcast_to(transfer.frequency,rr.shape)),('retrieval',rr),('learned',ll),('ontologue',policy.predict(rr,ll,ii,cc))]:
            thresholds[name]={a:max(rows,key=lambda x:x['f'])['threshold'] for a in sorted(set(self.vocab.aspects)) if (rows:=curves(yy[:,self.vocab.aspects==a],scores[:,self.vocab.aspects==a],ia[self.vocab.aspects==a]))}
        write_json(self.work/'confirmation.json',results)
        lock={'mode':cfg['mode'],'policy':policy.weights,'thresholds':thresholds,'checkpoint_sha256':digest(self.work/'model.pt'),'config_sha256':digest(self.work/'config.yaml'),'ontology_sha256':digest(cfg['ontology']),'ia_sha256':digest(cfg['ia']) if cfg.get('ia') else None,'split_sha256':digest(self.work/'splits.json'),'vocab_sha256':digest(self.work/'vocabulary.json'),'development_sha256':digest(cfg['data']['development']['path']) if 'path' in cfg['data']['development'] else None}
        write_json(self.work/'lock.json',lock)
        log(f'[lock] {lock}; no SOTA claim')

    def instruction(self):
        from ontologue.instruction import GOInstructionDecoder
        from ontologue.training import batches
        from ontologue.model import ESMEncoder
        cfg=self.config
        if self.fixture or 'instruction' not in cfg:
            raise ValueError('Instruction comparator requires real pinned model configuration')
        if cfg!=yaml.safe_load((self.work/'config.yaml').read_text()):
            raise ValueError('Use locked development configuration')
        ids=json.loads((self.work/'splits.json').read_text())
        rows=load_proteins(cfg['data']['development'],self.ontology,'dev')
        index={p.accession:p for p in rows}
        train=[index[k] for k in ids['train']]
        val=[index[k] for k in ids['early']]
        vocab=Vocabulary(self.ontology,[p.labels for p in train])
        encoder_cfg=dict(cfg['model']['encoder'],lora=False)
        spec=cfg['instruction']
        model=GOInstructionDecoder(ESMEncoder(encoder_cfg),vocab,spec).to(self.device)
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=spec['lr'])
        aspects=sorted(set(vocab.aspects))
        out=self.work/'instruction'; out.mkdir(exist_ok=False)
        best=float('inf'); history=[]
        log(f'[instruction] before train={len(train):,}, validation={len(val):,}')
        for epoch in range(spec['epochs']):
            model.train(); total=0.; count=0
            for step,batch in enumerate(batches(train,spec['batch_size'],True),1):
                for aspect in aspects:
                    chosen=[p for p in batch if any(t in vocab.index and vocab.aspects[vocab.index[t]]==aspect for t in p.labels)]
                    if not chosen:
                        continue
                    loss=model(chosen,aspect)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite instruction loss')
                    optimizer.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step(); total+=float(loss.detach())*len(chosen); count+=len(chosen)
                if step==1 or step%cfg['training']['log_every']==0:
                    log(f'[instruction] epoch={epoch+1}, step={step}, loss={total/max(count,1):.5f}')
            model.eval(); vtotal=0.; vcount=0
            with torch.no_grad():
                for batch in batches(val,spec['batch_size']):
                    for aspect in aspects:
                        chosen=[p for p in batch if any(t in vocab.index and vocab.aspects[vocab.index[t]]==aspect for t in p.labels)]
                        if chosen:
                            vtotal+=float(model(chosen,aspect))*len(chosen); vcount+=len(chosen)
            if not count or not vcount:
                raise ValueError('Empty instruction cohort')
            entry={'epoch':epoch+1,'train_loss':total/count,'validation_loss':vtotal/vcount}; history.append(entry); log(f'[instruction] after {entry}')
            if entry['validation_loss']<best:
                best=entry['validation_loss']; torch.save(model.state_dict(),out/'model.pt')
        write_json(out/'history.json',history)
        model.load_state_dict(torch.load(out/'model.pt',map_location=self.device,weights_only=True))
        scores=np.zeros((len(val),len(vocab.terms)),np.float32)
        offset=0
        with (out/'generations.jsonl').open('w') as stream:
            for batch in batches(val,spec['batch_size']):
                for aspect in aspects:
                    generated=model.generate_terms([p.sequence for p in batch],aspect)
                    for j,(terms,raw) in enumerate(generated):
                        scores[offset+j,vocab.labels(self.ontology.closure(terms))]=1.
                        stream.write(json.dumps({'protein_id':batch[j].accession,'aspect':aspect,'raw_text':raw,'accepted_terms':sorted(terms)})+'\n')
                offset+=len(batch)
                if offset%1000<spec['batch_size']:
                    log(f'[instruction] generated rows={offset:,}/{len(val):,}')
        scores=vocab.propagate(scores)
        write_json(out/'development_metrics.json',evaluate(targets(val,vocab).numpy().astype(bool),scores,vocab,weights(vocab,cfg['ia'])))
        log('[instruction] completed development comparator; binary generation scores are not calibrated probabilities')

    def external(self):
        cfg=self.config
        if self.fixture:
            raise ValueError('Fixture is not an external benchmark')
        lock=json.loads((self.work/'lock.json').read_text())
        if cfg!=yaml.safe_load((self.work/'config.yaml').read_text()):
            raise ValueError('External configuration differs from locked development config')
        for path,key in [(self.work/'model.pt','checkpoint_sha256'),(self.work/'config.yaml','config_sha256'),(self.work/'splits.json','split_sha256'),(self.work/'vocabulary.json','vocab_sha256'),(cfg['ontology'],'ontology_sha256'),(cfg['ia'],'ia_sha256')]:
            if digest(path)!=lock[key]:
                raise ValueError(f'Changed locked artifact: {path}')
        if lock['development_sha256'] and digest(cfg['data']['development']['path'])!=lock['development_sha256']:
            raise ValueError('Changed development dataset')
        if not shutil.which('cafaeval'):
            raise RuntimeError('Install cafaeval before opening external data')
        out=self.work/'external'
        out.mkdir(exist_ok=False)
        log('[external] one-shot descriptive external evaluation begins; no training or tuning')
        allrows=load_proteins(cfg['data']['development'],self.ontology,'dev')
        ids=set(json.loads((self.work/'splits.json').read_text())['train'])
        train=[p for p in allrows if p.accession in ids]
        self.vocab=Vocabulary(self.ontology,[p.labels for p in train])
        if self.vocab.terms!=json.loads((self.work/'vocabulary.json').read_text()):
            raise ValueError('Vocabulary changed')
        query=load_proteins(cfg['data']['external'],self.ontology,'external')
        if len(query)<cfg['data']['min_external_rows']:
            raise ValueError('External sample count too small')
        write_json(out/'overlap.json',audit_overlap(train,query))
        transfer=HomologyTransfer(self.vocab,train,cfg['retrieval'],out)
        r,i,c=transfer.predict(query,'external')
        model=build_model(cfg['model'],len(self.vocab.terms))
        model.load_state_dict(torch.load(self.work/'model.pt',map_location=self.device,weights_only=True))
        trainer=Trainer(model,self.vocab,cfg['training'],self.device)
        l=trainer.predict(query)
        policy=TransferPolicy(self.vocab,cfg['policy']); policy.weights=lock['policy']
        fused=policy.predict(r,l,i,c)
        y=targets(query,self.vocab).numpy().astype(bool)
        ia=weights(self.vocab,cfg['ia'])
        (out/'predictions').mkdir()
        results={}
        for name,scores in [('frequency',np.broadcast_to(transfer.frequency,r.shape)),('retrieval',r),('learned',l),('ontologue',fused)]:
            export_predictions(out/'predictions'/f'{name}.tsv',query,self.vocab,scores)
            results[name]={'all':evaluate(y,scores,self.vocab,ia,lock['thresholds'][name])}
            for binname,mask in policy.bins(i,c).items():
                if mask.any():
                    results[name][binname]=evaluate(y[mask],scores[mask],self.vocab,ia,lock['thresholds'][name])
        write_json(out/'internal_metrics.json',results)
        write_json(out/'label_coverage.json',{'mapped_truth_terms':sum(len(p.labels) for p in query),'out_of_vocabulary_terms':sum(len(p.labels-self.vocab.index.keys()) for p in query),'unmapped_raw_terms':sum(sum(self.ontology.canonical(t) not in self.ontology.parents for t in p.raw_labels) for p in query)})
        official(cfg,out,query,self.ontology)
        log('[external] completed; external benchmark remains descriptive, not proof of SOTA')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--run',required=True)
    parser.add_argument('--stage',choices=['develop','external','instruction'],default='develop')
    args=parser.parse_args()
    pipeline=Pipeline(args.config,args.run,args.stage)
    if args.stage=='develop':
        pipeline.development()
    elif args.stage=='external':
        pipeline.external()
    else:
        pipeline.instruction()


if __name__=='__main__':
    main()
