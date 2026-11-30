"""Full-reference, cached-feature benchmark inside Ontologue Unified.
Native PU-GO head and loss; native PFA CAFA-compatible scorer. No historical test.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from ontologue.io import digest, dump, log, ROOTS, write_fasta, table
from ontologue.data import jsonlines
from ontologue.retrieval import SharpTransfer
from ontologue.io import Ontology as UnifiedOntology

ASPECTS = ('MF', 'BP', 'CC')
NS = {'MF':'molecular_function', 'BP':'biological_process', 'CC':'cellular_component'}
PU_COMMIT = '7e6bce9c27ccf48e5f6860af4a815525032f7d82'
PFA_COMMIT = '402e7632f6627ae4a96eac759f3fde8484071f80'


def git_pin(path, commit, files):
    path = Path(path).resolve()
    actual = subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'], text=True).strip()
    if actual != commit:
        raise ValueError(f'{path}: expected {commit}, got {actual}')
    for file in files:
        blob = subprocess.check_output(['git','-C',str(path),'show',f'{commit}:{file}'])
        if hashlib.sha256(blob).hexdigest() != digest(path/file):
            raise ValueError(f'Modified native source: {file}')
    return path


def native_pu(path):
    path = git_pin(path, PU_COMMIT, ['nn.py'])
    spec = importlib.util.spec_from_file_location('published_pugo_nn', path/'nn.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PUModel


def native_scorer(path):
    path = git_pin(path, PFA_COMMIT, ['src/cafa6/knn_sharp.py','src/cafa6/temporal_val.py','src/cafa6/data.py'])
    sys.path.insert(0, str(path/'src'))
    from cafa6.knn_sharp import Ontology, Scorer, TAU
    return Ontology, Scorer, TAU


class Cohort:
    def __init__(self, prepared, config, parts):
        self.path = Path(prepared)
        self.manifest = json.loads((self.path/'manifest.json').read_text())
        self.sha = digest(self.path/'manifest.json')
        self.ontology = self.manifest['config']['ontology']
        if digest(self.ontology) != self.manifest['inputs']['ontology']:
            raise ValueError('Ontology mismatch')
        if digest(config['ia']) != config['ia_sha256']:
            raise ValueError('IA mismatch')
        self.rows = {}
        ids, hashes, groups = set(), set(), set()
        for part in parts:
            file = self.path/f'{part}.jsonl'
            if digest(file) != self.manifest['outputs'][file.name]:
                raise ValueError(f'Prepared {part} changed')
            rows = list(jsonlines(file))
            current = {r['protein_id'] for r in rows}
            seqs = {r['sequence_sha256'] for r in rows}
            cluster = {r['group'] for r in rows}
            if len(current) != len(rows) or current & ids or seqs & hashes or cluster & groups:
                raise ValueError(f'Cross-partition overlap: {part}')
            for r in rows:
                if hashlib.sha256(r['sequence'].encode()).hexdigest() != r['sequence_sha256']:
                    raise ValueError(f'Sequence mismatch: {r["protein_id"]}')
            ids |= current; hashes |= seqs; groups |= cluster
            self.rows[part] = rows
            log(f'[cohort:{part}] records={len(rows):,} unique_sequences={len(seqs):,} groups={len(cluster):,} labels={sum(len(r["labels"]) for r in rows):,} long_sequences={sum(len(r["sequence"])>1022 for r in rows):,}')


def windows(sequence, length=1022):
    return [sequence[i:i+length] for i in range(0,len(sequence),length)]


class FeatureCache:
    def __init__(self, root, model_spec, cohort):
        self.root = Path(root)/model_spec['key']; self.root.mkdir(parents=True, exist_ok=True)
        self.spec = model_spec; self.cohort = cohort
        self.identity = {'prepared':cohort.sha,'model':model_spec,'pooling':'nonoverlapping-residue-weighted-mean-v1'}
        meta=self.root/'identity.json'
        if meta.exists() and json.loads(meta.read_text()) != self.identity:
            raise ValueError('Feature cache identity mismatch')
        if not meta.exists(): dump(meta,self.identity)

    def extract(self, part, device, token_budget):
        from transformers import AutoTokenizer, AutoModel, T5EncoderModel
        rows=self.cohort.rows[part]; target=self.root/f'{part}.npy'; lock=self.root/f'{part}.json'
        if lock.exists(): self.load(part); return
        if target.exists(): raise ValueError(f'Incomplete cache {target}; remove only this incomplete partition')
        log(f'[embed:{part}] loading {self.spec["name"]}@{self.spec["revision"]}; proteins={len(rows):,}')
        t5=self.spec['kind']=='prott5'
        tok=AutoTokenizer.from_pretrained(self.spec['name'],revision=self.spec['revision'],do_lower_case=False)
        cls=T5EncoderModel if t5 else AutoModel
        dtype=torch.bfloat16 if str(device).startswith('cuda') and torch.cuda.is_bf16_supported() else torch.float32
        model=cls.from_pretrained(self.spec['name'],revision=self.spec['revision'],torch_dtype=dtype).to(device).eval()
        dim=model.config.d_model if t5 else model.config.hidden_size
        jobs=[(i,s) for i,r in enumerate(rows) for s in windows(r['sequence'])]
        jobs.sort(key=lambda p:len(p[1])); log(f'[embed:{part}] windows={len(jobs):,} width={dim} dtype={dtype}')
        sums=np.zeros((len(rows),dim),np.float32); counts=np.zeros(len(rows),np.int64)
        batch=[]; completed=0
        def flush(batch):
            nonlocal completed
            seqs=[s for i,s in batch]
            if t5: seqs=[' '.join(s.translate(str.maketrans('UZOB','XXXX'))) for s in seqs]
            encoded=tok(seqs,padding=True,return_tensors='pt',return_special_tokens_mask=True, truncation=False)
            special=encoded.pop('special_tokens_mask').to(device).bool(); encoded={k:v.to(device) for k,v in encoded.items()}
            mask=encoded['attention_mask'].bool() & ~special
            with torch.inference_mode():
                h=model(**encoded).last_hidden_state.float()
                v=(h*mask.unsqueeze(-1)).sum(1).cpu().numpy(); n=mask.sum(1).cpu().numpy()
            for (i,s),a,b in zip(batch,v,n):
                if b!=len(s): raise ValueError(f'Residue/token mismatch: {len(s)} vs {b}')
                sums[i]+=a; counts[i]+=b
            completed+=len(batch)
            if completed==len(jobs) or completed//1000!=(completed-len(batch))//1000: log(f'[embed:{part}] {completed:,}/{len(jobs):,} windows')
        for job in jobs:
            if batch and (len(job[1])+2)*(len(batch)+1)>token_budget: flush(batch); batch=[]
            batch.append(job)
        if batch: flush(batch)
        if not np.array_equal(counts,[len(r['sequence']) for r in rows]): raise ValueError('Incomplete residue coverage')
        result=(sums/counts[:,None]).astype(np.float32)
        if not np.isfinite(result).all(): raise ValueError('Nonfinite embeddings')
        tmp=target.with_suffix('.tmp.npy'); np.save(tmp,result); tmp.rename(target)
        dump(lock,{'sha256':digest(target),'shape':list(result.shape),'ids':[r['protein_id'] for r in rows]})
        log(f'[embed:{part}] saved {result.shape} {target.stat().st_size/2**20:.1f} MiB')
        del model
        if str(device).startswith('cuda'): torch.cuda.empty_cache()

    def load(self,part):
        target=self.root/f'{part}.npy'; meta=json.loads((self.root/f'{part}.json').read_text())
        if meta['sha256']!=digest(target) or meta['ids']!=[r['protein_id'] for r in self.cohort.rows[part]]: raise ValueError('Feature cache integrity failure')
        x=np.load(target,mmap_mode='r',allow_pickle=False)
        if list(x.shape)!=meta['shape'] or not np.isfinite(x).all(): raise ValueError('Feature cache invalid')
        log(f'[cache:{part}] {x.shape}'); return x


def label_matrix(rows,terms):
    index={t:i for i,t in enumerate(terms)}; rr=[]; cc=[]
    for i,r in enumerate(rows):
        for t in r['labels']:
            if t in index: rr.append(i); cc.append(index[t])
    return sp.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(len(rows),len(terms)))


def build_head(PUModel, terms, counts, dim, cfg, device, seed):
    torch.manual_seed(seed)
    model=PUModel(len(terms),float(cfg['prior']),0.,'pu_ranking_multi',dict(zip(terms,counts)),device=device)
    # Native DGPROModel expects ESM2-15B (5120 dimensions). Only input width is adapted.
    model.dgpro.net[0].linear=nn.Linear(dim,model.dgpro.net[0].linear.out_features)
    return model.to(device)


def sparse_scores(model,x,device,batch_size,top,minimum):
    model.eval(); blocks=[]
    with torch.inference_mode():
        for i in range(0,len(x),batch_size):
            p=model.predict(torch.as_tensor(np.array(x[i:i+batch_size]),device=device))
            v,j=p.topk(min(top,p.shape[1]),dim=1); v=v.cpu().numpy(); j=j.cpu().numpy()
            a,b=np.nonzero(v>=minimum); blocks.append(sp.csr_matrix((v[a,b],(a,j[a,b])),shape=(len(v),model.nb_gos)))
    return sp.vstack(blocks,format='csr')


class Evaluator:
    def __init__(self, native, cohort, cfg, part):
        Ontology, Scorer, self.tau=native
        self.o=Ontology(cohort.ontology,cfg['ia']); self.rows=cohort.rows[part]
        self.ids=np.array([r['protein_id'] for r in self.rows]); self.ix={p:i for i,p in enumerate(self.ids)}
        truth=pd.DataFrame([(r['protein_id'],t) for r in self.rows for t in r['labels'] if t not in ROOTS],columns=['id','term'])
        self.truth=truth; self.Scorer=Scorer
    def lift(self,p,terms):
        c=p.tocoo(); col=np.array([self.o.idx[t] for t in terms]); return sp.csr_matrix((c.data,(c.row,col[c.col])),shape=(len(self.rows),len(self.o.terms)))
    def score(self,p,thresholds=None):
        # Batch the native scorer, aggregate its per-protein precision/recall sums.
        from cafa6.knn_sharp import to_submission
        sums={a:{'prec':np.zeros(len(self.tau)), 'has':np.zeros(len(self.tau)), 'rec':np.zeros(len(self.tau)), 'n':0} for a in ASPECTS}
        for i in range(0,len(self.ids),256):
            ids=self.ids[i:i+256]; gt=self.truth[self.truth.id.isin(ids)]
            sc=self.Scorer(self.o,gt); pp=to_submission(p[i:i+len(ids)],top_k=1500,min_score=.01)
            if pp.nnz:
                curves=sc.curves(pp,ids)
                for a in ASPECTS:
                    c=curves[a]
                    for k in ('prec','has','rec'): sums[a][k]+=c[k].sum(0)
                    sums[a]['n']+=len(c['idx'])
            else:
                for k,a in enumerate(ASPECTS): sums[a]['n']+=int(sc.in_ns[k].sum())
        result={}
        for a,c in sums.items():
            if not c['n']: raise ValueError(f'No evaluation truth for {a}')
            pr=np.divide(c['prec'],c['has'],out=np.zeros(len(self.tau)),where=c['has']>0); re=c['rec']/c['n']
            f=np.divide(2*pr*re,pr+re,out=np.zeros_like(pr),where=(pr+re)>0)
            i=int(np.argmax(f)) if thresholds is None else int(np.argmin(abs(self.tau-thresholds[a])))
            result[a]={'ia_fmax_descriptive':float(f.max()),'fixed_f':float(f[i]),'threshold':float(self.tau[i]),'n':c['n']}
        result['mean_fixed_f']=float(np.mean([result[a]['fixed_f'] for a in ASPECTS])); return result
    def export(self,path,p):
        # Match PFA scorer: raw predictions, top1500 globally, cutoff .01, 3 decimals; official evaluator propagates.
        from cafa6.knn_sharp import to_submission
        p=to_submission(p,top_k=1500,min_score=.01).tocsr()
        with open(path,'w') as f:
            for i,protein in enumerate(self.ids):
                for j,v in zip(p.indices[p.indptr[i]:p.indptr[i+1]],p.data[p.indptr[i]:p.indptr[i+1]]):
                    f.write(f'{protein}\t{self.o.terms[j]}\t{v:.3f}\n')
        log(f'[export] {path} rows={p.nnz:,} proteins={len(self.ids):,}')


def ranking_from_hist(pos,neg):
    # Index 0 represents missing/zero predictions, preserving the common full vocabulary.
    p=pos[::-1]; n=neg[::-1]; tp=np.cumsum(p); fp=np.cumsum(n)
    precision=np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=tp+fp>0)
    ap=float(np.dot(precision,p)/tp[-1]) if tp[-1] else None
    auc=float(np.dot(p, n.sum()-fp+0.5*n)/(tp[-1]*fp[-1])) if tp[-1] and fp[-1] else None
    return ap,auc


def extended_metrics(ev,p,thresholds):
    from cafa6.knn_sharp import to_submission
    blocks=[]
    for i in range(0,len(ev.ids),256):
        q=to_submission(p[i:i+256],top_k=1500,min_score=.01)
        blocks.append(ev.o.propagate_max(q) if q.nnz else q)
    P=sp.vstack(blocks,format='csr'); labels=defaultdict(set)
    for row in ev.truth.itertuples(index=False): labels[row.id].add(row.term)
    Y=ev.o.label_matrix([labels[r] for r in ev.ids],close=True).tocsr(); out={}
    for k,a in enumerate(ASPECTS):
        cols=np.array([i for i,t in enumerate(ev.o.terms) if ev.o.ns[i]==k and t not in ROOTS]); y=Y[:,cols]; keep=np.flatnonzero(y.getnnz(axis=1)); y=y[keep].tocsc(); q=P[keep][:,cols].tocsc(); n=len(keep)
        if not n: raise ValueError(f'Empty namespace {a}')
        pos=np.zeros(1001,np.int64); neg=pos.copy(); aps=[]; aucs=[]
        for j in range(len(cols)):
            yi=y.indices[y.indptr[j]:y.indptr[j+1]]; qi=q.indices[q.indptr[j]:q.indptr[j+1]]; z=np.clip(np.rint(q.data[q.indptr[j]:q.indptr[j+1]]*1000).astype(int),0,1000)
            positive=np.isin(qi,yi); ph=np.bincount(z[positive],minlength=1001); nh=np.bincount(z[~positive],minlength=1001)
            ph[0]+=len(yi)-int(positive.sum()); nh[0]+=n-len(yi)-int((~positive).sum()); pos+=ph; neg+=nh
            ap,auc=ranking_from_hist(ph,nh)
            if ap is not None: aps.append(ap)
            if auc is not None: aucs.append(auc)
        ap,auc=ranking_from_hist(pos,neg); tau=round(thresholds[a]*1000); tp=int(pos[tau:].sum()); fp=int(neg[tau:].sum()); fn=int(pos[:tau].sum()); tn=int(neg[:tau].sum())
        den=math.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)); binary=q.tocsr().copy(); binary.data=(np.rint(binary.data*1000)>=tau).astype(np.int8); binary.eliminate_zeros(); yy=y.tocsr(); inter=np.asarray(binary.multiply(yy).sum(1)).ravel(); union=binary.getnnz(axis=1)+yy.getnnz(axis=1)-inter
        out[a]={'macro_aupr_observed':float(np.mean(aps)) if aps else None,'macro_auroc_observed':float(np.mean(aucs)) if aucs else None,'micro_aupr_observed':ap,'micro_auroc_observed':auc,'mcc_fixed':(tp*tn-fp*fn)/den if den else 0.,'pair_accuracy_fixed':(tp+tn)/(tp+tn+fp+fn),'jaccard_fixed':float(np.mean(inter/union)),'exact_set_accuracy_fixed':float(np.mean(inter==union)),'terms':len(cols),'n':n,'threshold':thresholds[a]}
    return out


def reference_scores(cohort,ev,part,out,cfg):
    refs=cohort.rows['train']; queries=cohort.rows[part]; work=out/'diamond'; work.mkdir()
    terms=sorted({t for r in refs for t in r['labels']}); go=UnifiedOntology(cohort.ontology)
    transfer=SharpTransfer(refs,go,terms)
    write_fasta(work/'reference.fasta',{r['protein_id']:r['sequence'] for r in refs})
    write_fasta(work/'query.fasta',{r['protein_id']:r['sequence'] for r in queries})
    db=work/'reference'; hits=work/'hits.tsv'
    for cmd in [['diamond','makedb','--in',str(work/'reference.fasta'),'--db',str(db),'--threads',str(cfg['threads'])],['diamond','blastp','--query',str(work/'query.fasta'),'--db',str(db),'--out',str(hits),'--more-sensitive','--evalue','0.001','--max-target-seqs','51','--max-hsps','1','--threads',str(cfg['threads']),'--outfmt','6','qseqid','sseqid','pident','bitscore']]:
        log('[diamond] '+' '.join(cmd)); subprocess.run(cmd,check=True)
    by_query=defaultdict(list); allowed={r['protein_id'] for r in queries}
    for q,h,i,b in table(hits,4):
        if q not in allowed: raise ValueError('Unexpected alignment query')
        by_query[q].append((q,h,i,b))
    blocks=[]; temp=work/'chunk.tsv'
    for i in range(0,len(queries),128):
        rows=queries[i:i+128]
        with open(temp,'w') as f:
            for r in rows:
                for line in by_query[r['protein_id']]: f.write('\t'.join(line)+'\n')
        blocks.append(sp.csr_matrix(transfer.vote(rows,temp)))
    temp.unlink(); hom=ev.lift(sp.vstack(blocks,format='csr'),terms)
    counts=Counter(t for r in refs for t in r['labels']); den=Counter(a for r in refs for a in {go.aspect[t] for t in r['labels']})
    v=np.array([counts[t]/den[go.aspect[t]] for t in terms],np.float32)
    freq=ev.lift(sp.vstack([sp.csr_matrix(np.where(v>=.01,v,0)[None,:])]*len(queries),format='csr'),terms)
    log(f'[reference] queries={len(queries):,} references={len(refs):,} hits={len(by_query):,} vocabulary={len(terms):,}')
    return {'sharp-vote':hom,'frequency':freq}


def fallback(hom,seq,ontology):
    # No change at all to a homology-supported namespace. Sequence-only otherwise.
    pieces=[]
    for k in range(3):
        cols=np.flatnonzero(ontology.ns==k); h=hom[:,cols]; q=seq[:,cols]
        use=(h.getnnz(axis=1)==0).astype(np.float32)
        p=(h+q.multiply(use[:,None])).tocoo()
        pieces.append(sp.csr_matrix((p.data,(p.row,cols[p.col])),shape=hom.shape))
    return sum(pieces[1:],pieces[0])


def official(cfg,out):
    if not cfg.get('official',True): return
    cmd=['cafaeval',cfg['ontology_for_cli'],str(out/'predictions'),str(out/'truth.tsv'),'-ia',cfg['ia'],'-norm','cafa','-prop','max','-no_orphans','-th_step','0.01','-threads',str(cfg['threads']),'-out_dir',str(out/'official')]
    log('[official] '+' '.join(cmd)); subprocess.run(cmd,check=True)


def train_heads(cfg,cohort,cache,native,PUModel,out,device):
    out.mkdir(parents=True,exist_ok=False); ev=Evaluator(native,cohort,cfg,'validation')
    x=cache.load('train'); xv=cache.load('validation'); train=cohort.rows['train']; val=cohort.rows['validation']
    # Per-aspect training excludes proteins with no observed annotation in that aspect.
    all_scores={}; histories={}; records={}
    for asp in ASPECTS:
        counts=Counter(t for r in train for t in r['labels'] if ev.o.ns[ev.o.idx[t]]==('MF','BP','CC').index(asp) and t not in ROOTS)
        terms=sorted(t for t,n in counts.items() if n>=cfg['min_count']); y=label_matrix(train,terms); yv=label_matrix(val,terms)
        tr=np.flatnonzero(y.getnnz(axis=1)); va=np.flatnonzero(yv.getnnz(axis=1)); log(f'[fit:{asp}] terms={len(terms):,} train_annotated={len(tr):,} validation_in_vocab={len(va):,} positives={y.nnz:,}')
        if not len(terms) or not len(tr) or not len(va): raise ValueError(f'Empty aspect {asp}')
        for objective in cfg['objectives']:
            for seed in cfg['seeds']:
                name=f'{objective}-{seed}'; model=build_head(PUModel,terms,[counts[t] for t in terms],x.shape[1],cfg,device,seed)
                opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01); history=[]
                rng=np.random.default_rng(seed); ck=out/f'{asp}-{name}.pt'
                for ep in range(cfg['epochs']):
                    model.train(); losses=[]; order=rng.permutation(tr)
                    for start in range(0,len(order),cfg['batch']):
                        ids=order[start:start+cfg['batch']]; xb=torch.as_tensor(np.array(x[ids]),device=device); yy=torch.as_tensor(y[ids].toarray(),device=device)
                        if objective=='pu' and not (yy==0).any(): continue
                        loss=model(xb,yy) if objective=='pu' else F.binary_cross_entropy_with_logits(model.logits(xb),yy)
                        if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                        opt.zero_grad(set_to_none=True); loss.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(float(loss.detach()))
                        if start==0 or (start//cfg['batch'])%100==0: log(f'[fit:{asp}:{name}] epoch={ep+1} batch={start//cfg["batch"]+1} x={tuple(xb.shape)} y={tuple(yy.shape)} pos={int(yy.sum())} loss={loss.item():.6g} grad={float(norm):.4g}')
                    if not losses: raise ValueError('No eligible training batch')
                    model.eval(); vl=[]
                    with torch.inference_mode():
                        for start in range(0,len(va),cfg['batch']):
                            ids=va[start:start+cfg['batch']]; yy=torch.as_tensor(yv[ids].toarray(),device=device); logits=model.logits(torch.as_tensor(np.array(xv[ids]),device=device)); vl.append(float(F.binary_cross_entropy_with_logits(logits,yy)))
                    # Same fixed epoch budget. Validation BCE is diagnostic, not checkpoint selection.
                    v=float(np.mean(vl)); history.append({'epoch':ep+1,'train_loss':float(np.mean(losses)),'validation_bce':v}); log(f'[fit:{asp}:{name}] {history[-1]}')
                    if ep+1==cfg['epochs']: torch.save(model.state_dict(),ck)
                model.load_state_dict(torch.load(ck,map_location=device,weights_only=True)); p=sparse_scores(model,xv,device,cfg['batch'],1500,.01)
                all_scores[name]=all_scores.get(name,sp.csr_matrix((len(val),len(ev.o.terms)),dtype=np.float32))+ev.lift(p,terms)
                histories[f'{asp}-{name}']=history; records[f'{asp}-{name}']={'terms':terms,'counts':[counts[t] for t in terms],'checkpoint':ck.name,'sha256':digest(ck),'dim':x.shape[1],'seed':seed}; del model,opt
    baselines=reference_scores(cohort,ev,'validation',out,cfg)
    candidates=dict(all_scores); candidates.update(baselines)
    for name,p in all_scores.items(): candidates[f'fallback-{name}']=fallback(baselines['sharp-vote'],p,ev.o)
    methods={}; pred_dir=out/'predictions'; pred_dir.mkdir()
    for name,p in candidates.items():
        ev.export(pred_dir/f'{name}.tsv',p); methods[name]=ev.score(p)
        log(f'[validation] {name}: {methods[name]}')
    ev.truth.to_csv(out/'truth.tsv',sep='\t',header=False,index=False)
    winner=max(methods,key=lambda m:methods[m]['mean_fixed_f']); delta=methods[winner]['mean_fixed_f']-methods['sharp-vote']['mean_fixed_f']; passes=winner not in baselines and delta>=cfg['min_delta']; dump(out/'metrics.json',methods); dump(out/'history.json',histories)
    official(cfg,out)
    lock={'prepared':cohort.sha,'config':cfg,'feature_identity':cache.identity,'feature_metadata':{part:digest(cache.root/f'{part}.json') for part in ('train','validation')},'native_revisions':{'PFA':PFA_COMMIT,'PU-GO':PU_COMMIT},'checkpoints':records,'winner':winner,'delta_vs_sharp':delta,'passes_point_gate':passes,'thresholds':{m:{a:methods[m][a]['threshold'] for a in ASPECTS} for m in methods},'methods':list(methods),'source_sha256':digest(__file__),'validation_metrics_sha256':digest(out/'metrics.json'),'scope':'development only; audit unopened'}
    dump(out/'selection_lock.json',lock); log(f'[selection] {winner}; delta_vs_sharp={delta:+.5f} gate={passes}; no SOTA claim')


def components(ev,p,thresholds):
    from cafa6.knn_sharp import to_submission
    groups=sorted({r['group'] for r in ev.rows}); group_index={g:i for i,g in enumerate(groups)}
    protein_group={r['protein_id']:group_index[r['group']] for r in ev.rows}
    result=np.zeros((len(groups),3,4),np.float64)
    for i in range(0,len(ev.ids),256):
        ids=ev.ids[i:i+256]; gt=ev.truth[ev.truth.id.isin(ids)]; sc=ev.Scorer(ev.o,gt)
        pp=to_submission(p[i:i+len(ids)],top_k=1500,min_score=.01)
        curves=sc.curves(pp,ids) if pp.nnz else None
        for j,a in enumerate(ASPECTS):
            idx=np.flatnonzero(sc.in_ns[j]); gg=np.array([protein_group[sc.ids[k]] for k in idx],dtype=int)
            np.add.at(result[:,j,3],gg,1)
            if curves is None: continue
            c=curves[a]; k=int(np.argmin(abs(ev.tau-thresholds[a])))
            if not np.array_equal(idx,c['idx']): raise ValueError('Native scorer index mismatch')
            for col,key in enumerate(('prec','has','rec')): np.add.at(result[:,j,col],gg,c[key][:,k])
    return result


def component_f(x):
    pr=np.divide(x[:,0],x[:,1],out=np.zeros(3),where=x[:,1]>0); re=np.divide(x[:,2],x[:,3],out=np.zeros(3),where=x[:,3]>0)
    return np.divide(2*pr*re,pr+re,out=np.zeros(3),where=(pr+re)>0)


def paired_audit(ev,a,b,ta,tb,reps):
    x=components(ev,a,ta); y=components(ev,b,tb); point=component_f(x.sum(0))-component_f(y.sum(0)); rng=np.random.default_rng(17); draws=[]
    for _ in range(reps):
        ids=rng.integers(0,len(x),size=len(x)); w=np.bincount(ids,minlength=len(x)); xx=np.einsum('i,ijk->jk',w,x); yy=np.einsum('i,ijk->jk',w,y)
        if (xx[:,3]==0).any(): continue
        d=component_f(xx)-component_f(yy); draws.append(np.r_[d,d.mean()])
    if not draws: raise ValueError('No valid bootstrap replicates')
    lo,hi=np.quantile(draws,[.025,.975],axis=0); est=np.r_[point,point.mean()]
    return {'groups':len(x),'replicates':len(draws),'metric':'fixed development-selected IA F; observed annotations','delta':{a:{'estimate':float(v),'lo':float(l),'hi':float(h)} for a,v,l,h in zip((*ASPECTS,'mean'),est,lo,hi)}}


def confirm(cfg,cohort,cache,native,PUModel,fit,out,device):
    fit=Path(fit); lock=json.loads((fit/'selection_lock.json').read_text()); out.mkdir(parents=True,exist_ok=False)
    if lock['prepared']!=cohort.sha or lock['config']!=cfg or lock['feature_identity']!=cache.identity or lock['source_sha256']!=digest(__file__) or lock['validation_metrics_sha256']!=digest(fit/'metrics.json'): raise ValueError('Selection lock mismatch')
    for part,sha in lock['feature_metadata'].items():
        if digest(cache.root/f'{part}.json')!=sha: raise ValueError('Development feature manifest changed')
    ev=Evaluator(native,cohort,cfg,'audit'); x=cache.load('audit'); winner=lock['winner']; predictions=reference_scores(cohort,ev,'audit',out,cfg)
    if winner not in predictions:
        name=winner.removeprefix('fallback-'); p=sp.csr_matrix((len(x),len(ev.o.terms)),dtype=np.float32)
        for asp in ASPECTS:
            rec=lock['checkpoints'][f'{asp}-{name}']; ck=fit/rec['checkpoint']
            if digest(ck)!=rec['sha256']: raise ValueError('Checkpoint mismatch')
            m=build_head(PUModel,rec['terms'],rec['counts'],rec['dim'],cfg,device,rec['seed']); m.load_state_dict(torch.load(ck,map_location=device,weights_only=True)); p+=ev.lift(sparse_scores(m,x,device,cfg['batch'],1500,.01),rec['terms']); del m
        predictions[name]=p
        if winner.startswith('fallback-'): predictions[winner]=fallback(predictions['sharp-vote'],p,ev.o)
    (out/'predictions').mkdir(); results={}
    extended={}
    for name,p in predictions.items():
        ev.export(out/'predictions'/f'{name}.tsv',p); results[name]=ev.score(p,lock['thresholds'][name]); extended[name]=extended_metrics(ev,p,lock['thresholds'][name])
    dump(out/'extended_metrics.json',extended)
    ev.truth.to_csv(out/'truth.tsv',sep='\t',header=False,index=False); dump(out/'metrics.json',results); official(cfg,out)
    dump(out/'paired.json',paired_audit(ev,predictions[winner],predictions['sharp-vote'],lock['thresholds'][winner],lock['thresholds']['sharp-vote'],cfg['bootstrap']))
    dump(out/'status.json',{'winner':winner,'selection_lock_sha256':digest(fit/'selection_lock.json'),'scope':'internal audit; not SOTA'})


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--prepared',required=True); p.add_argument('--cache',required=True); p.add_argument('--encoder',required=True); p.add_argument('--stage',choices=['preflight','embed','fit','audit-embed','confirm'],required=True); p.add_argument('--out'); p.add_argument('--fit'); p.add_argument('--device',default='cuda'); args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())['competitive']; torch.set_num_threads(cfg['threads']); torch.set_float32_matmul_precision('high'); device=args.device
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    audit=args.stage in ('audit-embed','confirm')
    if audit and not args.fit: raise ValueError('Audit requires a locked fit')
    if audit:
        lock=json.loads((Path(args.fit)/'selection_lock.json').read_text())
        if lock['prepared']!=digest(Path(args.prepared)/'manifest.json') or lock['config']!=cfg or lock['source_sha256']!=digest(__file__) or lock['validation_metrics_sha256']!=digest(Path(args.fit)/'metrics.json'): raise ValueError('Invalid audit lock')
        if not lock['passes_point_gate']: raise ValueError('Development gate failed; leave audit unopened')
    cohort=Cohort(args.prepared,cfg,['train','validation','audit'] if audit else ['train','validation']);
    if Path(cfg['ontology_for_cli']).resolve()!=Path(cohort.ontology).resolve(): raise ValueError('Official ontology path mismatch')
    spec=cfg['encoders'][args.encoder]; cache=FeatureCache(args.cache,spec,cohort)
    if args.stage=='preflight':
        native=native_scorer(cfg['pfa_repo']); pu=native_pu(cfg['pu_repo'])
        for binary in ('diamond', 'cafaeval') if cfg.get('official',True) else ('diamond',):
            if shutil.which(binary) is None: raise RuntimeError(f'Missing {binary}')
        model=build_head(pu,['a','b','c'],[4,2,1],8,cfg,'cpu',17); x=torch.randn(4,8); y=torch.eye(3)[[0,1,2,0]]
        loss=model(x,y); loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None): raise ValueError('Native PU loss or gradients nonfinite')
        o,sc,_=native; go=o(cohort.ontology,cfg['ia']); rows=[]
        for a in ASPECTS:
            r=next(r for r in cohort.rows['train'] if 0<len(r['labels'])<300 and any(go.ns[go.idx[t]]==ASPECTS.index(a) and go.ia[go.idx[t]]>0 for t in r['labels']))
            rows.append(r)
        ids=list(dict.fromkeys(r['protein_id'] for r in rows)); truth=pd.DataFrame([(r['protein_id'],t) for r in rows for t in r['labels']],columns=['id','term']).drop_duplicates(); s=sc(go,truth)
        y=s.o.label_matrix([set(truth[truth.id==i].term) for i in ids],close=True); score=s.fmax(s.curves(y,ids))
        if not all(np.isfinite(score[a]) and score[a]>.99 for a in ASPECTS): raise ValueError(f'Native scorer self-check failed: {score}')
        log(f'[preflight] pinned native PU-GO loss={loss.item():.6g}; native scorer perfect-label check={score}; dependencies passed')
    elif args.stage=='embed':
        for part in ('train','validation'): cache.extract(part,device,cfg['token_budget'])
    elif args.stage=='audit-embed':
        if lock['feature_identity']!=cache.identity: raise ValueError('Wrong selected encoder')
        cache.extract('audit',device,cfg['token_budget'])
    else:
        native=native_scorer(cfg['pfa_repo']); pu=native_pu(cfg['pu_repo'])
        if args.stage=='fit': train_heads(cfg,cohort,cache,native,pu,Path(args.out),device)
        else: confirm(cfg,cohort,cache,native,pu,args.fit,Path(args.out),device)

if __name__=='__main__': main()
