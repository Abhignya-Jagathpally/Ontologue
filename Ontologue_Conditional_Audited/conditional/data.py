"""Leakage-safe development dataset; candidate selection never reads labels."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from evolution.profiles import Profiles
from ontologue.io import ROOTS, log


def candidates_from_scores(scores, namespaces, k):
    """Fixed union of independent proposals, then global-context fill.
    scores columns: neural, evolutionary, retrieval, context-only proposal.
    All terms retain a global score, whether or not selected here."""
    out=[]
    for ns in sorted(set(namespaces)):
        ids=np.flatnonzero(namespaces==ns)
        n=min(k,len(ids)); chosen=[]; seen=set()
        orders=[ids[np.argsort(-scores[ids,c],kind='stable')[:n]] for c in range(scores.shape[1])]
        # Round-robin avoids starving the context-only proposal path.
        for i in range(n):
            for order in orders:
                j=int(order[i])
                if j not in seen:
                    chosen.append(j); seen.add(j)
                    if len(chosen)==n: break
            if len(chosen)==n: break
        out.extend(chosen)
    return np.array(out,np.int64)


class ProteinEvidence(Dataset):
    def __init__(self, rows, global_features, priors, labels, namespaces, hits, terms,
                 ontology, references, residue_encoder, biology, cfg):
        self.rows,self.features,self.priors,self.labels=rows,global_features,priors,labels
        self.namespaces=np.asarray(namespaces); self.hits=hits; self.terms=terms
        self.ontology,self.references,self.encoder,self.biology=ontology,references,residue_encoder,biology
        self.cfg=cfg; self.proposals=None; self.mode='full'; self.cache={}; self.bio_cache={}
        self.disk_profiles=Path(cfg['profile_directory']) if cfg.get('profile_directory') else None
        if self.disk_profiles: self.disk_profiles.mkdir(parents=True,exist_ok=True)
        self.reference_labels={k:set(v['labels']) for k,v in references.items()}
        self.reference_groups={k:v['group'] for k,v in references.items()}
        self.observed=np.array([np.asarray(labels[:,self.namespaces==a].getnnz(1)>0) for a in range(3)]).T

    def __len__(self): return len(self.rows)

    def base(self,i):
        r=self.rows[i]; h=self.hits.get(r['protein_id'],[])
        context=np.array([bool(h),max((v.identity for v in h),default=0)/100,len(h)/50],np.float32)
        scores=np.stack([np.asarray(v[i].toarray()).ravel() for v in self.priors],axis=-1).astype(np.float32)
        return dict(protein=np.array(self.features[i],np.float32),scores=scores,hit_context=context,
                    target=self.labels[i].toarray().ravel().astype(np.float32),observed=self.observed[i],index=i)

    def get_candidates(self,i,scores):
        if self.proposals is None: raise RuntimeError('Context proposals not frozen')
        proposal=self.proposals[i].toarray().ravel()
        return candidates_from_scores(np.column_stack([scores,proposal]),self.namespaces,self.cfg['local_terms_per_aspect'])

    def profile(self,i,ids,mode):
        r=self.rows[i]; hs=self.hits.get(r['protein_id'],[])
        n=len(r['sequence']); aggregate=np.zeros((len(ids),2),np.float32); local=np.zeros((len(ids),n,2),np.float32)
        if len(hs)<4: return aggregate,local
        prof=Profiles(hs,r['sequence'],self.reference_labels,self.reference_groups,self.cfg['seed'],r['protein_id'],self.cfg['alpha'],self.cfg['min_support'],self.cfg['min_positions'])
        for j,t in enumerate(ids):
            term=self.terms[t]; e=prof.measure(term,self.ontology.parents[term]-ROOTS,mode)
            aggregate[j]=[e.value,e.reliability]
            for p,v in e.top_positions:
                local[j,p-1]=[v,e.reliability]
        return aggregate,local

    def bio(self,i):
        if i not in self.bio_cache:
            values,side=self.biology.encode(self.rows[i]); self.bio_cache[i]=(values,side)
        return self.bio_cache[i]

    def __getitem__(self,i):
        item=self.base(i)
        if self.mode=='global': return item
        ids=self.get_candidates(i,item['scores']); r=self.rows[i]
        residue=self.encoder.encode(r['sequence']).astype(np.float32)
        bio,side=self.bio(i)
        sites=np.zeros((len(ids),len(residue)),np.float32)
        for field in ('active_site_positions','ligand_binding_residues'):
            for site in side.get(field,[]):
                if not site.get('go_id'): continue
                for j,t in enumerate(ids):
                    if self.terms[t]==site['go_id']: sites[j,int(site['position'])-1]=1
        profile_mode={'shuffle-positions':'shuffle-positions','shuffle-labels':'shuffle-labels'}.get(self.mode,'matched')
        key=(i,profile_mode)
        # Profiles can be expensive. Small bounded LRU; never use target labels.
        if self.mode in ('context','unconditioned','local-only'):
            profile=np.zeros((len(ids),2),np.float32); position=np.zeros((len(ids),len(residue),2),np.float32); bio=np.zeros_like(bio)
        else:
            if key not in self.cache:
                if len(self.cache)>=self.cfg.get('profile_cache_size',128): self.cache.pop(next(iter(self.cache)))
                cachefile=self.disk_profiles/f'{i}-{profile_mode}.npz' if self.disk_profiles else None
                if cachefile is not None and cachefile.exists():
                    with np.load(cachefile,allow_pickle=False) as z:
                        if not np.array_equal(z['ids'],ids): raise ValueError('Profile cache candidate mismatch')
                        profile=z['profile']; position=np.zeros((len(ids),len(residue),2),np.float32); position[z['term'],z['pos']]=z['values']
                else:
                    profile,position=self.profile(i,ids,profile_mode)
                    if cachefile is not None:
                        term,pos=np.nonzero(position.any(-1)); temp=cachefile.with_suffix('.tmp.npz')
                        np.savez_compressed(temp,ids=ids,profile=profile,term=term,pos=pos,values=position[term,pos]); temp.rename(cachefile)
                self.cache[key]=(profile,position)
            profile,position=self.cache[key]
        # Mean local residue representation of true structural contacts. Mask
        # missing structures with zero contribution. Same protein positions.
        neighbor=np.zeros_like(residue)
        if self.mode not in ('context','unconditioned','local-only') and 'residue_contact_map' in side:
            edges=side['residue_contact_map']; deg=np.bincount(edges.ravel(),minlength=len(residue))
            if len(edges):
                np.add.at(neighbor,edges[:,0],residue[edges[:,1]]); np.add.at(neighbor,edges[:,1],residue[edges[:,0]])
                neighbor/=np.maximum(deg[:,None],1)
        if self.mode=='shuffle-positions':
            # Shuffle local residue sequence within contiguous blocks, preserving
            # length; alignment profile has its own matched shuffle.
            rng=np.random.default_rng(self.cfg['seed']+i); order=np.arange(len(residue))
            for start in range(0,len(order),64): order[start:start+64]=rng.permutation(order[start:start+64])
            residue=residue[order]; bio=bio[order]; neighbor=neighbor[order]
        item.update(residue=residue,bio=bio,candidates=ids,profile=profile,position=position,sites=sites,neighbor=neighbor)
        return item


def collate(items):
    keys=['protein','scores','hit_context','target','observed','index']; out={k:torch.as_tensor(np.stack([r[k] for r in items])) for k in keys}
    if 'residue' not in items[0]: return out
    b=len(items); length=max(len(r['residue']) for r in items); k=len(items[0]['candidates']); dim=items[0]['residue'].shape[1]
    out.update(residue=torch.zeros(b,length,dim),neighbor=torch.zeros(b,length,dim),residue_mask=torch.zeros(b,length,dtype=torch.bool),bio=torch.zeros(b,length,10),position=torch.zeros(b,k,length,2),sites=torch.zeros(b,k,length))
    for i,r in enumerate(items):
        n=len(r['residue']); out['residue'][i,:n]=torch.from_numpy(r['residue']); out['neighbor'][i,:n]=torch.from_numpy(r['neighbor']); out['bio'][i,:n]=torch.from_numpy(r['bio']); out['residue_mask'][i,:n]=True; out['position'][i,:,:n]=torch.from_numpy(r['position']); out['sites'][i,:,:n]=torch.from_numpy(r['sites'])
    for key in ('candidates','profile'): out[key]=torch.as_tensor(np.stack([r[key] for r in items]))
    return out
