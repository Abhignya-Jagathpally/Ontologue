from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from .model import ESMEncoder, FixtureEncoder
from .util import log, write_json


class ResidueStore:
    """Frozen residue embeddings, written once, read by offset. No label inputs."""
    def __init__(self, root, rows, config, device, batch_size):
        self.root = Path(root)
        unique = list({p.sequence:p for p in rows}.values())
        hashes = {hashlib.sha256(p.sequence.encode()).hexdigest():p.sequence for p in unique}
        if self.root.exists():
            manifest_path=self.root/'manifest.json'
            if not manifest_path.exists():
                raise RuntimeError(f'Incomplete or concurrently building cache: {self.root}')
            manifest=json.loads(manifest_path.read_text())
            if manifest['encoder']!=config or set(manifest['entries'])!=set(hashes):
                raise ValueError('Cache encoder or sequence set changed')
            self.dimension=manifest['dimension']; size=manifest['residues']*self.dimension*2
            if (self.root/'residues.f16').stat().st_size!=size:
                raise ValueError('Cache byte count mismatch')
            self.offsets={hashes[k]:tuple(v) for k,v in manifest['entries'].items()}
            if any(e-s!=len(seq) or not 0<=s<e<=manifest['residues'] for seq,(s,e) in self.offsets.items()):
                raise ValueError('Cache coordinate mismatch')
            self.array=np.memmap(self.root/'residues.f16',dtype=np.float16,mode='r',shape=(manifest['residues'],self.dimension))
            log(f'[cache] reuse verified manifest: {self.root}, shape={self.array.shape}')
            return
        self.root.mkdir(parents=True,exist_ok=False)
        self.encoder = FixtureEncoder() if config['kind']=='fixture' else ESMEncoder(config)
        if getattr(self.encoder,'adapt',False):
            raise ValueError('Frozen cache cannot be used with LoRA')
        self.encoder.to(device).eval(); self.dimension = self.encoder.dimension
        self.offsets = {}
        # Sorting by length reduces padding during extraction.
        unique.sort(key=lambda p:len(p.sequence))
        size = sum(len(p.sequence) for p in unique)*self.dimension*2
        if size > shutil.disk_usage(root).free*.9:
            raise OSError(f'Insufficient cache disk: {size:,} bytes required')
        log(f'[cache] before unique={len(unique):,}, residues={sum(len(p.sequence) for p in unique):,}, bytes={size:,}')
        self.array = np.memmap(self.root/'residues.f16',dtype=np.float16,mode='w+',
                               shape=(sum(len(p.sequence) for p in unique),self.dimension))
        offset=0
        with torch.inference_mode():
            for start in range(0,len(unique),batch_size):
                batch = unique[start:start+batch_size]
                for p,z in zip(batch,self.encoder.residues([p.sequence for p in batch])):
                    end=offset+len(p.sequence)
                    if z.shape!=(len(p.sequence),self.dimension) or not torch.isfinite(z).all():
                        raise ValueError('Invalid residue embeddings')
                    self.array[offset:end]=z.float().cpu().numpy()
                    self.offsets[p.sequence]=(offset,end); offset=end
                if start==0 or (start//batch_size+1)%100==0:
                    log(f'[cache] encoded={min(start+batch_size,len(unique)):,}/{len(unique):,}, residues={offset:,}')
        self.array.flush()
        write_json(self.root/'manifest.tmp',{'encoder':config,'dimension':self.dimension,'residues':offset,
            'entries':{hashlib.sha256(s.encode()).hexdigest():list(v) for s,v in self.offsets.items()}})
        (self.root/'manifest.tmp').replace(self.root/'manifest.json')
        del self.encoder
        log(f'[cache] after shape={self.array.shape}, dtype={self.array.dtype}')

    def batch(self, rows, device):
        z = [torch.from_numpy(np.array(self.array[s:e],dtype=np.float32)) for p in rows
             for s,e in [self.offsets[p.sequence]]]
        length = torch.tensor([len(p.sequence) for p in rows],device=device)
        x = pad_sequence(z,batch_first=True).to(device)
        mask = torch.arange(x.shape[1],device=device)[None,:]<length[:,None]
        return x,mask


class GOFunctionHead(nn.Module):
    """Shared residue attention heads, term-conditioned pooling and GO message passing."""
    def __init__(self, dimension, vocab, config):
        super().__init__()
        hidden, heads = config['hidden'],config['heads']
        self.graph = config['graph']; self.pool = config['pool']
        if self.pool not in ('attention','mean'):
            raise ValueError('Unknown pool')
        self.input = nn.Linear(dimension,hidden)
        self.context = nn.Conv1d(hidden,hidden,3,padding=1)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(config['dropout'])
        self.attention = nn.Linear(hidden,heads)
        self.terms = nn.Parameter(torch.randn(len(vocab.terms),hidden)*.02)
        self.term_mix = nn.Linear(hidden,heads)
        self.graph_map = nn.Linear(hidden,hidden,bias=False)
        self.bias = nn.Parameter(torch.zeros(len(vocab.terms)))
        self.direct = nn.Linear(hidden, len(vocab.terms))
        self.motif = nn.Linear(hidden, len(vocab.terms), bias=False) if self.pool == "attention" else None
        c,p = zip(*vocab.edges) if vocab.edges else ([],[])
        self.register_buffer('child',torch.tensor(c,dtype=torch.long))
        self.register_buffer('parent',torch.tensor(p,dtype=torch.long))
        self.hidden = hidden

    def term_vectors(self):
        if not self.graph or not self.child.numel():
            return self.terms
        aggregate = torch.zeros_like(self.terms)
        count = torch.zeros(len(self.terms),device=self.terms.device)
        aggregate.index_add_(0,self.child,self.terms[self.parent])
        aggregate.index_add_(0,self.parent,self.terms[self.child])
        ones = torch.ones_like(self.child,dtype=count.dtype)
        count.index_add_(0,self.child,ones); count.index_add_(0,self.parent,ones)
        return self.terms + self.graph_map(aggregate/count.clamp_min(1)[:,None])

    def forward(self, x, mask, explain=False):
        h = self.input(x)*mask[:,:,None]
        h = self.norm(h+F.gelu(self.context(h.transpose(1,2)).transpose(1,2)))
        h = self.dropout(h)*mask[:,:,None]
        t = self.term_vectors()
        if self.pool=='mean':
            attention = mask[:,:,None].float()/mask.sum(1)[:,None,None]
            mix = torch.ones((len(t),1),device=x.device)
        else:
            attention = self.attention(h).masked_fill(~mask[:,:,None],-torch.inf).softmax(1)
            mix = self.term_mix(t).softmax(-1)
        pooled = torch.einsum('blh,bld->bhd',attention,h)
        mean = h.sum(1)/mask.sum(1)[:,None]
        score = self.direct(mean) + torch.einsum('bhd,td,th->bt',pooled,t,mix)/self.hidden**.5 + self.bias
        if self.motif is not None:
            score = score + self.motif(h.masked_fill(~mask[:,:,None],-torch.inf).amax(1))
        return (score,attention,mix) if explain else score

    def hierarchy_loss(self, logits):
        if not self.child.numel():
            return logits.sum()*0
        p=logits.sigmoid()
        return F.relu(p[:,self.child]-p[:,self.parent]).square().mean()

    @torch.no_grad()
    def explain(self,x,mask,term,width=8):
        self.eval(); score,attention,mix=self(x,mask,explain=True)
        length=int(mask[0].sum())
        original=score[0,term].sigmoid().item()
        weights=(attention[0,:length]*mix[term]).sum(-1).cpu().tolist()
        occlusion=[]
        for start in range(0,length,width):
            end=min(start+width,length); altered=x.clone(); altered[:,start:end]=0
            changed=self(altered,mask)[0,term].sigmoid().item()
            occlusion.append({'start':start+1,'end':end,'score_drop':original-changed})
        return {'raw_sequence_score':original,'term_conditioned_attention_component':weights,'embedding_occlusion':occlusion}
