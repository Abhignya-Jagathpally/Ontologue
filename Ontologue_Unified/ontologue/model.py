"""A controlled PLM experiment: mean readout versus local evidence supervision."""
import hashlib
import random
import torch
from torch import nn
from torch.nn import functional as F


class ProteinEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fixture = config['kind'] == 'fixture'
        if self.fixture:
            self.width = 32
            self.alphabet = {a:i+1 for i,a in enumerate('ACDEFGHIKLMNPQRSTVWYXBZUO')}
            self.encoder = nn.Embedding(len(self.alphabet)+1,self.width,padding_idx=0)
            generator = torch.Generator().manual_seed(101)
            with torch.no_grad():
                self.encoder.weight.copy_(torch.randn(self.encoder.weight.shape,generator=generator)*.1)
            self.encoder.requires_grad_(False)
        else:
            import re
            from transformers import AutoModel, AutoTokenizer
            if not re.fullmatch('[0-9a-f]{40}',config.get('revision') or ''):
                raise ValueError('Require pinned encoder revision')
            self.tokenizer = AutoTokenizer.from_pretrained(config['name'], revision=config['revision'])
            self.encoder = AutoModel.from_pretrained(config['name'], revision=config['revision'], add_pooling_layer=False)
            self.width = self.encoder.config.hidden_size
            self.encoder.requires_grad_(False)
            if config['kind']=='lora':
                from peft import LoraConfig, get_peft_model
                self.encoder = get_peft_model(self.encoder,LoraConfig(r=config['rank'],lora_alpha=config['rank'],target_modules=['query','value'],lora_dropout=0.,bias='none'))
            elif config['kind']!='frozen':
                raise ValueError('Unknown encoder kind')
        self.trainable = any(p.requires_grad for p in self.encoder.parameters())

    def forward(self, sequences, device):
        lengths = [len(s) for s in sequences]
        if self.fixture:
            ids = torch.zeros(len(sequences),max(lengths),dtype=torch.long,device=device)
            for i,s in enumerate(sequences):
                ids[i,:len(s)] = torch.tensor([self.alphabet[a] for a in s],device=device)
            return self.encoder(ids),ids!=0
        tokens = self.tokenizer(sequences, return_tensors='pt', padding=True, truncation=False, return_special_tokens_mask=True)
        special = tokens.pop('special_tokens_mask').to(device).bool()
        tokens = {k:v.to(device) for k,v in tokens.items()}
        if not self.trainable:
            self.encoder.eval()
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable):
            h = self.encoder(**tokens).last_hidden_state
        mask = tokens['attention_mask'].bool() & ~special
        if mask.sum(1).tolist() != lengths:
            raise ValueError('Tokenizer does not preserve one token per residue')
        # Remove special tokens and preserve original residue coordinates.
        values = [x[m] for x,m in zip(h,mask)]
        residue = nn.utils.rnn.pad_sequence(values,batch_first=True)
        valid = torch.arange(residue.shape[1],device=device)[None,:] < torch.tensor(lengths,device=device)[:,None]
        return residue,valid


class FunctionModel(nn.Module):
    def __init__(self, encoder, terms, cfg):
        super().__init__()
        self.encoder = encoder
        self.local = cfg['readout']=='local'
        self.project = nn.Sequential(nn.Linear(encoder.width,cfg['width']),nn.LayerNorm(cfg['width']),nn.GELU())
        d = cfg['width']
        self.queries = nn.Embedding(terms,d)
        self.classifier = nn.Embedding(terms,d)
        self.bias = nn.Parameter(torch.zeros(terms))
        self.conservation = nn.Linear(d,1)
        self.sites = nn.Linear(d,2)
        self.contacts = nn.Linear(d,d,bias=False)

    def encode(self, sequences, device):
        h, mask = self.encoder(sequences,device)
        return self.project(h),mask

    def score(self, h, mask, ids, explain=False):
        mean = (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        # Each term has a shared scoring direction and optional local residual.
        base = mean@self.classifier(ids).T+self.bias[ids]
        attention = None
        if self.local:
            keys = F.normalize(h,dim=-1)
            query = F.normalize(self.queries(ids),dim=-1)
            attention = (keys@query.T*8).masked_fill(~mask[...,None],-torch.inf).softmax(dim=1)
            local = torch.einsum('blt,bld->btd',attention,h)
            base = base+torch.einsum('btd,td->bt',local-mean[:,None,:],self.classifier(ids)) * 0.5
        return (base,attention) if explain else base

    def auxiliary(self, h, records, shuffle=False):
        sums = {k:[] for k in ('structure','conservation','sites')}
        for i,row in enumerate(records):
            evidence = row['evidence']; n=len(row['sequence']); x=h[i,:n]
            # Matched positional-null ablation preserves coverage and target distributions.
            rng=random.Random(int(hashlib.sha256(row['protein_id'].encode()).hexdigest()[:12],16))
            perm=list(range(n)); rng.shuffle(perm)
            def pos(j): return perm[j-1] if shuffle else j-1
            if 'structure' in evidence:
                pairs=evidence['structure']['payload']['residue_distance_matrix']
                if pairs:
                    idx=torch.tensor([[pos(a),pos(b)] for a,b,_ in pairs],device=h.device)
                    target=torch.tensor([float(d<8) for _,_,d in pairs],device=h.device)
                    v=self.contacts(x)
                    pred=(v[idx[:,0]]*v[idx[:,1]]).sum(-1)/(v.shape[-1]**.5)
                    sums['structure'].append(F.binary_cross_entropy_with_logits(pred,target))
            if 'conservation' in evidence:
                values=evidence['conservation']['payload']['residue_conservation_scores']
                valid=[(pos(j+1),v) for j,v in enumerate(values) if v is not None]
                if valid:
                    ids,values=zip(*valid)
                    target=torch.tensor(values,device=h.device,dtype=h.dtype)
                    pred=self.conservation(x[list(ids)]).squeeze(-1).sigmoid()
                    sums['conservation'].append(F.mse_loss(pred,target))
            if 'sites' in evidence:
                site=evidence['sites']['payload']; score=self.sites(x).log_softmax(dim=0)
                for j,k in enumerate(('active_site_positions','ligand_binding_residues')):
                    if site[k]:
                        # Conditional localization over observed sites; no binary negative labels invented.
                        sums['sites'].append(-score[[pos(a) for a in site[k]],j].mean())
        return {k:torch.stack(v).mean() if v else h.sum()*0 for k,v in sums.items()}
