from abc import ABC, abstractmethod
import numpy as np
import torch
from torch import nn
from .util import log


class ProteinEncoder(nn.Module, ABC):
    @abstractmethod
    def residues(self, sequences):
        pass

    def forward(self, sequences):
        return torch.stack([r.mean(dim=0) for r in self.residues(sequences)])


class FixtureEncoder(ProteinEncoder):
    alphabet = 'ACDEFGHIKLMNPQRSTVWYBXZJUO'

    def __init__(self):
        super().__init__()
        self.register_buffer('basis', torch.eye(len(self.alphabet)))
        self.dimension = len(self.alphabet)

    def residues(self, sequences):
        return [self.basis[[self.alphabet.index(c) for c in s]] for s in sequences]


class ESMEncoder(ProteinEncoder):
    def __init__(self, config):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        import re
        if not re.fullmatch(r'[0-9a-f]{40}', config.get('revision','')):
            raise ValueError('Pin encoder revision to a full commit SHA')
        self.tokenizer = AutoTokenizer.from_pretrained(config['checkpoint'], revision=config['revision'])
        self.backbone = AutoModel.from_pretrained(config['checkpoint'], revision=config['revision'])
        self.dimension = self.backbone.config.hidden_size
        self.window = config['window']
        self.window_batch = config['window_batch']
        if self.window < 1 or self.window > self.backbone.config.max_position_embeddings - 2:
            raise ValueError('Invalid window size')
        self.adapt = config.get('lora', False)
        self.backbone.requires_grad_(False)
        if self.adapt:
            from peft import LoraConfig, get_peft_model
            self.backbone = get_peft_model(self.backbone, LoraConfig(r=8,lora_alpha=16,target_modules=['query','value'],lora_dropout=0.05))
        log(f'[encoder] ESM dimension={self.dimension}, LoRA={self.adapt}, window={self.window}, trainable={sum(p.numel() for p in self.parameters() if p.requires_grad):,}')

    def train(self, mode=True):
        super().train(mode)
        if not self.adapt:
            self.backbone.eval()
        return self

    def residues(self, sequences):
        chunks = [(i,s[j:j+self.window]) for i,s in enumerate(sequences) for j in range(0,len(s),self.window)]
        parts = [[] for _ in sequences]
        device = next(self.backbone.parameters()).device
        for start in range(0,len(chunks),self.window_batch):
            batch = chunks[start:start+self.window_batch]
            tokens = self.tokenizer([s for _,s in batch],padding=True,return_tensors='pt',return_special_tokens_mask=True)
            special = tokens.pop('special_tokens_mask').to(device).bool()
            tokens = {k:v.to(device) for k,v in tokens.items()}
            with torch.set_grad_enabled(self.adapt and torch.is_grad_enabled()):
                z = self.backbone(**tokens).last_hidden_state
            mask = tokens['attention_mask'].bool() & ~special
            for row,(i,seq) in enumerate(batch):
                r = z[row,mask[row]]
                if len(r) != len(seq):
                    raise ValueError('Tokenizer/residue alignment mismatch')
                parts[i].append(r)
        return [torch.cat(p) for p in parts]


class FunctionPredictor(nn.Module):
    def __init__(self, encoder, terms, config):
        super().__init__()
        self.encoder = encoder
        self.pool = config['pool']
        self.cache = {}
        self.cache_enabled = self.pool == 'mean' and not getattr(encoder, 'adapt', False)
        if self.pool not in ('mean','attention'):
            raise ValueError('Unknown pooling')
        self.attention = nn.Linear(encoder.dimension,1) if self.pool == 'attention' else None
        hidden = config['hidden']
        self.head = nn.Sequential(nn.LayerNorm(encoder.dimension),nn.Linear(encoder.dimension,hidden),nn.GELU(),nn.Dropout(config['dropout']),nn.Linear(hidden,terms))

    def features(self, sequences):
        if self.cache_enabled:
            missing = list(dict.fromkeys(s for s in sequences if s not in self.cache))
            if missing:
                with torch.no_grad():
                    for seq, vector in zip(missing, self.encoder(missing)):
                        self.cache[seq] = vector.detach().cpu()
            device = next(self.head.parameters()).device
            return torch.stack([self.cache[s] for s in sequences]).to(device)
        residues = self.encoder.residues(sequences)
        if self.attention is None:
            return torch.stack([r.mean(0) for r in residues])
        return torch.stack([(self.attention(r).softmax(0)*r).sum(0) for r in residues])

    def forward(self, sequences):
        return self.head(self.features(sequences))

    def explain(self, sequence, term, width=8):
        self.eval()
        with torch.no_grad():
            original = self([sequence]).sigmoid()[0,term].item()
            windows = []
            for start in range(0,len(sequence),width):
                end = min(start+width,len(sequence))
                masked = sequence[:start]+'X'*(end-start)+sequence[end:]
                value = self([masked]).sigmoid()[0,term].item()
                windows.append({'start_1based':start+1,'end_1based':end,'probability_drop':original-value})
            attention = None if self.attention is None else self.attention(self.encoder.residues([sequence])[0]).softmax(0).flatten().tolist()
        return {'learned_probability':original,'occlusion':windows,'global_pool_attention':attention}


def build_model(config, terms):
    encoder = FixtureEncoder() if config['encoder']['kind']=='fixture' else ESMEncoder(config['encoder'])
    model = FunctionPredictor(encoder, terms, config)
    log(f'[model] {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters')
    return model
