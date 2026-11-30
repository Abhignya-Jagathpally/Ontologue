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
        self.adapt = False
        if config.get('lora',False):
            raise ValueError('This version uses a frozen encoder; LoRA is a separate controlled experiment')
        self.backbone.requires_grad_(False)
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


