from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MeanResidues:
    def __init__(self, root, rows, encoder):
        root = Path(root)
        manifest = json.loads((root / 'manifest.json').read_text())
        if manifest['encoder'] != encoder:
            raise ValueError('Encoder configuration does not match cache')
        self.entries = manifest['entries']
        self.dimension = manifest['dimension']
        if (root / 'residues.f16').stat().st_size != 2 * manifest['residues'] * self.dimension:
            raise ValueError('Invalid residue cache size')
        self.residues = np.memmap(root / 'residues.f16', mode='r', dtype=np.float16,
                                  shape=(manifest['residues'], self.dimension))
        for p in rows:
            start, end = self.entries[hashlib.sha256(p.sequence.encode()).hexdigest()]
            if end - start != len(p.sequence) or not 0 <= start < end <= len(self.residues):
                raise ValueError(f'Invalid residue offsets for {p.accession}')
        print(f'[cache] verified {len(rows):,} proteins; dimension={self.dimension}', flush=True)

    def pool(self, rows):
        print(f'[pool] before rows={len(rows):,}', flush=True)
        x = np.empty((len(rows), self.dimension), dtype=np.float32)
        for i, p in enumerate(rows):
            start, end = self.entries[hashlib.sha256(p.sequence.encode()).hexdigest()]
            x[i] = self.residues[start:end].mean(0, dtype=np.float32)
        if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
            raise ValueError('Nonfinite or zero embedding')
        print(f'[pool] after shape={x.shape}', flush=True)
        return x


class FunctionalProjection(nn.Module):
    def __init__(self, dimension, hidden, terms, dropout):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(dimension, hidden), nn.LayerNorm(hidden),
                                     nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.classifier = nn.Linear(hidden, terms)

    def encode(self, x):
        return F.normalize(self.project(x), dim=-1)

    def forward(self, x):
        return self.classifier(self.encode(x))


class ProjectionTrainer:
    def __init__(self, cfg, vocab, device):
        self.cfg, self.vocab, self.device = cfg, vocab, device
        self.masks = [torch.as_tensor(vocab.aspects == a, device=device) for a in sorted(set(vocab.aspects))]

    def loss(self, logits, y, positive):
        active = torch.zeros_like(y, dtype=torch.bool)
        for mask in self.masks:
            active[:, mask] = y[:, mask].any(1, keepdim=True)
        weights = torch.where(y, positive, self.cfg['unknown_weight']) * active
        return (F.binary_cross_entropy_with_logits(logits, y.float(), reduction='none') * weights).sum() / weights.sum().clamp_min(1)

    def fit(self, train, labels, early, early_labels):
        cfg = self.cfg
        model = FunctionalProjection(train.shape[1], cfg['hidden'], labels.shape[1], cfg['dropout']).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        counts = np.asarray(labels.sum(0)).ravel()
        positive = torch.as_tensor(np.clip(np.sqrt(len(train) / np.maximum(counts, 1)), 1, cfg['positive_cap']), dtype=torch.float32, device=self.device)
        rng = np.random.default_rng(cfg['seed'])
        history, best, state = [], float('inf'), None
        for epoch in range(cfg['epochs']):
            for training, x, y in [(True, train, labels), (False, early, early_labels)]:
                model.train(training)
                ix = rng.permutation(len(x)) if training else np.arange(len(x))
                total = 0.
                with torch.set_grad_enabled(training):
                    for start in range(0, len(ix), cfg['batch_size']):
                        b = ix[start:start+cfg['batch_size']]
                        loss = self.loss(model(torch.from_numpy(x[b]).to(self.device)), torch.from_numpy(y[b].toarray().astype(bool)).to(self.device), positive)
                        if not torch.isfinite(loss):
                            raise ValueError('Nonfinite projection loss')
                        if training:
                            opt.zero_grad(); loss.backward(); opt.step()
                        total += loss.item() * len(b)
                if training:
                    train_loss = total / len(x)
                else:
                    val = total / len(x)
            history.append({'epoch': epoch+1, 'train_loss': train_loss, 'early_loss': val})
            print(f'[projection] {history[-1]}', flush=True)
            if val < best:
                best = val
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(state)
        return model.eval(), history

    @torch.inference_mode()
    def encode(self, model, x):
        return np.concatenate([model.encode(torch.from_numpy(x[i:i+1024]).to(self.device)).cpu().numpy() for i in range(0, len(x), 1024)])
