"""Pinned pretrained residue and biomedical text encoders with immutable caches."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from ontologue.io import digest, dump, log
from contemporary.semantic import definitions


class ResidueEncoder:
    def __init__(self, spec, device, cache):
        self.spec, self.device = spec, device
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.model = None

    def load(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.spec['name'], revision=self.spec['revision'])
        dtype = torch.bfloat16 if self.device.startswith('cuda') and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModel.from_pretrained(self.spec['name'], revision=self.spec['revision'], torch_dtype=dtype).to(self.device).eval()
        self.dtype = str(dtype)
        log(f'[residues] {self.spec["name"]}@{self.spec["revision"]} dtype={dtype}')

    def key(self, sequence):
        return hashlib.sha256(json.dumps([self.spec, sequence, 'nonoverlapping-last-layer-fp16-v1'], sort_keys=True).encode()).hexdigest()

    def encode(self, sequence):
        key = self.key(sequence)
        f, meta = self.cache/f'{key}.npy', self.cache/f'{key}.json'
        if f.exists() and meta.exists():
            m = json.loads(meta.read_text())
            if m['sha256'] != digest(f):
                raise ValueError(f'Corrupt residue cache: {f}')
            result = np.load(f, allow_pickle=False)
            if result.shape != tuple(m['shape']) or len(result) != len(sequence) or not np.isfinite(result).all():
                raise ValueError('Invalid cached residue dimensions')
            return result
        if f.exists() or meta.exists():
            raise ValueError(f'Incomplete residue cache: {key}')
        if self.model is None:
            self.load()
        blocks = []
        for start in range(0, len(sequence), 1022):
            window = sequence[start:start+1022]
            enc = self.tok(window, return_tensors='pt', return_special_tokens_mask=True)
            special = enc.pop('special_tokens_mask').to(self.device).bool()
            enc = {k:v.to(self.device) for k,v in enc.items()}
            valid = enc['attention_mask'].bool() & ~special
            with torch.inference_mode():
                h = self.model(**enc).last_hidden_state[valid].float().cpu().numpy()
            if len(h) != len(window):
                raise ValueError('Residue token count mismatch')
            blocks.append(h.astype(np.float16))
        result = np.concatenate(blocks)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite residue representations')
        temp = f.with_suffix('.tmp.npy'); np.save(temp, result); temp.rename(f)
        dump(meta, {'sha256':digest(f), 'shape':list(result.shape), 'model':self.spec})
        return result

    def materialize(self, rows):
        for i, row in enumerate(rows):
            h = self.encode(row['sequence'])
            if i == 0 or (i+1)%100 == 0 or i+1 == len(rows):
                log(f'[residues] {i+1}/{len(rows)} shape={h.shape}')
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FunctionEncoder:
    def __init__(self, spec, device):
        self.spec, self.device = spec, device

    def encode(self, ontology_path, ontology, terms, out):
        from transformers import AutoModel, AutoTokenizer
        out = Path(out)
        identity = {'model':self.spec,'ontology':digest(ontology_path),'terms':list(terms)}
        if (out/'identity.json').exists():
            old = json.loads((out/'identity.json').read_text())
            if old['identity'] != identity or old['sha256'] != digest(out/'functions.npy'):
                raise ValueError('Function representation cache changed')
            return np.load(out/'functions.npy',allow_pickle=False)
        out.mkdir(parents=True,exist_ok=True)
        desc = definitions(ontology_path)
        if any(t not in desc for t in terms):
            raise ValueError('Ontology term without source text')
        # Actual pretrained biomedical text encoder, not a claimed native ProtST
        # checkpoint. Include immediate parent definitions as specified context.
        texts = [desc[t]+' Parents: '+'; '.join(desc[p].split('"')[0][:160] for p in sorted(ontology.parents[t]) if p in desc) for t in terms]
        tok = AutoTokenizer.from_pretrained(self.spec['name'],revision=self.spec['revision'])
        model = AutoModel.from_pretrained(self.spec['name'],revision=self.spec['revision']).to(self.device).eval()
        parts = []
        for i in range(0,len(texts),32):
            enc = tok(texts[i:i+32],padding=True,truncation=True,max_length=256,return_tensors='pt')
            enc = {k:v.to(self.device) for k,v in enc.items()}
            with torch.inference_mode():
                h = model(**enc).last_hidden_state.float(); m = enc['attention_mask'][...,None]; z = (h*m).sum(1)/m.sum(1)
                parts.append(torch.nn.functional.normalize(z,dim=-1).cpu().numpy())
            if i%1024==0: log(f'[functions] {i}/{len(texts)}')
        result = np.concatenate(parts).astype(np.float32)
        np.save(out/'functions.npy',result)
        dump(out/'identity.json',{'identity':identity,'sha256':digest(out/'functions.npy')})
        del model
        return result
