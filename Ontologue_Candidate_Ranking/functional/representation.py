from pathlib import Path
import hashlib
import json
import numpy as np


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

