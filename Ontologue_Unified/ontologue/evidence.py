"""Convert already mapped, archived biological evidence into joinable sidecars."""
import math
from collections import Counter
from pathlib import Path
import numpy as np
from .data import seqhash
from .io import fasta


def msa_conservation(query, aligned_query, aligned_homologs, minimum=3):
    if aligned_query.replace('-','') != query or any(len(s)!=len(aligned_query) for s in aligned_homologs):
        raise ValueError('MSA does not match canonical query coordinates')
    output=[]
    for i,a in enumerate(aligned_query):
        if a=='-': continue
        counts=Counter(s[i] for s in aligned_homologs if s[i] in 'ACDEFGHIKLMNPQRSTVWY')
        n=sum(counts.values())
        if n<minimum: output.append(None); continue
        entropy=-sum((c/n)*math.log(c/n) for c in counts.values())
        output.append(float(max(0,1-entropy/math.log(20))))
    return output


def sparse_distances(sequence, coordinate_sequence, coordinates, max_pairs=2048, seed=17):
    """CA coordinates already mapped to canonical residues; NaN = unresolved position."""
    if sequence!=coordinate_sequence: raise ValueError('Structure/sequence mismatch')
    xyz=np.asarray(coordinates,float)
    if xyz.shape!=(len(sequence),3): raise ValueError('Coordinate count mismatch')
    good=np.flatnonzero(np.isfinite(xyz).all(1)); rng=np.random.default_rng(seed)
    pairs=set(); total=len(good)*(len(good)-1)//2
    if total<=max_pairs:
        pairs={(int(i),int(j)) for n,i in enumerate(good) for j in good[n+1:]}
    else:
        while len(pairs)<max_pairs:
            pair=rng.choice(good,size=2,replace=False); i,j=sorted(map(int,pair)); pairs.add((i,j))
    observed=[[i+1,j+1,float(np.linalg.norm(xyz[i]-xyz[j]))] for i,j in sorted(pairs)]
    return {'residue_distance_matrix':observed,'residue_contact_map':[[i,j] for i,j,d in observed if d<8.]}
