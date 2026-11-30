"""Materialize biological features from sequence-matched, versioned sources.

Query-side structure and sequence features are allowed; experimental functional
site labels from the query are never passed to prediction. Sites are a separate
interpretation target. Source archives must be acquired by the researcher.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ontologue.io import digest, dump, fasta, log, text
from evolution.alignment import CODE

# Kyte-Doolittle hydropathy, residue charge classes, approximate polarity.
HYDRO = dict(zip('ACDEFGHIKLMNPQRSTVWY',[1.8,2.5,-3.5,-3.5,2.8,-.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-.8,-.7,4.2,-.9,-1.3]))
THREE = dict(zip('ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split(),'ACDEFGHIKLMNPQRSTVWY'))


def structure(path, sequence, chain):
    """Full-length, exact-sequence CA-only PDB parser. Partial/mismatched PDBs
    are rejected; they require an explicitly verified mapping upstream."""
    residues = {}
    with text(path) as f:
        for line in f:
            if line.startswith('ENDMDL'): break
            if not line.startswith('ATOM  ') or line[12:16].strip()!='CA' or line[21]!=chain or line[16] not in (' ','A'): continue
            name=line[17:20]; key=line[22:27]
            if name not in THREE: raise ValueError(f'Unsupported PDB residue {name}')
            if key in residues: raise ValueError('Duplicate PDB CA')
            residues[key]=(THREE[name], [float(line[k:k+8]) for k in (30,38,46)],float(line[60:66]))
    if ''.join(x[0] for x in residues.values()) != sequence:
        raise ValueError('Structure sequence does not match protein exactly')
    coords=np.array([x[1] for x in residues.values()],np.float32)
    confidence=np.array([x[2] for x in residues.values()],np.float32)
    if not np.isfinite(coords).all() or not np.isfinite(confidence).all(): raise ValueError('Nonfinite structural features')
    pairs=np.array(sorted(cKDTree(coords).query_pairs(8.0)),np.int64).reshape(-1,2)
    # Distances are computed exactly on demand from the stored coordinates.
    return coords,pairs,confidence


def distances(coords, i, j):
    return np.linalg.norm(coords[np.asarray(i)]-coords[np.asarray(j)],axis=-1)


def msa_conservation(path, query_id, sequence, references):
    """Aligned FASTA with one query and eligible training reference sequences.
    Exclude query from estimates. Weight each reference cluster equally."""
    aligned={}; key=None
    with text(path) as f:
        for line in f:
            s=line.strip()
            if not s: continue
            if s.startswith('>'):
                key=s[1:].split()[0]
                if key in aligned: raise ValueError('Duplicate MSA identifier')
                aligned[key]=''
            else:
                if key is None: raise ValueError('MSA missing header')
                aligned[key]+=s.upper().replace('.','-')
    q=aligned.pop(query_id)
    if q.replace('-','')!=sequence or len(aligned)<2: raise ValueError('Invalid query MSA or insufficient reference rows')
    groups={}
    for key,s in aligned.items():
        if key not in references or s.replace('-','')!=references[key]['sequence'] or len(s)!=len(q):
            raise ValueError('Ineligible or mismatched MSA reference')
        groups.setdefault(references[key]['group'],[]).append(s)
    if len(groups)<2: raise ValueError('Independent MSA support insufficient')
    positions=np.flatnonzero(np.array(list(q))!='-'); counts=np.zeros((len(sequence),20),np.float64)
    for members in groups.values():
        for s in members:
            aa=np.array([CODE.get(s[i],-1) for i in positions]); valid=aa>=0
            counts[np.flatnonzero(valid),aa[valid]]+=1/len(members)
    mass=counts.sum(1); p=np.divide(counts,mass[:,None],out=np.zeros_like(counts),where=mass[:,None]>0)
    ent=-(p*np.log(np.maximum(p,1e-12))).sum(1)/np.log(20)
    return np.where(mass>0,1-ent,0).astype(np.float32), (mass>0).astype(np.float32)


class BiologicalStore:
    """A manifest is source data, not a claim that sources were downloaded.
    Each row has protein_id, sequence_sha256, and optional structure/MSA
    objects containing path, sha256, source, release and chain/kind.
    Sites require one-based residue indices and explicit provenance. They are
    stored but excluded from all input features. No guessed query labels.
    """
    def __init__(self, manifest, references, required=False):
        self.refs=references; self.required=required; self.rows={}
        self.base=Path(manifest).resolve().parent if manifest else None
        if manifest:
            with open(manifest) as f:
                for line in f:
                    r=json.loads(line); key=r['protein_id']
                    if key in self.rows: raise ValueError('Duplicate biological manifest ID')
                    self.rows[key]=r
        elif required: raise ValueError('Full biology mode requires a real biological manifest')

    def checked_path(self, rec):
        if not all(rec.get(k) for k in ('source','release','sha256','path')):
            raise ValueError('Biological source provenance missing')
        path=(self.base/rec['path']).resolve()
        if digest(path)!=rec['sha256']: raise ValueError(f'Biological file checksum mismatch: {path}')
        return path

    def encode(self, row):
        seq=row['sequence']; x=np.zeros((len(seq),10),np.float32)
        x[:,0]=[HYDRO.get(a,0)/4.5 for a in seq]
        x[:,1]=[int(a in 'KR')-int(a in 'DE') for a in seq]
        x[:,2]=[int(a in 'STNQCY') for a in seq]
        x[:,3]=np.arange(len(seq))/max(1,len(seq)-1)
        r=self.rows.get(row['protein_id'],{}); side={}
        if r and r['sequence_sha256']!=hashlib.sha256(seq.encode()).hexdigest(): raise ValueError('Biological sequence hash mismatch')
        if r.get('structure'):
            rec=r['structure']; coords,edges,conf=structure(self.checked_path(rec),seq,rec['chain'])
            degree=np.bincount(edges.ravel(),minlength=len(seq)); x[:,4]=np.minimum(degree/30,1); x[:,5]=1
            # PDB B-factors are not pLDDT.
            if rec.get('kind')=='alphafold': x[:,6]=np.clip(conf/100,0,1)
            side.update(coordinates=coords,residue_contact_map=edges)
        if r.get('msa'):
            x[:,7],x[:,8]=msa_conservation(self.checked_path(r['msa']),row['protein_id'],seq,self.refs)
            side['residue_conservation_scores']=x[:,7].copy()
        # Local hydrophobicity diagnostic, not a validated signal peptide predictor.
        x[:,9]=np.convolve(np.pad(x[:,0],(4,4),mode='edge'),np.ones(9)/9,mode='valid')
        for key in ('active_site_positions','ligand_binding_residues'):
            if key in r:
                for site in r[key]:
                    i=int(site['position'])
                    if not 1<=i<=len(seq) or site['residue']!=seq[i-1] or not all(site.get(k) for k in ('source','release','reference')): raise ValueError('Invalid site provenance or residue mapping')
                side[key]=r[key]
        return x,side
