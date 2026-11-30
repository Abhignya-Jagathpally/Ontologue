"""Strict input readers and immutable manifests."""
import csv, gzip, hashlib, json, math, re
from pathlib import Path
from datetime import date
from collections import defaultdict, Counter

EXPERIMENTAL = {'EXP','IDA','IPI','IMP','IGI','IEP','HTP','HDA','HMP','HGI','HEP'}
ROOTS = {'GO:0003674','GO:0008150','GO:0005575'}

def log(msg): print(msg, flush=True)
def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(2**20), b''): h.update(block)
    return h.hexdigest()
def dump(path, obj): Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')
def text(path): return gzip.open(path,'rt') if str(path).endswith('.gz') else open(path)
def day(s): return date.fromisoformat(s)
def accession(s):
    s=s.split()[0]; p=s.split('|')
    return p[1] if len(p)>=3 and p[0] in {'sp','tr'} else s

def fasta(path):
    rows={}; key=None; seq=[]
    def add():
        if key is None: return
        s=''.join(seq).upper()
        if key in rows or not s or not re.fullmatch('[A-Z]+',s): raise ValueError(f'Invalid/duplicate FASTA record: {key}')
        rows[key]=s
    with text(path) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            if line.startswith('>'):
                add(); key=accession(line[1:]); seq=[]
            else:
                if key is None: raise ValueError('Missing FASTA header')
                seq.append(line)
        add()
    return rows

def write_fasta(path, records):
    with open(path,'w') as f:
        for k,s in sorted(records.items()): f.write(f'>{k}\n{s}\n')

def table(path, fields):
    with text(path) as f:
        for i,line in enumerate(f,1):
            if not line.endswith('\n'): raise ValueError(f'{path}:{i}: missing terminal newline')
            if not line.strip() or line.startswith('#'): continue
            p=line.rstrip('\r\n').split('\t')
            if len(p)!=fields: raise ValueError(f'{path}:{i}: expected {fields} columns')
            yield p

def predictions(path, allowed):
    out=defaultdict(dict); n=0
    for p,t,s in table(path,3):
        v=float(s)
        if p not in allowed or not re.fullmatch(r'GO:\d{7}',t) or not math.isfinite(v) or not 0<=v<=1: raise ValueError(f'Invalid prediction {p} {t} {s}')
        if t in out[p]: raise ValueError(f'Duplicate prediction {p} {t}')
        out[p][t]=v; n+=1
    return dict(out), {'rows':n,'proteins_with_scores':len(out),'sha256':digest(path)}

def gaf(path, allowed, cutoff, start=None, experimental=True, ontology=None):
    """Direct, context-free UniProtKB GAF states; conflicts discarded later."""
    labels=defaultdict(lambda: defaultdict(set)); stats=Counter()
    with text(path) as f:
        for i,line in enumerate(f,1):
            if line.startswith('!'): continue
            p=line.rstrip('\r\n').split('\t')
            if len(p)!=17: raise ValueError(f'{path}:{i}: invalid GAF 17-column row')
            if p[0]!='UniProtKB' or p[1] not in allowed: continue
            stats['accession_matched']+=1
            if p[16] or p[15] or p[11]!='protein': stats['context_or_isoform_or_type_excluded']+=1; continue
            d=date(int(p[13][:4]),int(p[13][4:6]),int(p[13][6:8]))
            if d>cutoff or (start and d<=start): continue
            if experimental and p[6] not in EXPERIMENTAL: continue
            term=p[4]
            if ontology is not None: term=ontology.alias.get(term,term)
            if term in ROOTS or (ontology is not None and term not in ontology.parents): continue
            quals=set(p[3].split('|')); rel='|'.join(sorted(quals-{'NOT',''}))
            if not rel: stats['missing_relation']+=1; continue
            if not p[5]: raise ValueError(f'{path}:{i}: missing reference')
            y=int('NOT' not in quals)
            labels[p[1]][(term,rel)].add((y,p[5],p[6],d.isoformat()))
            stats['eligible_rows']+=1
    return labels,dict(stats)

class Ontology:
    def __init__(self,path):
        self.parents={}; self.aspect={}; self.alias={}; block=None
        def commit(b):
            if not b or 'id' not in b or b.get('is_obsolete')==['true'] or 'namespace' not in b: return
            t=b['id'][0]; self.aspect[t]=b['namespace'][0]
            self.parents[t]=set(v.split()[0] for v in b.get('is_a',[]))|set(v.split()[1] for v in b.get('relationship',[]) if v.startswith('part_of '))
            for a in b.get('alt_id',[]): self.alias[a]=t
        with text(path) as f:
            for line in f:
                line=line.strip()
                if line.startswith('['): commit(block); block=defaultdict(list) if line=='[Term]' else None
                elif block is not None and ': ' in line:
                    k,v=line.split(': ',1); block[k].append(v)
        commit(block)
        for t in self.parents: self.parents[t]={p for p in self.parents[t] if p in self.aspect and self.aspect[p]==self.aspect[t]}
        self.memo={}
    def ancestors(self,t,active=None):
        if t in self.memo: return self.memo[t]
        active=set() if active is None else active
        if t in active: raise ValueError('Ontology cycle')
        active.add(t); a={t}
        for p in self.parents[t]: a|=self.ancestors(p,active)
        active.remove(t); self.memo[t]=a; return a
    def close(self,scores):
        out={}
        for t,v in scores.items():
            t=self.alias.get(t,t)
            if t not in self.parents: raise ValueError(f'Unknown GO term {t}')
            for a in self.ancestors(t)-ROOTS: out[a]=max(out.get(a,0),v)
        return out
