"""Use actual DIAMOND tracebacks to measure reference-site correspondence."""
import json, math, re, csv
from pathlib import Path
from collections import Counter, defaultdict
from .io import *

FIELDS='qseqid sseqid pident qlen slen qstart qend sstart send bitscore evalue btop'.split()
GLOBAL=['identity','qcov','scov','log_bits','log_evalue','length_ratio']
LOCAL=['site_count','site_coverage','site_identity','site_gap_fraction','site_window_identity','window_control_identity']

def traceback(q,s,qs,qe,ss,se,btop):
    """Map 1-based reference positions to query positions (None = aligned deletion)."""
    i,j=qs-1,ss-1; mapping={}; tokens=re.findall(r'\d+|[A-Z*\-]{2}',btop)
    if ''.join(tokens)!=btop: raise ValueError(f'Invalid BTOP {btop}')
    for tok in tokens:
        if tok.isdigit():
            for _ in range(int(tok)):
                if i>=len(q) or j>=len(s) or q[i]!=s[j]: raise ValueError('BTOP match disagrees with FASTA')
                mapping[j+1]=i+1; i+=1; j+=1
        else:
            a,b=tok
            if a=='-' and b=='-': raise ValueError('Double gap')
            if a!='-' and (i>=len(q) or q[i]!=a): raise ValueError('BTOP query mismatch')
            if b!='-' and (j>=len(s) or s[j]!=b): raise ValueError('BTOP subject mismatch')
            if b!='-': mapping[j+1]=i+1 if a!='-' else None; j+=1
            if a!='-': i+=1
    if (i,j)!=(qe,se): raise ValueError('BTOP coordinate mismatch')
    return mapping

def site_features(q,s,mapping,positions):
    n=len(positions)
    if not n: return [0,0,0,0,0,0]
    covered=[i for i in positions if i in mapping]; aligned=[i for i in covered if mapping[i] is not None]
    def identity(indices):
        valid=[i for i in indices if i in mapping]
        return sum(mapping[i] is not None and q[mapping[i]-1]==s[i-1] for i in valid)/max(1,len(valid))
    windows={j for i in positions for j in range(max(1,i-3),min(len(s),i+3)+1)}
    control=set(mapping)-windows
    return [n,len(covered)/n,identity(covered),(len(covered)-len(aligned))/n,identity(windows),identity(control)]

def panel(cfg,prep,hits,out,baseline=None):
    prep=Path(prep); out=Path(out); out.mkdir(parents=True,exist_ok=False)
    lock=json.loads((prep/'manifest.json').read_text())
    for f,h in lock['outputs'].items():
        if digest(prep/f)!=h: raise ValueError(f'Changed prepared input {f}')
    queries=fasta(prep/'query.fasta'); refs=fasta(prep/'reference.fasta')
    states=json.loads((prep/'states.json').read_text()); labels=json.loads((prep/'references.json').read_text()); fam=json.loads((prep/'families.json').read_text())
    scores,bs=predictions(baseline,set(queries)) if baseline else ({},None)
    sites=defaultdict(set); skip=Counter(); start=day(lock['configuration']['cutoff'])
    if cfg.get('sites'):
        if day(cfg['site_release'])>start: raise ValueError('Site source postdates cutoff')
        for p,t,r,pos,aa,d,source in table(cfg['sites'],7):
            if p not in refs: continue
            if day(d)>start: skip['future_site']+=1; continue
            pos=int(pos)
            if not source or not 1<=pos<=len(refs[p]) or refs[p][pos-1]!=aa: raise ValueError(f'Invalid site {p}:{pos}')
            sites[p,t+'|'+r].add(pos)
    best={}
    log(f'[panel] {len(queries):,} queries; {len(refs):,} references; {len(sites):,} term-specific site sets')
    for p,h,pid,ql,sl,qs,qe,ss,se,bit,ev,bt in table(hits,12):
        if p not in queries or h not in refs: raise ValueError(f'Unknown hit {p} {h}')
        if fam[p]!=fam[h]: skip['cross_family_hit']+=1; continue
        common=set(states[p])&set(labels[h])
        if not common: continue
        q,s=queries[p],refs[h]; pid,bit,ev=map(float,(pid,bit,ev)); ql,sl,qs,qe,ss,se=map(int,(ql,sl,qs,qe,ss,se))
        if (ql,sl)!=(len(q),len(s)) or not all(math.isfinite(x) for x in (pid,bit,ev)) or not 0<=pid<=100 or ev<0 or bit<0 or not (1<=qs<=qe<=ql and 1<=ss<=se<=sl): raise ValueError('Invalid alignment fields')
        mapping=traceback(q,s,qs,qe,ss,se,bt)
        for key in common:
            # Choose highest bit-score independent of label and site availability.
            r=(p,key); prev=best.get(r)
            if prev and (bit,-ev,h)<=(prev['log_raw_bits'],-prev['evalue'],prev['reference']): continue
            # Avoid shared publication provenance between target and reference evidence.
            if {x[1] for x in states[p][key]}&{x[1] for x in labels[h][key]}: skip['shared_reference']+=1; continue
            t,rel=key.split('|',1); y=states[p][key][0][0]
            g=[pid/100,(qe-qs+1)/ql,(se-ss+1)/sl,math.log1p(bit),-math.log10(max(ev,1e-300)),min(ql,sl)/max(ql,sl)]
            local=site_features(q,s,mapping,sites[h,key]); score=scores.get(p,{}).get(t,0)
            best[r]={'query':p,'reference':h,'term':t,'relation':rel,'family':fam[p],'label':y,'baseline':score,'baseline_present':int(t in scores.get(p,{})),'log_raw_bits':bit,'evalue':ev,**dict(zip(GLOBAL+LOCAL,g+local))}
    # A GO predictor emits term rather than relation scores: discard ambiguous query-term relation duplicates.
    n=Counter((r['query'],r['term']) for r in best.values()); rows=[r for r in best.values() if n[r['query'],r['term']]==1]
    columns=['query','reference','term','relation','family','label','baseline','baseline_present','log_raw_bits','evalue']+GLOBAL+LOCAL
    with open(out/'panel.tsv','w') as f:
        w=csv.DictWriter(f,fieldnames=columns,delimiter='\t',lineterminator='\n'); w.writeheader(); w.writerows(sorted(rows,key=lambda r:(r['query'],r['term'])))
    report={'pairs':len(rows),'label_counts':dict(Counter(str(r['label']) for r in rows)),'families':len({r['family'] for r in rows}),'site_covered_rows':sum(r['site_coverage']>0 for r in rows),'skipped':dict(skip),'baseline':bs,'baseline_supplied':bool(baseline),'note':'Selected direct observed states and a pre-cutoff positive reference; not representative of all proteins or true ancestral events.'}
    dump(out/'coverage.json',report)
    dump(out/'manifest.json',{'prepared_manifest_sha256':digest(prep/'manifest.json'),'hits_sha256':digest(hits),'site_sha256':digest(cfg['sites']) if cfg.get('sites') else None,'baseline':bs,'panel_sha256':digest(out/'panel.tsv')})
    log(f'[panel] {report}')
