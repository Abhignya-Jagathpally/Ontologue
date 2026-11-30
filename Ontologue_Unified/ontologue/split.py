"""Cluster-based development split with a separate cross-partition search."""
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from .data import BaseTable, write_rows
from .io import Ontology, write_fasta, log, dump, table, digest


class _UnionFind:
    def __init__(self, nodes):
        self.parent={n:n for n in nodes}

    def root(self,g):
        while self.parent[g]!=g:
            self.parent[g]=self.parent[self.parent[g]]; g=self.parent[g]
        return g

    def unite(self,a,b):
        ra,rb=self.root(a),self.root(b)
        if ra!=rb: self.parent[rb]=ra


class ClusterSplit:
    def __init__(self,cfg): self.cfg=cfg

    def _write_split(self, out, rows, groups, part, options):
        members=defaultdict(list)
        for p,g in groups.items(): members[g].append(p)
        counts=Counter(part[g] for g in members for _ in members[g])
        if any(not counts[k] for k in ('train','validation','audit')):
            raise ValueError('Empty clustered partition')
        with open(out/'groups.tsv','w') as f,open(out/'partitions.tsv','w') as q:
            for p,g in sorted(groups.items()):
                f.write(f'{p}\t{g}\n'); q.write(f'{p}\t{g}\t{part[g]}\n')
        for k in ('train','validation','audit'):
            write_fasta(out/f'{k}.fasta',{p:rows[p]['sequence'] for p,g in groups.items() if part[g]==k})
        report={'counts':dict(counts),'clusters':len(members),'identity_threshold':float(options[1]),'coverage_threshold':float(options[3]),'verification':{},'claim':'Heuristic search; not exact all-pairs proof.'}
        hit_pairs=[]
        for a,b in [('validation','train'),('audit','train'),('audit','validation')]:
            dest=out/f'{a}-{b}.tsv'
            tmp=out/f'tmp-{a}-{b}'
            if tmp.exists(): subprocess.run(['rm','-rf',str(tmp)],check=True)
            cmd=['mmseqs','easy-search',str(out/f'{a}.fasta'),str(out/f'{b}.fasta'),str(dest),str(tmp),*options,'-s','7.5','--max-seqs','1000','--format-output','query,target,pident,qcov,tcov']
            log('[split audit] '+' '.join(cmd)); subprocess.run(cmd,check=True)
            pairs=list(table(dest,5)); report['verification'][f'{a}-{b}']=len(pairs)
            hit_pairs.extend((q,t) for q,t,*_ in pairs)
        return report, hit_pairs, members

    def execute(self,out):
        c=self.cfg; out.mkdir(parents=True,exist_ok=False)
        rows=BaseTable(Ontology(c['ontology'])).load(c['base'],'base')
        write_fasta(out/'base.fasta',{p:r['sequence'] for p,r in rows.items()})
        s=c['split']; prefix=out/'clusters'; temp=out/'tmp'
        # Raise --max-seqs so clustering sees the same neighbor budget as the
        # audit easy-search (MMseqs defaults to 20 during easy-cluster).
        options=['--min-seq-id',str(s['identity']),'-c',str(s['coverage']),'--cov-mode','0','--threads',str(s['threads'])]
        cmd=['mmseqs','easy-cluster',str(out/'base.fasta'),str(prefix),str(temp),*options,'--max-seqs','1000','--cluster-mode','1']
        if s.get('single_step'): cmd+=['--single-step-clustering','1']
        log('[cluster] '+' '.join(cmd)); subprocess.run(cmd,check=True)
        groups={}
        for rep,p in table(str(prefix)+'_cluster.tsv',2):
            if p in groups: raise ValueError(f'Duplicate MMseqs assignment {p}')
            groups[p]=rep
        if set(groups)!=set(rows): raise ValueError('MMseqs did not cover every accession')
        uf=_UnionFind(set(groups.values()))
        # Merge clusters sharing exact sequences before selecting partitions.
        first={}
        for p,row in rows.items():
            g=groups[p]; h=row['sequence_sha256']
            if h in first: uf.unite(first[h],g)
            else: first[h]=g
        groups={p:uf.root(g) for p,g in groups.items()}
        members=defaultdict(list)
        for p,g in groups.items(): members[g].append(p)
        order=sorted(members); random.Random(s['seed']).shuffle(order)
        n=len(rows); target={'validation':n*s['validation_fraction'],'audit':n*s['audit_fraction']}
        counts=defaultdict(int); part={}
        for g in order:
            k=next((k for k,v in target.items() if counts[k]<v),'train')
            counts[k]+=len(members[g]); part[g]=k
        if any(not counts[k] for k in ('train','validation','audit')): raise ValueError('Empty clustered partition')

        max_repairs=int(s.get('max_repairs',32))
        for attempt in range(max_repairs+1):
            report, hit_pairs, members = self._write_split(out, rows, groups, part, options)
            report['repair_attempt']=attempt
            dump(out/'split_report.json',report); log(f'[split] {report}')
            if not hit_pairs:
                dump(out/'split_lock.json',{k:digest(out/k) for k in ('groups.tsv','partitions.tsv','base.fasta','split_report.json')})
                return report
            if attempt==max_repairs:
                raise RuntimeError('Cross-partition homologues detected. Repair clusters before preparing data.')
            # Merge clusters linked by audit hits, then reassign each merged
            # cluster to a single existing partition (majority vote, train tie-break).
            # Do not reshuffle: reshuffling creates new cross-partition boundaries.
            before=len(members)
            uf=_UnionFind(set(groups.values()))
            for q,t in hit_pairs:
                uf.unite(groups[q],groups[t])
            new_groups={p:uf.root(g) for p,g in groups.items()}
            first={}
            uf=_UnionFind(set(new_groups.values()))
            for p,row in rows.items():
                g=new_groups[p]; h=row['sequence_sha256']
                if h in first: uf.unite(first[h],g)
                else: first[h]=g
            new_groups={p:uf.root(g) for p,g in new_groups.items()}
            new_members=defaultdict(list)
            for p,g in new_groups.items(): new_members[g].append(p)
            new_part={}
            for g,ps in new_members.items():
                votes=Counter(part[groups[p]] for p in ps)
                # Prefer the partition that already holds the most members; train wins ties
                # so validation/audit stay smaller and do not absorb large train families.
                preferred=sorted(votes.items(), key=lambda kv: (kv[1], kv[0]=='train'), reverse=True)[0][0]
                new_part[g]=preferred
            after=len(new_members)
            log(f'[split repair] attempt={attempt+1} merged clusters {before}->{after} via {len(hit_pairs)} hits')
            groups, part = new_groups, new_part
