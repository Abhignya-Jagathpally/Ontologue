"""Synthetic software stress test; never a biological benchmark."""
from pathlib import Path
import json
import random


def generate(root):
    root=Path(root); rng=random.Random(19); alphabet='ACDEFGHIKLMNPQRSTVWY'
    seqs=set(); rows=[]; manifest={}; regimes={}
    families=[''.join(rng.choices(alphabet,k=96)) for _ in range(48)]
    def mutate(s,fraction):
        s=list(s)
        for j in rng.sample(range(len(s)),round(len(s)*fraction)):
            s[j]=rng.choice(alphabet.replace(s[j],''))
        return ''.join(s)
    def add(cohort,group,s,mf,bp,cc,regime):
        s=s[:8]+('KKKKKKKK' if mf==0 else 'EEEEEEEE')+s[16:40]+('CCCCCC' if bp==0 else 'WWWWWW')+s[46:70]+('LLLLLL' if cc==0 else 'RRRRRR')+s[76:]
        if s in seqs:
            raise ValueError('Duplicate fixture sequence')
        seqs.add(s); key=f'SYN{len(rows):05d}'
        rows.append({'protein_id':key,'sequence':s,'go_ids':[f'GO:990000{2+mf}',f'GO:990001{2+bp}',f'GO:990002{2+cc}']})
        manifest[key]={'cohort':cohort,'group':group}; regimes[key]=regime
    for i,s in enumerate(families):
        for j in range(5):
            add('train',f'train-{i}',mutate(s,.04+j*.015),i%2,(i//2)%2,(i//4)%2,'reference')
    for cohort in ('early','route','calibrate','audit'):
        for i,s in enumerate(families):
            mf,bp,cc=i%2,(i//2)%2,(i//4)%2
            add(cohort,f'{cohort}-{i}',mutate(s,.12),mf,bp,cc,'conserved_close')
            add(cohort,f'{cohort}-{i}',mutate(s,.12),1-mf,bp,cc,'divergent_homolog')
            add(cohort,f'{cohort}-{i}',mutate(s,.62),1-mf,1-bp,cc,'remote')
            add(cohort,f'{cohort}-novel-{i}',''.join(rng.choices(alphabet,k=96)),rng.randrange(2),rng.randrange(2),rng.randrange(2),'random_background')
    (root/'proteins.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (root/'fixture_splits.json').write_text(json.dumps(manifest,indent=2))
    (root/'fixture_regimes.json').write_text(json.dumps(regimes,indent=2))


if __name__=='__main__':
    generate(Path(__file__).parent)
