import hashlib
import random
import sys
from pathlib import Path
import yaml
from ontologue.data import write_rows,seqhash
from ontologue.io import digest


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    roots={'molecular_function':'GO:0003674','biological_process':'GO:0008150','cellular_component':'GO:0005575'}
    terms=[]; obo=['format-version: 1.2\n']
    for i,(a,root) in enumerate(roots.items()):
        obo.append(f'[Term]\nid: {root}\nname: {a}\nnamespace: {a}\n')
        for j in range(2):
            t=f'GO:{9000000+i*10+j:07d}'; terms.append(t)
            obo.append(f'[Term]\nid: {t}\nname: fixture term {i}-{j}\nnamespace: {a}\nis_a: {root}\n')
    (out/'go.obo').write_text('\n'.join(obo)); (out/'ia.tsv').write_text(''.join(f'{t}\t1.0\n' for t in terms))
    rng=random.Random(11); rows=[]; parts=[]; groups=[]; side={k:[] for k in ('structure','conservation','sites')}
    for i in range(72):
        p=f'P{i:03d}'; s=''.join(rng.choices('ACDEFGHIKLMNPQRSTVWY',k=24+i%8)); y=[terms[j*2+i%2] for j in range(3)]
        rows.append({'protein_id':p,'sequence':s,'length':len(s),'go_ids':y,'organism':'fixture'}); g=f'g{i//2}'; part='train' if i<48 else 'validation' if i<60 else 'audit'; parts.append(f'{p}\t{g}\t{part}\n'); groups.append(f'{p}\t{g}\n')
        payloads={'structure':{'residue_distance_matrix':[[1,7,4.0],[2,10,12.0]],'residue_contact_map':[[1,7]]},'conservation':{'residue_conservation_scores':[0.8 if j%3==0 else None for j in range(len(s))]},'sites':{'active_site_positions':[4],'ligand_binding_residues':[7]}}
        for k,v in payloads.items(): side[k].append({'protein_id':p,'sequence_sha256':seqhash(s),'reference':f'fixture:{p}','payload':v})
    write_rows(out/'base.jsonl',rows); write_rows(out/'test.jsonl',[{**rows[0],'protein_id':'T001'}, {'protein_id':'T002','sequence':'ACDEFGHIK','length':9,'go_ids':[terms[0]]}]);(out/'groups.tsv').write_text(''.join(groups));(out/'partitions.tsv').write_text(''.join(parts))
    hits=''.join(f'P{i:03d}\tP{i%10:03d}\t55\t100\n' for i in range(48,60));(out/'hits.tsv').write_text(hits)
    (out/'audit_hits.tsv').write_text(''.join(f'P{i:03d}\tP{i%10:03d}\t55\t100\n' for i in range(60,72)))
    cfg=yaml.safe_load(Path('configs/research.yaml').read_text()); d=cfg['data'];d.update(mode='fixture',ontology=str(out/'go.obo'),ontology_sha256=digest(out/'go.obo'),base={'path':str(out/'base.jsonl')},historical_test={'path':str(out/'test.jsonl')},groups=str(out/'groups.tsv'),partitions=str(out/'partitions.tsv'),minimum_evidence_train={k:1 for k in side})
    for k,v in side.items():
        p=out/f'{k}.jsonl';write_rows(p,v);d['evidence'][k]={'path':str(p),'source':'synthetic software fixture','release':'2023-01-01','sha256':digest(p)}
    pilot=cfg['pilot'];pilot.update(mode='fixture',device='cpu',threads=1,seeds=[17],max_rows={'train':48,'validation':12,'audit':12},epochs=2,token_budget=256,max_batch=8,term_chunk=4,width=16,ia=str(out/'ia.tsv'),fixture_hits=str(out/'hits.tsv'),fixture_audit_hits=str(out/'audit_hits.tsv'),log_every=10)
    for e in pilot['experiments']: e['encoder']={'kind':'fixture'}
    # A fixture has no real PEFT path. Remove the duplicate frozen/LoRA comparison and use honest names.
    pilot['experiments']=pilot['experiments'][1:]
    for e in pilot['experiments']: e['name']=e['name'].replace('lora','fixture')
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))

if __name__=='__main__': main(Path(sys.argv[1]).resolve())
