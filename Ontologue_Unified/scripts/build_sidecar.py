"""Convert explicitly sequence-mapped input JSONL to a verified join sidecar."""
import argparse
from pathlib import Path
from ontologue.data import jsonlines, write_rows, seqhash, EvidenceJoin
from ontologue.evidence import msa_conservation, sparse_distances
from ontologue.io import digest, dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('channel', choices=['structure', 'conservation', 'sites'])
    parser.add_argument('source'); parser.add_argument('output')
    parser.add_argument('--release', required=True); parser.add_argument('--source-name', required=True)
    parser.add_argument('--max-pairs', type=int, default=2048)
    a = parser.parse_args(); seen = set(); n = 0
    def rows():
        nonlocal n
        for r in jsonlines(a.source):
            p = r['protein_id']; seq = r['sequence']
            if p in seen or not r['reference']: raise ValueError('Duplicate accession or missing reference')
            seen.add(p)
            if a.channel == 'structure':
                payload = sparse_distances(seq, r['coordinate_sequence'], r['coordinates'], a.max_pairs)
            elif a.channel == 'conservation':
                payload = {'residue_conservation_scores': msa_conservation(seq, r['aligned_query'], r['aligned_homologs'])}
            else:
                if r['coordinate_sequence'] != seq: raise ValueError('Site sequence mismatch')
                payload = {k:r[k] for k in ('active_site_positions','ligand_binding_residues')}
            EvidenceJoin(a.release, True).validate(a.channel,payload,len(seq)); n += 1
            if n % 1000 == 0: print(f'[sidecar] processed={n}', flush=True)
            yield {'protein_id':p,'sequence_sha256':seqhash(seq),'reference':r['reference'],'payload':payload}
    if Path(a.output).exists(): raise FileExistsError(a.output)
    print(f'[sidecar] input={a.source} channel={a.channel}', flush=True)
    write_rows(a.output, rows())
    dump(a.output+'.manifest.json', {'source':a.source_name,'release':a.release,'rows':n,'input_sha256':digest(a.source),'sha256':digest(a.output),'warning':'Source mapping and historical availability must be independently verified.'})
    print(f'[sidecar] output={a.output} rows={n} sha256={digest(a.output)}', flush=True)


if __name__ == '__main__': main()
