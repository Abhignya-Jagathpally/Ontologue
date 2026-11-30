import argparse
from pathlib import Path
import yaml


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',default='configs/full.yaml'); p.add_argument('--out',required=True)
    p.add_argument('--pilot',type=int); p.add_argument('--remote',action='store_true')
    p.add_argument('--mean',action='store_true'); p.add_argument('--no-graph',action='store_true')
    p.add_argument('--no-masked-view',action='store_true'); p.add_argument('--protein-gate',action='store_true')
    p.add_argument('--no-protection',action='store_true'); p.add_argument('--seed',type=int)
    p.add_argument('--shared-cache')
    args=p.parse_args(); cfg=yaml.safe_load(Path(args.base).read_text())
    if args.pilot:
        if args.pilot<10000 or cfg['mode']=='fixture':
            raise ValueError('Real pilot requires at least 10,000 records')
        cfg['mode']='pilot'; cfg['data']['pilot_rows']=args.pilot; cfg['data']['min_rows']=args.pilot
    if args.remote:
        cfg['split']['identity']=.3
    if args.mean:
        cfg['model']['pool']='mean'
    if args.no_graph:
        cfg['model']['graph']=False
    if args.no_masked_view:
        cfg['router']['masked_weight']=0.
    if args.protein_gate:
        cfg['router']['granularity']='protein_aspect'
    if args.no_protection:
        cfg['router']['protect_enabled']=False
    if args.seed is not None:
        cfg['seed']=args.seed
        if cfg['split']['method']!='fixture':
            cfg['split']['seed']=args.seed
    if args.shared_cache:
        cfg['cache']['shared_root']=args.shared_cache
    out=Path(args.out)
    with out.open('x') as stream:
        yaml.safe_dump(cfg,stream,sort_keys=False)
    print(f'[config] wrote {out}; mode={cfg["mode"]}',flush=True)


if __name__=='__main__':
    main()
