#!/usr/bin/env python3
"""One root entry point for conditional functional evidence research."""
import argparse
import os
from pathlib import Path
import sys
import yaml

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(ROOT/'configs/conditional.yaml'))
    parser.add_argument('--mode',choices=['test','check','run','predict','benchmark','temporal','report'],default='run')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--sequence-only',action='store_true',help='Explicitly narrower study, not full biological completion')
    parser.add_argument('--biological-manifest')
    parser.add_argument('--out')
    parser.add_argument('--run')
    parser.add_argument('--registry')
    parser.add_argument('--fasta')
    parser.add_argument('--reverse-go',nargs='+')
    parser.add_argument('--device')
    args=parser.parse_args()
    sys.path[:0]=[str(ROOT/'anchor'/'engine'),str(ROOT/'anchor')]
    if args.mode=='test':
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(ROOT/'tests')))
        return int(not result.wasSuccessful())
    if args.mode=='temporal':
        if not args.registry or not args.out: parser.error('temporal requires --registry --out')
        from conditional.temporal import TemporalCohort
        TemporalCohort(args.registry,args.out).build()
        return 0
    if args.mode=='report':
        if not args.out: parser.error('report requires --out; --run optionally adds a completed conditional experiment')
        from conditional.report import FrozenReport
        FrozenReport(ROOT,args.out).build(args.run)
        return 0
    if args.mode=='predict':
        if not all((args.run,args.fasta,args.out)): parser.error('predict requires --run --fasta --out')
        from conditional.inference import Inference
        Inference(args.run,args.out,args.device,args.biological_manifest).run_queries(args.fasta,args.reverse_go)
        return 0
    cfg=yaml.safe_load(os.path.expandvars(Path(args.config).read_text()))
    if args.sequence_only: cfg['biology_mode']='sequence-only'; cfg['biological_manifest']=None; cfg['site_experiment']=False
    if args.biological_manifest: cfg['biological_manifest']=str(Path(args.biological_manifest).resolve())
    if args.pilot:
        cfg.update(max_development_groups=500,epochs=2,seeds=[cfg['seed']]); cfg['output']+='-pilot'
    if args.out: cfg['output']=args.out
    if args.device: cfg['device']=args.device
    if '${' in str(cfg): parser.error('Set ONTOLOGUE_REFERENCE_RUN, ONTOLOGUE_WORK and ONTOLOGUE_TEXT_REVISION')
    if args.mode=='benchmark':
        if not args.registry or not args.out: parser.error('benchmark requires --registry --out')
        from conditional.benchmark import Benchmark
        Benchmark(cfg,args.registry,args.out).run()
        return 0
    from conditional.pipeline import Study
    study=Study(cfg)
    if args.mode=='check': study.check()
    else: study.run()
    return 0

if __name__=='__main__': raise SystemExit(main())
