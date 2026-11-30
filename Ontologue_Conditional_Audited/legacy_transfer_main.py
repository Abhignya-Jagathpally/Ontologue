#!/usr/bin/env python3
"""One entry point for the validated anchor and the conditional-transfer study."""
import argparse
import os
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',default=str(ROOT/'configs/transfer.yaml')); p.add_argument('--mode',choices=['check','run','test'],default='run'); p.add_argument('--out'); p.add_argument('--device'); p.add_argument('--pilot',action='store_true',help='500 validation clusters; diagnostic only'); args=p.parse_args()
    if args.mode=='test':
        import unittest
        suite=unittest.defaultTestLoader.discover(str(ROOT/'tests')); result=unittest.TextTestRunner(verbosity=2).run(suite); raise SystemExit(not result.wasSuccessful())
    raw=yaml.safe_load(os.path.expandvars(Path(args.config).read_text()))
    if args.pilot:
        raw['max_development_groups']=500
        raw['output']=str(raw['output'])+'-pilot'
    if args.out: raw['output']=args.out
    if args.device: raw['device']=args.device
    if any('${' in str(raw[k]) for k in ('reference_run','output')): p.error('Set ONTOLOGUE_REFERENCE_RUN and ONTOLOGUE_WORK')
    sys.path[:0]=[str(ROOT/'anchor'/'engine'),str(ROOT/'anchor')]
    from evolution.pipeline import Study
    study=Study(raw)
    if args.mode=='check': study.check()
    else: study.run()

if __name__=='__main__': main()
