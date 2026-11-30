#!/usr/bin/env python3
"""Ontologue: one reproducible research entry point, historical and contemporary tracks."""
import argparse
from pathlib import Path
import sys
from historical_main import config

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/research.yaml'))
    p.add_argument('--mode',choices=['run','check','historical'],default='run')
    p.add_argument('--out'); p.add_argument('--device'); p.add_argument('--resume',action='store_true')
    a,rest=p.parse_known_args()
    if a.mode=='historical':
        from historical_main import main as old
        sys.argv=[sys.argv[0],*rest]
        if a.out: sys.argv+=['--out',a.out]
        if a.device: sys.argv+=['--device',a.device]
        if a.config!=str(ROOT/'configs/research.yaml'): sys.argv+=['--config',a.config]
        return old()
    if rest: p.error(f'Unknown arguments: {rest}')
    c=config(a.config)
    if a.out: c['output']=str(Path(a.out).resolve())
    if a.device: c['device']=a.device
    sys.path.insert(0,str(ROOT/'engine'))
    from contemporary.pipeline import Study
    s=Study(c)
    if a.mode=='check': return s.check()
    s.run(a.resume)

if __name__=='__main__': main()
