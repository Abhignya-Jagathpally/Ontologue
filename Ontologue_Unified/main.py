import argparse
import json
from pathlib import Path
import yaml
from ontologue.data import DataPipeline
from ontologue.registry import Registry
from ontologue.io import log


def main():
    p=argparse.ArgumentParser(description='Ontologue: cumulative protein function research')
    p.add_argument('--config',required=True); p.add_argument('--stage',required=True,choices=['registry','cluster','prepare','pilot','confirm','native','goalpha-plan','matched-audit','evo-prepare','evo-panel','evo-evaluate']); p.add_argument('--out',required=True); p.add_argument('--prepared'); p.add_argument('--hits'); p.add_argument('--baseline'); p.add_argument('--fetch',action='store_true'); p.add_argument('--method'); p.add_argument('--pilot-dir')
    a=p.parse_args(); cfg=yaml.safe_load(Path(a.config).read_text()); out=Path(a.out).resolve()
    log(f'[start] {a.stage} configuration={a.config} output={out}')
    if a.stage=='registry': Registry(cfg['registry']).recover(out,a.fetch)
    elif a.stage=='cluster':
        from ontologue.split import ClusterSplit
        ClusterSplit(cfg['data']).execute(out)
    elif a.stage=='prepare': DataPipeline(cfg['data']).execute(out)
    elif a.stage=='pilot':
        if not a.prepared: p.error('pilot requires --prepared')
        from ontologue.pilot import Pilot
        Pilot(cfg['pilot'],a.prepared).run(out)
    elif a.stage=='confirm':
        if not a.prepared or not a.pilot_dir or not a.method: p.error('confirm requires --prepared, --pilot-dir, --method')
        from ontologue.confirm import Confirmation
        Confirmation(cfg['pilot'],a.prepared,a.pilot_dir,a.method).run(out)
    elif a.stage=='native':
        if not a.method: p.error('native requires --method')
        Registry(cfg['registry']).native(cfg['native'][a.method],out)
    elif a.stage=='goalpha-plan':
        from evo.competitive import plan
        plan(cfg['evo'],out)
    elif a.stage=='matched-audit':
        from evo.competitive import audit
        audit(cfg['evo'],out)
    elif a.stage=='evo-prepare':
        from evo.prepare import prepare
        prepare(cfg['evo']['data'],out)
    elif a.stage=='evo-panel':
        from evo.panel import panel
        if not a.prepared or not a.hits: p.error('evo-panel requires --prepared and --hits')
        panel(cfg['evo']['panel'],a.prepared,a.hits,out,a.baseline)
    else:
        from evo.evaluate import evaluate
        if not a.prepared: p.error('evo-evaluate requires --prepared')
        evaluate(cfg['evo']['evaluation'],a.prepared,out)
    log(f'[complete] {a.stage}')


if __name__=='__main__': main()
