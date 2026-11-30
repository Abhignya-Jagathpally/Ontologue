"""Create a new configuration for an observed-label loss control, not a SOTA run."""
import argparse
from pathlib import Path
import yaml

def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');a=p.parse_args()
    dst=Path(a.output)
    if dst.exists(): raise FileExistsError(dst)
    c=yaml.safe_load(Path(a.source).read_text()); pilot=c['pilot']
    pilot.update(loss_mode='importance_corrected',prior_init=True,unknown_weight=1.0)
    pilot['experiments']=[e for e in pilot['experiments'] if e['name'] in ('frozen-mean','lora-mean','lora-local')]
    if len(pilot['experiments'])!=3: raise ValueError('Expected three sequence-only controls')
    dst.write_text(yaml.safe_dump(c,sort_keys=False)); print('[config] new validation-only loss control; same sample and schedule; no auxiliary claims')
if __name__=='__main__':main()
