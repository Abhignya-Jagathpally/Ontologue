"""Pin public Hugging Face sources without downloading large datasets or weights."""
import argparse
from pathlib import Path
import yaml
from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config'); parser.add_argument('output')
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    api = HfApi(); resolved = {}
    for key in ('base', 'historical_test'):
        entry = cfg['data'][key]
        if entry.get('path'): continue
        entry['revision'] = entry.get('revision') or api.dataset_info(entry['dataset']).sha
        print(f"[dataset] {entry['dataset']} {entry['revision']}", flush=True)
    for experiment in cfg['pilot']['experiments']:
        encoder = experiment['encoder']
        if encoder['kind'] == 'fixture': continue
        name = encoder['name']
        if not encoder.get('revision'):
            if name not in resolved: resolved[name] = api.model_info(name).sha
            encoder['revision'] = resolved[name]
        print(f"[encoder] {name} {encoder['revision']}", flush=True)
    with open(args.output, 'x') as f: yaml.safe_dump(cfg, f, sort_keys=False)


if __name__ == '__main__': main()
