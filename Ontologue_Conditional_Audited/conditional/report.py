"""Rebuild research tables from frozen artifacts, never invent missing results."""
import json
from pathlib import Path
import pandas as pd
from ontologue.io import digest, dump, log


class FrozenReport:
    def __init__(self, root, out):
        self.root=Path(root); self.out=Path(out)

    def build(self, run=None):
        self.out.mkdir(parents=True,exist_ok=False)
        inputs={}; historical=self.root/'anchor/research/history.tsv'
        hist=pd.read_csv(historical,sep='\t',dtype=str,keep_default_na=False)
        hist.to_csv(self.out/'historical_results.tsv',sep='\t',index=False); inputs[str(historical)]=digest(historical)
        for src,dest in [('reference_audit_official_means.tsv','contemporary_audit.tsv'),('reference_external_full_official_means.tsv','contemporary_external_diagnostic.tsv')]:
            path=self.root/'research'/src; tab=pd.read_csv(path,sep='\t'); tab.to_csv(self.out/dest,sep='\t',index=False); inputs[str(path)]=digest(path)
        if run:
            run=Path(run).resolve(); state=json.loads((run/'status.json').read_text())
            if state.get('status')!='development_complete': raise ValueError('Incomplete conditional run; do not rebuild as a completed experiment')
            seal=json.loads((run/'model_manifest.json').read_text())
            for name,key in [('run_lock.json','run_lock_sha256'),('selection.json','selection_sha256')]:
                if digest(run/name)!=seal[key]: raise ValueError(f'Run manifest mismatch {name}')
            report_lock=json.loads((run/'report_lock.json').read_text())
            if digest(run/'report_lock.json')!=seal['report_lock_sha256']: raise ValueError('Report lock mismatch')
            for name,sha in report_lock.items():
                path=run/name
                if digest(path)!=sha: raise ValueError(f'Report changed: {name}')
                inputs[str(path)]=sha
            for name in ('official_by_namespace.tsv','official_means.tsv'):
                pd.read_csv(run/'screen'/name,sep='\t').to_csv(self.out/f'conditional_{name}',sep='\t',index=False)
            ext=json.loads((run/'screen/extended.json').read_text())
            pd.DataFrame(ext).T.rename_axis('method').to_csv(self.out/'conditional_extended.tsv',sep='\t')
            pairs=json.loads((run/'screen/paired.json').read_text()); flat=[]
            for name,comparison in pairs.items():
                for baseline,metrics in comparison.items():
                    for aspect,v in metrics['delta'].items(): flat.append({'candidate':name,'comparator':baseline,'namespace':aspect,**v})
            pd.DataFrame(flat).to_csv(self.out/'conditional_paired.tsv',sep='\t',index=False)
        dump(self.out/'manifest.json',{'input_hashes':inputs,'outputs':{p.name:digest(p) for p in self.out.iterdir() if p.is_file()},'scope':'historical and development diagnostic tables; no invented missing native SOTA or temporal results'})
        log(f'[report] reconstructed {len(inputs)} frozen inputs')
