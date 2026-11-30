import numpy as np
from .metrics import paired_group_ci, report, curves
from .routing import fallback, global_mix, identity_bins
from .util import log


def select_global(y,q,ev,vocab,ia):
    alpha={}
    for aspect in sorted(set(vocab.aspects)):
        cols=vocab.aspects==aspect
        candidates=[]
        for value in (0.,.25,.5,.75,1.):
            a=sorted(set(vocab.aspects)).index(aspect)
            missing=ev.summary[:,a,3]==0
            p=(1-value)*ev.scores[:,cols]+value*q[:,cols]
            p[missing]=q[missing][:,cols]
            rows=curves(y[:,cols],p,ia[cols])
            candidates.append((max((r['f'] for r in rows),default=0.),value))
        alpha[aspect]=max(candidates,key=lambda x:(x[0],-x[1]))[1]
        log(f'[baseline] global {aspect}: {candidates}; alpha={alpha[aspect]}')
    return alpha


def assess(y,models,thresholds,ev,rows,vocab,ia,cfg,seed):
    groups=np.array([p.group for p in rows]); outcomes={}; decisions={}
    for a,aspect in enumerate(sorted(set(vocab.aspects))):
        cols=vocab.aspects==aspect; aspect_truth=y[:,cols]
        evidence=ev.summary[:,a]; available=evidence[:,3]>0
        close=available & (evidence[:,0]>=.8)&(evidence[:,1]>=.8)&(evidence[:,2]>=.8)
        remote=available & ~close
        # Compare against both important calibrated alternatives; do not select
        # a convenient weak retrieval-only comparator on the audit cohort.
        checks={}; passed=True
        for baseline in ('fallback','global','sequence','retrieval_raw'):
            comparisons={}
            for label,mask in [('all',np.ones(len(y),bool)),('close',close),('remote_hit',remote)]:
                stat=paired_group_ci(aspect_truth[mask],models['router'][mask][:,cols],models[baseline][mask][:,cols],ia[cols],
                    thresholds['router'][aspect],thresholds[baseline][aspect],groups[mask],cfg['bootstrap'],seed)
                comparisons[label]=stat
                if stat is None or stat['groups']<cfg['min_groups']:
                    passed=False; continue
                lower=stat['ci95'][0]
                if label=='close':
                    passed &= lower>=-cfg['close_margin']
                elif baseline in ('fallback','global'):
                    passed &= lower>cfg['min_gain'] if label=='all' else lower>=0
                else:
                    passed &= lower>=-cfg['close_margin']
            checks[baseline]=comparisons
        outcomes[aspect]=checks
        # The global mixture itself must not erode the protected close cohort.
        safe_global=True
        global_checks={}
        for baseline in ('fallback','retrieval_raw'):
            stats={}
            for label,mask in [('all',np.ones(len(y),bool)),('close',close)]:
                stat=paired_group_ci(aspect_truth[mask],models['global'][mask][:,cols],models[baseline][mask][:,cols],ia[cols],
                    thresholds['global'][aspect],thresholds[baseline][aspect],groups[mask],cfg['bootstrap'],seed)
                stats[label]=stat
                if stat is None or stat['groups']<cfg['min_groups'] or stat['ci95'][0]<-cfg['close_margin']:
                    safe_global=False
            global_checks[baseline]=stats
        checks['global_safety']=global_checks
        decisions[aspect]='router' if passed else ('global' if safe_global else 'fallback')
        log(f'[audit] {aspect}: selected={decisions[aspect]}, close={int(close.sum())}, remote_hit={int(remote.sum())}, missing={int((~available).sum())}')
    return decisions,outcomes


def diagnostics(y,p,g,ev,q,vocab):
    results={}
    for a,aspect in enumerate(sorted(set(vocab.aspects))):
        cols=vocab.aspects==aspect; r=ev.scores[:,cols]; seq=q[:,cols]; target=y[:,cols]; gate=g[:,cols]
        known=target.any(1); available=ev.summary[:,a,3]>0
        delta=(seq-r); eligible=(np.abs(delta)>.1)&known[:,None]&available[:,None]
        better_seq=(seq-target)**2 < (r-target)**2
        strata={}
        for label,mask in identity_bins(ev).items():
            subset=eligible & mask[:,None]
            strata[label]={'rows':int(mask.sum()),'aspect_available':int((mask&available).sum()),
                'mean_sequence_weight':float(gate[mask].mean()) if mask.any() else None,
                'discordant_pairs':int(subset.sum()),'observed_sequence_better_fraction':float(better_seq[subset].mean()) if subset.any() else None,
                'gate_mean_when_sequence_better':float(gate[subset&better_seq].mean()) if (subset&better_seq).any() else None,
                'gate_mean_when_homology_better_or_tied':float(gate[subset&~better_seq].mean()) if (subset&~better_seq).any() else None,
                'observed_positive_pairs_without_transfer':int((target & (r==0) & mask[:,None]).sum()),
                'observed_positive_pairs_recovered_at_0_5':int((target & (r==0) & (p[:,cols]>=.5) & mask[:,None]).sum())}
        results[aspect]=strata
    return results
