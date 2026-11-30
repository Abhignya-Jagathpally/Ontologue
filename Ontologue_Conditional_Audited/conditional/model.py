"""Full-vocabulary context and term-conditioned local prediction.

The model predicts observed GO annotations. Missing annotations are not verified
biological negatives. Local evidence produces unbounded, signed adjustments to direct full-vocabulary logits.
"""
import torch
from torch import nn
from torch.nn import functional as F


class FunctionalPredictor(nn.Module):
    def __init__(self, protein_dim, residue_dim, term_features, counts,
                 n_reference, rank=96, adapter_rank=16, bio_dim=10):
        super().__init__()
        self.register_buffer('term_features', torch.as_tensor(term_features, dtype=torch.float32))
        counts = torch.as_tensor(counts, dtype=torch.float32)
        self.register_buffer('frequency', torch.log1p(counts) / torch.log(torch.tensor(float(n_reference + 1))))
        self.term = nn.Sequential(nn.Linear(self.term_features.shape[1], rank), nn.GELU(), nn.Linear(rank, rank))
        self.global_protein = nn.Sequential(nn.LayerNorm(protein_dim), nn.Linear(protein_dim, 2*rank), nn.GELU(), nn.Linear(2*rank, rank))
        self.reference_context = nn.Linear(3, rank)
        # Separate term-specific residual; even terms without reference annotations
        # have a semantic scoring path. Unknown is not a hard zero.
        self.residual = nn.Parameter(torch.zeros(len(counts), rank))
        self.register_buffer('shrink', torch.sqrt(counts/(counts+50)))
        self.bias = nn.Parameter(torch.logit(((counts+.5)/(n_reference+1)).clamp(1e-5, 1-1e-5)))
        self.prior = nn.Linear(rank, 3)
        nn.init.zeros_(self.prior.weight); nn.init.zeros_(self.prior.bias)
        self.key = nn.Linear(residue_dim, rank)
        self.value = nn.Linear(residue_dim, rank)
        self.low_a = nn.Linear(residue_dim, adapter_rank, bias=False)
        self.low_b = nn.Linear(adapter_rank, rank, bias=False)
        nn.init.zeros_(self.low_b.weight)
        self.modulation = nn.Linear(rank, adapter_rank)
        self.contact_key = nn.Linear(residue_dim,rank,bias=False)
        self.contact_value = nn.Linear(residue_dim,rank,bias=False)
        self.bio_key = nn.Linear(bio_dim, rank, bias=False)
        self.bio_value = nn.Linear(bio_dim, rank, bias=False)
        self.position_evidence = nn.Linear(2, 1, bias=False)
        self.local = nn.Sequential(nn.Linear(rank*3 + 6, rank), nn.GELU(), nn.Linear(rank, 1))
        nn.init.zeros_(self.local[-1].weight); nn.init.zeros_(self.local[-1].bias)
        self.rank = rank

    def terms(self, shuffle=None):
        features = self.term_features if shuffle is None else self.term_features[shuffle]
        return self.term(features) + self.shrink[:, None]*self.residual

    def global_logits(self, protein, scores, hit_context, shuffle=None):
        # scores: [B,T,3] (DGPRO, HiGO, raw embedding retrieval). No hit is
        # explicitly encoded in hit_context, not interpreted as a negative.
        t = self.terms(shuffle)
        p = self.global_protein(protein) + self.reference_context(hit_context)
        # Warm start with the finite anchor logit where it is available, and
        # training prevalence otherwise. No hard floor or fixed endpoint.
        anchor = scores[..., :2].amax(-1)
        prior_logit = torch.where(anchor>0,torch.logit(anchor.clamp(1e-5,1-1e-5)),self.bias[None])
        logits = p @ t.T / self.rank**.5 + prior_logit
        logits = logits + (scores * self.prior(t)[None]).sum(-1)
        return logits, p, t

    def forward(self, protein, scores, hit_context, residue=None, residue_mask=None,
                bio=None, candidates=None, profile=None, position=None,
                mode='full', shuffle=None, candidate_chunk=32, return_attention=False, neighbor=None):
        global_logits, p, terms = self.global_logits(protein, scores, hit_context, shuffle)
        if candidates is None:
            return global_logits, None
        if residue is None or not residue_mask.any(1).all():
            raise ValueError('Each query must have actual valid residue tokens')
        # Project once, before per-term attention; do not materialize T x L x 1280.
        k = self.key(residue) + self.bio_key(bio)
        v = self.value(residue) + self.bio_value(bio)
        if neighbor is not None:
            k=k+self.contact_key(neighbor); v=v+self.contact_value(neighbor)
        low = self.low_a(residue)
        outputs, attentions = [], []
        for start in range(0, candidates.shape[1], candidate_chunk):
            ids = candidates[:, start:start+candidate_chunk]
            t = terms[ids]
            evidence = profile[:, start:start+candidate_chunk]
            positional = position[:, start:start+candidate_chunk]
            if mode == 'context':
                # Same parameters and scoring head, with additional inputs masked.
                pooled = p[:, None, :].expand_as(t)
                attn = torch.zeros_like(positional[..., 0])
                evidence = torch.zeros_like(evidence)
            else:
                if mode == 'unconditioned':
                    query = p[:, None, :].expand_as(t)
                else:
                    query = t
                modulation = F.softplus(self.modulation(query))
                # Algebraically equivalent to shared low-rank modulation in key
                # space. Adaptation acts on actual residue features.
                adapted = self.low_b(low[:, None] * modulation[:, :, None])
                attention = torch.einsum('bkr,blr->bkl', query, k) / self.rank**.5
                attention = attention + (adapted*query[:, :, None]).sum(-1)/self.rank**.5
                attention = attention + self.position_evidence(positional).squeeze(-1)
                attention = attention.masked_fill(~residue_mask[:, None], torch.finfo(attention.dtype).min)
                attn = attention.softmax(-1)
                pooled = torch.einsum('bkl,blr->bkr', attn, v) + (attn[..., None]*adapted).sum(2)
            prior = scores.gather(1, ids[..., None].expand(-1,-1,3))
            base = global_logits.gather(1, ids)[..., None]
            context = torch.cat([p[:, None].expand_as(t), t, pooled, prior, base, evidence], -1)
            outputs.append(base.squeeze(-1)+self.local(context).squeeze(-1))
            if return_attention:
                attentions.append(attn)
        # Candidate indices are unique by construction in the dataset. Scores outside
        # the candidate set are the full-vocabulary global predictions.
        logits = global_logits.scatter(1, candidates, torch.cat(outputs, 1))
        return logits, torch.cat(attentions, 1) if attentions else None


def observed_bce(logits, target, namespace, observed_aspects):
    mask = observed_aspects[:, namespace]
    if not mask.any():
        raise ValueError('No scored annotations in batch')
    return F.binary_cross_entropy_with_logits(logits[mask], target[mask])


def site_mass_loss(attention, sites, positive):
    """Supervise only verified positive term-site associations. Unknown sites
    do not become negative labels. This is an attention-mass objective, not
    calibrated residue classification or causal importance.
    """
    mask=(sites.sum(-1)>0) & positive
    if not mask.any(): return attention.sum()*0, 0
    mass=(attention*sites).sum(-1).clamp_min(1e-8)
    return -mass[mask].log().mean(), int(mask.sum())
