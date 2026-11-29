"""Model factory for the Ontologue Phase I pipeline: a frozen-mean-pool
baseline, a trivial top-k baseline, and the novel bidirectional
instruction-text2text head -- built together, never one instead of another.

Per research_workspace/GUARDRAILS.md's single standing discipline ("the one
discipline missing from every failed track"), no novel architecture here is
trustworthy until it is benchmarked against a frozen mean-pool baseline and
TRIV-3 in the same run. `build_model` therefore always returns all three,
plus the GO->seq reverse-retrieval component, so pipeline/train.py and
pipeline/evaluate.py can wire the comparison -- training/eval itself happens
there, not here.

Architecture follows research_workspace/literature/01_finetuning_transfer_
instruction.md section 3: ESM2 encoder (frozen + optional LoRA, built in
pipeline/esm_encoder.py -- not this file) feeding (a) a `ForwardHead` doing
seq->GO generation, Prot2Text-V2-style, via pipeline.instruction_formatting
and a small flan-t5-small seq2seq decoder with post-hoc hierarchy-constrained
filtering, and (b) a `ReverseRetriever` doing GO->seq by nearest-neighbor
retrieval -- explicitly NOT a learned reranker/stacker, since GUARDRAILS.md
found that already fails (gains on val, loses on test).

Nothing here resembles the failed "dense local-evidence router" or
"two-expert MoE gate" (GUARDRAILS.md, Ontologue-PK): no routing network,
no learned gate blending components. This file does add one per-residue
evidence network, `SparseTermLocalHead` ("STLE"), but it is deliberately
NOT the failed dense router -- it forces hard top-k sparsity over residues
per term (the failed router was dense/soft over all residues) and its term
queries are a plain learned embedding table, never conditioned on known/true
annotations (GUARDRAILS.md: PK conditioning into a router actively hurts).
Also adds `TaxonEmbedding`, a plain per-taxon embedding table (GUARDRAILS.md's
"what actually worked": species/taxon embedding as an input feature) -- not a
routing/gating component either.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.config import log
from pipeline.go_vocabulary import is_valid_term, load_go_graph, propagate_labels
from pipeline.instruction_formatting import (
    format_go_to_seq_prompt,
    format_seq_to_go_prompt,
    parse_go_response,
)
from pipeline.peft import apply_peft, count_trainable_params

# Placeholder output width for MeanPoolBaseline/ForwardHead wiring at
# build_model time (cfg/encoder/device only -- no splits/features are passed
# in here per main.py's stage-5 call signature). pipeline/train.py knows the
# real training-split GO-term vocabulary and is expected to rebuild
# MeanPoolBaseline with the correct vocab_size once it does.
DEFAULT_VOCAB_SIZE_FALLBACK = 512


class MeanPoolBaseline(nn.Module):
    """Mandatory frozen-mean-pool baseline: a single linear layer over the
    encoder's mean-pooled embedding, producing multi-label logits over a GO
    term vocabulary.

    Deliberately a plain linear probe, not an MLP: the literature's own
    "frozen mean-pool baseline" convention (ESM2-style linear probing) is
    linear, and GUARDRAILS.md's whole thesis is that added capacity
    (routers, gates, deeper heads) repeatedly failed to beat simpler
    designs -- giving the baseline itself a hidden layer would blur the
    very comparison it exists to provide.
    """

    def __init__(self, hidden_dim: int, vocab_size: int, taxon_embedding: Optional["TaxonEmbedding"] = None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        # Optional TaxonEmbedding, registered as a real submodule (not just a
        # reference) so its parameters show up in count_trainable_params/
        # self.parameters() below and get optimized jointly wherever
        # pipeline/train.py builds an optimizer over mean_pool_baseline.parameters()
        # -- no separate optimizer/param-group wiring needed for it.
        self.taxon_embedding = taxon_embedding
        taxon_dim = int(taxon_embedding.embed_dim) if taxon_embedding is not None else 0
        self.linear = nn.Linear(hidden_dim + taxon_dim, vocab_size)
        trainable, total = count_trainable_params(self)
        taxon_note = f", taxon_embed_dim={taxon_dim} (wired)" if taxon_embedding is not None else ""
        print(
            f"[model] MeanPoolBaseline built: hidden_dim={hidden_dim}, vocab_size={vocab_size}"
            f"{taxon_note}, params={total:,}"
        )

    def forward(self, pooled_embeddings: torch.Tensor,
                taxon_ids: Optional[torch.LongTensor] = None) -> torch.Tensor:
        # pooled_embeddings: (batch, hidden_dim) -> logits: (batch, vocab_size)
        if self.taxon_embedding is not None:
            if taxon_ids is None:
                # No taxon ids supplied by this caller (e.g. pipeline/evaluate.py's
                # _score_mean_pool, which only ever passes pooled_embeddings) --
                # default every row to TaxonEmbedding.UNKNOWN_TAXON_ID rather than
                # crashing on a missing argument.
                taxon_ids = torch.zeros(
                    pooled_embeddings.shape[0], dtype=torch.long, device=pooled_embeddings.device
                )
            taxon_features = self.taxon_embedding(taxon_ids)  # (batch, taxon_embed_dim)
            pooled_embeddings = torch.cat([pooled_embeddings, taxon_features], dim=-1)
        return self.linear(pooled_embeddings)


class TaxonEmbedding(nn.Module):
    """A learned per-taxon embedding, for feeding species/taxon identity into
    downstream heads as an input feature -- GUARDRAILS.md's "what actually
    worked" list names "species/taxon embedding as an input feature"
    explicitly. A small, direct port of the embedding-table pattern already
    confirmed working in /home/aj0486@students.ad.unt.edu/PFA/cafa6/src/
    cafa6/model.py (`self.taxon_emb = nn.Embedding(n_taxa, d)`, used in
    `protein_context`/`forward` as `self.taxon_emb(taxon)`), reimplemented
    cleanly here rather than imported.
    """

    # Reserve index 0 for "unknown taxon": callers are responsible for
    # mapping any taxon id not present in a known vocabulary to this bucket
    # before calling forward (e.g. an id->index lookup that defaults to
    # UNKNOWN_TAXON_ID for unseen ids), so forward never sees an out-of-range
    # index.
    UNKNOWN_TAXON_ID = 0

    def __init__(self, n_taxa: int, embed_dim: int):
        super().__init__()
        self.n_taxa = n_taxa
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(n_taxa, embed_dim)
        trainable, total = count_trainable_params(self)
        print(
            f"[model] TaxonEmbedding built: n_taxa={n_taxa}, embed_dim={embed_dim}, "
            f"params={total:,} (UNKNOWN_TAXON_ID={self.UNKNOWN_TAXON_ID})"
        )

    def forward(self, taxon_ids: torch.LongTensor) -> torch.Tensor:
        # taxon_ids: (batch,) -> (batch, embed_dim)
        return self.embedding(taxon_ids)


class SparseTermLocalHead(nn.Module):
    """STLE ("Sparse Term-Local Evidence"), per research_workspace/
    Ontologue-STLE's IMPLEMENTATION_PLAN.md section 3 method sketch:
    frozen-or-LoRA encoder residue states -> multi-scale local residue "key"
    vectors (a small Conv1d stack over motif-scale windows) -> a learned
    per-GO-term query embedding (NOT conditioned on any known/true
    annotation -- GUARDRAILS.md found PK conditioning into a router actively
    hurts, IA 0.320 -> 0.348 when removed) -> hard top-k residue attention
    per term (keep only the top_k highest-scoring residues per term, softmax
    over just those) -> a cosine-similarity scoring layer producing one
    logit per (protein, term): `s_t = tau * cos(r_t, q_t) + b_t`.

    Deliberately NOT the failed "dense local-evidence router over ESM2
    residues" (GUARDRAILS.md: loses to frozen mean-pool at every scale,
    8M->3B) -- the whole point of the hard top-k step is sparsity the dense
    router never had. Also not a GO-graph GAT refining term queries
    (GUARDRAILS.md: -0.018 Fmax) and not a learned router/gate blending this
    head with anything else -- this module only produces per-term logits;
    any blending with mean-pool/TRIV-3 happens elsewhere, if at all.

    Parameter budget is kept modest on purpose: a single shared hidden_dim
    -> key_dim projection (reused directly as the per-residue "value" basis)
    feeds the multi-scale Conv1d stack, rather than running each of the
    {3,7,15} convs directly from hidden_dim -- doing that naively would
    multiply hidden_dim x key_dim x kernel_size for every scale and balloon
    the parameter count far past this head's intended few-hundred-thousand-
    parameter range (e.g. hidden_dim=480, key_dim=128 alone would cost
    ~1.5M params across the three kernel sizes done that way).
    """

    def __init__(self, hidden_dim: int, n_terms: int, key_dim: int = 128,
                 conv_kernel_sizes: tuple = (3, 7, 15), top_k: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_terms = n_terms
        self.key_dim = key_dim
        self.conv_kernel_sizes = tuple(conv_kernel_sizes)
        self.top_k = top_k

        # Single shared bottleneck projection: hidden_dim -> key_dim. Doubles
        # as the per-residue "value" basis fed into the final weighted sum,
        # so this head does not need a second, separate value projection.
        self.proj = nn.Linear(hidden_dim, key_dim)

        # Multi-scale local residue keys: one Conv1d per kernel size, each
        # key_dim -> key_dim (operating on the already-projected sequence,
        # not raw hidden_dim -- see class docstring on parameter budget),
        # summed (not concatenated) across scales.
        self.key_convs = nn.ModuleList([
            nn.Conv1d(key_dim, key_dim, kernel_size=k, padding=k // 2)
            for k in self.conv_kernel_sizes
        ])

        # Learned GO-term query embeddings -- one query vector per term, NOT
        # conditioned on any known/true annotation (see class docstring).
        self.term_query = nn.Embedding(n_terms, key_dim)

        # Final scoring layer: s_t = tau * cos(r_t, q_t) + b_t (IMPLEMENTATION_PLAN.md
        # section 3 step 5), tau a single learned temperature shared across terms,
        # b_t a per-term bias.
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.term_bias = nn.Parameter(torch.zeros(n_terms))

        trainable, total = count_trainable_params(self)
        print(
            f"[model] SparseTermLocalHead built: hidden_dim={hidden_dim}, n_terms={n_terms}, "
            f"key_dim={key_dim}, conv_kernel_sizes={self.conv_kernel_sizes}, top_k={top_k}, "
            f"params={total:,}"
        )

    def forward(self, residue_hidden: torch.Tensor, residue_mask: torch.Tensor) -> torch.Tensor:
        # residue_hidden: (batch, seq_len, hidden_dim)
        # residue_mask:   (batch, seq_len)
        batch, seq_len, _ = residue_hidden.shape

        proj = self.proj(residue_hidden)  # (batch, seq_len, key_dim)
        proj_t = proj.transpose(1, 2)  # (batch, key_dim, seq_len) -- Conv1d wants channels-first

        keys_t = 0.0
        for conv in self.key_convs:
            keys_t = keys_t + conv(proj_t)  # (batch, key_dim, seq_len); padding=k//2 keeps seq_len fixed
        keys = keys_t.transpose(1, 2)  # (batch, seq_len, key_dim)

        values = proj  # (batch, seq_len, key_dim) -- shared bottleneck doubles as the value basis

        mask = residue_mask.bool()  # (batch, seq_len)
        queries = self.term_query.weight  # (n_terms, key_dim)

        # scores[b, t, l] = key_l . query_t (scaled), for every term t against every residue l.
        scale = self.key_dim ** -0.5
        scores = torch.einsum("blk,tk->btl", keys, queries) * scale  # (batch, n_terms, seq_len)
        # Padding residues must never win a term's top-k slot.
        scores = scores.masked_fill(~mask[:, None, :], -1e4)  # (batch, n_terms, seq_len)

        # Hard top-k residue routing per (protein, term): keep only the k
        # highest-scoring residues, softmax over just those (not all residues) --
        # this hard restriction is the sparsity this head is built to force.
        k = min(self.top_k, seq_len)
        topk_scores, topk_idx = scores.topk(k, dim=-1)  # (batch, n_terms, k) each
        topk_weights = torch.softmax(topk_scores, dim=-1)  # (batch, n_terms, k)

        # Gather the top-k residue value vectors per (protein, term) via
        # broadcasted advanced indexing (NOT expand+gather over the full
        # (batch, n_terms, seq_len, key_dim) tensor, which would be far too
        # much memory for realistic n_terms/seq_len).
        batch_idx = torch.arange(batch, device=residue_hidden.device).view(batch, 1, 1)  # (batch, 1, 1)
        topk_values = values[batch_idx, topk_idx]  # (batch, n_terms, k, key_dim)

        # Weighted sum over the selected top-k residues -> one evidence vector per (protein, term).
        evidence = (topk_weights.unsqueeze(-1) * topk_values).sum(dim=2)  # (batch, n_terms, key_dim)

        # s_t = tau * cos(r_t, q_t) + b_t.
        cos_sim = F.cosine_similarity(evidence, queries[None, :, :], dim=-1, eps=1e-8)  # (batch, n_terms)
        logits = self.tau * cos_sim + self.term_bias[None, :]  # (batch, n_terms)
        return logits


class Triv3Baseline:
    """Non-learned floor baseline: always predicts the k (default 3) most
    frequent GO terms observed in the training split. Not an nn.Module --
    there is nothing to optimize here, by design (TRIV-3 per GUARDRAILS.md).

    build_model (cfg, encoder, device only) has no access to the training
    split, so the ranking is empty until pipeline/train.py calls `.fit()`
    with the real training-split term-frequency ranking. If a ranking is
    available up front, pass it to the constructor instead.
    """

    def __init__(self, term_frequency_ranking: Optional[object] = None, k: int = 3):
        self.k = k
        self.top_terms: list = self._top_k(term_frequency_ranking) if term_frequency_ranking else []
        print(
            f"[model] Triv3Baseline built: k={k}, top_terms="
            f"{self.top_terms if self.top_terms else '(empty -- call .fit(training_split_ranking) before use)'}"
        )

    def _top_k(self, term_frequency_ranking) -> list:
        if isinstance(term_frequency_ranking, dict):
            ranked = sorted(term_frequency_ranking.items(), key=lambda kv: -kv[1])
        else:
            ranked = list(term_frequency_ranking)
        return [term for term, _count in ranked[: self.k]]

    def fit(self, term_frequency_ranking) -> "Triv3Baseline":
        """Populate the top-k terms from the real training-split frequency
        ranking (dict[term_id, count] or a pre-sorted list of (term_id, count))."""
        self.top_terms = self._top_k(term_frequency_ranking)
        print(f"[model] Triv3Baseline fit: top-{self.k} terms={self.top_terms}")
        return self

    def predict(self, batch_size: int) -> list:
        """Always predict the same top-k terms for every item in the batch."""
        return [list(self.top_terms) for _ in range(batch_size)]


class ForwardHead(nn.Module):
    """Seq -> GO generation head: wraps a small HF seq2seq decoder
    (google/flan-t5-small) that reads instruction-formatted prompts built by
    pipeline.instruction_formatting.format_seq_to_go_prompt and generates
    GO-term text, parsed back by pipeline.instruction_formatting.parse_go_response.

    Optionally hierarchy-constrains the parsed output via a simple post-hoc
    filter + true-path propagation (pipeline.go_vocabulary.is_valid_term /
    propagate_labels) -- not custom constrained-decoding logic.
    """

    def __init__(self, decoder_checkpoint: str, cfg: dict, device, go_graph: Optional[dict] = None):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # heavy import, kept local

        self.cfg = cfg
        self.go_graph = go_graph
        self.device = device

        print(f"[model] ForwardHead: loading decoder checkpoint {decoder_checkpoint!r}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(decoder_checkpoint)
            base_model = AutoModelForSeq2SeqLM.from_pretrained(decoder_checkpoint)
        except OSError as e:
            # Real download/load failure (network, sandbox, bad checkpoint name).
            # Do not fabricate a fake decoder -- let it propagate loudly. Only a
            # genuinely missing `transformers` package (ImportError, raised above
            # this try) should trigger main.py's "not implemented yet" skip.
            print(
                f"[model] ERROR: failed to load decoder checkpoint {decoder_checkpoint!r} ({e}). "
                f"Not substituting a fake decoder -- re-raising so this failure is visible."
            )
            raise

        self.model = apply_peft(base_model, cfg).to(device)
        trainable, total = count_trainable_params(self.model)
        print(f"[model] ForwardHead built: decoder={decoder_checkpoint}, trainable={trainable:,} / total={total:,}")

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None):
        """Standard teacher-forced seq2seq forward, for training. Shapes follow
        HF T5ForConditionalGeneration: input_ids/attention_mask (batch, src_len),
        labels (batch, tgt_len)."""
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def build_prompts(self, sequences: list, known_go_terms_list: Optional[list] = None,
                       retrieved_context_list: Optional[list] = None) -> list:
        """Build one seq->GO instruction prompt per sequence.

        retrieved_context_list (scripts/ablation_rag_forward_head.py's
        prompt-level RAG ablation): one list[str] of a homologous protein's
        GO ids per sequence (or None per row with no hit), rendered as a
        separate "for reference only" section -- see
        pipeline.instruction_formatting.format_seq_to_go_prompt's docstring.
        None (the default) is byte-identical to pre-RAG behavior."""
        known = known_go_terms_list or [None] * len(sequences)
        context = retrieved_context_list or [None] * len(sequences)
        return [
            format_seq_to_go_prompt(seq, self.cfg, kt, retrieved_context=rc)
            for seq, kt, rc in zip(sequences, known, context)
        ]

    @torch.no_grad()
    def generate_go_terms(self, sequences: list, known_go_terms_list: Optional[list] = None,
                           max_new_tokens: int = 64, retrieved_context_list: Optional[list] = None) -> list:
        """Generate GO-term predictions for a batch of sequences: prompt -> generate -> parse
        -> (optional) hierarchy filter/propagate. Returns one list[str] of GO ids per sequence."""
        prompts = self.build_prompts(sequences, known_go_terms_list, retrieved_context_list)
        # max_length is explicit: T5's tokenizer has no useful default
        # model_max_length, so bare truncation=True is a no-op against
        # full-length amino-acid sequence text embedded in the prompt --
        # confirmed live to cause a 90GB CUDA OOM elsewhere (pipeline/train.py's
        # _sft_forward_head) before this was bounded.
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        output_ids = self.model.generate(**encoded, max_new_tokens=max_new_tokens)
        texts = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        predictions = []
        for text in texts:
            terms = parse_go_response(text)
            if self.go_graph is not None:
                terms = self._hierarchy_filter(terms)
            predictions.append(terms)
        return predictions

    def _hierarchy_filter(self, terms: list) -> list:
        """Post-hoc hierarchy constraint: drop generated ids not in the GO graph,
        then propagate true-path ancestors for whatever remains valid."""
        valid_terms = [t for t in terms if is_valid_term(t, self.go_graph)]
        if not valid_terms:
            return []
        return propagate_labels(valid_terms, self.go_graph)


class ReverseRetriever:
    """GO -> sequence retrieval: given a query set of GO terms, return the
    nearest-neighbor training sequence(s) by Jaccard overlap between the
    query's GO-term set and each indexed training protein's GO-term set.

    Explicitly NOT a learned reranker: GUARDRAILS.md found a from-scratch
    learned stacker/reranker overfits (gains on val, loses on test, Delta
    0.0083 -> -0.0028). This index has zero trainable parameters -- it is a
    plain set-overlap lookup over the training split's own annotations.
    Chosen over an embed-and-cosine-similarity variant (e.g. encoding
    pipeline.instruction_formatting.format_go_to_seq_prompt with the flan-t5
    encoder) because it needs no forward pass at all, is trivially
    auditable, and matches "simple non-learned rule beats learned gate"
    from GUARDRAILS' "what actually worked" list.
    """

    def __init__(self, training_records: Optional[list] = None, cfg: Optional[dict] = None):
        # training_records: list of {"sequence": str, "go_ids": list[str]}.
        # Empty at build_model time (cfg/encoder/device only, no splits) --
        # pipeline/train.py calls `.fit()` with the real training records.
        self.cfg = cfg or {}
        self.records: list = list(training_records) if training_records else []
        print(f"[model] ReverseRetriever built: index size={len(self.records)} training proteins")

    def fit(self, training_records: list) -> "ReverseRetriever":
        """(Re)build the retrieval index from the real training split."""
        self.records = list(training_records)
        print(f"[model] ReverseRetriever fit: index size={len(self.records)} training proteins")
        return self

    def describe_query(self, go_terms: list) -> str:
        """Human-readable GO->seq instruction prompt for the query (logging/
        interpretability only -- not used by the retrieval scoring below)."""
        return format_go_to_seq_prompt(go_terms, self.cfg)

    def retrieve(self, query_go_terms: list, top_k: int = 1) -> list:
        """Return up to top_k training sequences, ranked by Jaccard overlap
        between query_go_terms and each indexed record's go_ids."""
        query_set = set(query_go_terms)
        scored: list = []
        for record in self.records:
            term_set = set(record.get("go_ids") or [])
            union = query_set | term_set
            score = len(query_set & term_set) / len(union) if union else 0.0
            scored.append((score, record.get("sequence")))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [seq for _score, seq in scored[:top_k]]


def _resolve_hidden_dim(encoder, cfg: dict) -> int:
    """Read hidden_dim off the encoder; fall back to a documented default
    (with a loud warning) only if the encoder stage was skipped."""
    if encoder is not None and hasattr(encoder, "hidden_dim"):
        return int(encoder.hidden_dim)
    fallback = int(cfg.get("encoder", {}).get("hidden_dim", 480))
    print(
        f"[model] WARNING: no encoder (or no .hidden_dim) available -- "
        f"MeanPoolBaseline falling back to hidden_dim={fallback}. This baseline will "
        f"not be meaningful until the real encoder is wired in."
    )
    return fallback


def _resolve_vocab_size(cfg: dict, go_graph: dict) -> int:
    """Placeholder GO-term vocabulary size for build_model-time wiring.
    Uses cfg["model"]["go_vocab_size"] if explicitly set, else the size of
    the already-loaded GO graph (real OBO or synthetic fallback).
    pipeline/train.py should rebuild MeanPoolBaseline with the true
    training-split vocabulary once it is known.
    """
    explicit = cfg.get("model", {}).get("go_vocab_size")
    if explicit:
        print(f"[model] Using explicit cfg['model']['go_vocab_size']={explicit}")
        return int(explicit)
    vocab_size = len(go_graph.get("terms", [])) or DEFAULT_VOCAB_SIZE_FALLBACK
    print(
        f"[model] No cfg['model']['go_vocab_size'] set -- using GO graph term count "
        f"({vocab_size}) as a placeholder vocab_size; pipeline/train.py will rebuild "
        f"MeanPoolBaseline with the real training-split vocabulary."
    )
    return vocab_size


def build_model(cfg: dict, encoder, device) -> dict:
    """Factory: build the mandatory baselines (mean-pool, TRIV-3) alongside
    the novel bidirectional instruction-text2text head (ForwardHead +
    ReverseRetriever), per GUARDRAILS.md -- never one instead of the others.

    Returns {"mean_pool_baseline", "triv3_baseline", "forward_head",
    "reverse_retriever", "encoder"}.
    """
    model_cfg = cfg.get("model", {})
    head = model_cfg.get("head")
    decoder_checkpoint = model_cfg.get("decoder_checkpoint", "google/flan-t5-small")
    log("model", f"build_model: head={head!r}, decoder_checkpoint={decoder_checkpoint!r}")
    if encoder is not None and hasattr(encoder, "describe"):
        print(f"[model] encoder: {encoder.describe()}")
    else:
        print("[model] WARNING: encoder is None or missing .describe() -- encoder/feature stage may not have run")

    hidden_dim = _resolve_hidden_dim(encoder, cfg)
    go_graph = load_go_graph(cfg)
    vocab_size = _resolve_vocab_size(cfg, go_graph)

    mean_pool_baseline = MeanPoolBaseline(hidden_dim=hidden_dim, vocab_size=vocab_size)
    triv3_baseline = Triv3Baseline()

    # Placeholder-vocab build, exactly mirroring mean_pool_baseline above --
    # pipeline/train.py::run_training rebuilds this with the real
    # training-split vocab size once it is known (see that file's step 2).
    sparse_term_local_head = SparseTermLocalHead(hidden_dim=hidden_dim, n_terms=vocab_size).to(device)

    # TaxonEmbedding: build_model only sees cfg/encoder/device (never the real
    # splits -- see module docstring), so it still builds this as a
    # placeholder-sized table, exactly mirroring sparse_term_local_head's
    # placeholder-vocab build above. A 100%-populated `organism` string
    # column (e.g. "Homo sapiens (Human)") is now available as
    # features[<split>]["organisms"], parallel to features[<split>]["sequences"]
    # -- pipeline/train.py's run_training rebuilds this TaxonEmbedding with the
    # real training-split organism vocabulary (via _build_organism_vocab) and
    # wires its output into MeanPoolBaseline's forward pass (concatenated into
    # the pooled representation before the final classification layer), the
    # same rebuild-with-real-sizes pattern used for mean_pool_baseline/
    # sparse_term_local_head's vocab_size.
    taxon_embed_dim = int(model_cfg.get("taxon_embed_dim", 32))
    taxon_embedding = TaxonEmbedding(n_taxa=1, embed_dim=taxon_embed_dim).to(device)

    forward_head = ForwardHead(decoder_checkpoint, cfg, device, go_graph=go_graph)
    reverse_retriever = ReverseRetriever(cfg=cfg)

    print(
        "[model] build_model complete: mean_pool_baseline + triv3_baseline (mandatory per "
        "GUARDRAILS.md) + sparse_term_local_head + taxon_embedding (honest placeholder) + "
        "forward_head + reverse_retriever (novel bidirectional head), all returned together."
    )
    return {
        "mean_pool_baseline": mean_pool_baseline,
        "triv3_baseline": triv3_baseline,
        "sparse_term_local_head": sparse_term_local_head,
        "taxon_embedding": taxon_embedding,
        "forward_head": forward_head,
        "reverse_retriever": reverse_retriever,
        "encoder": encoder,
    }
