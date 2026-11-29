"""RAFT (Reward rAnked FineTuning) for the seq->GO `ForwardHead`.

Per research_workspace/literature/02_alignment.md section 3: implement RAFT
first (sample N candidates per protein, score each with a directly-computable
reward, keep the best/top-k% rows, re-run ordinary SFT on the filtered set);
do NOT build RLHF or RLAIF yet (no precedent / no trustworthy auxiliary judge
per GUARDRAILS.md -- see that doc's "InterPro2GO alone loses even to the
frequency baseline" finding), and DPO is a documented follow-up, not required
this wave.

Reward choice (research_workspace/GUARDRAILS.md's "Fmax/Smin/AUPR are
corpus-level curves needing a fixed threshold to decompose per-example" point,
echoed in 02_alignment.md's own open-questions section): this module's reward
is a plain per-example F1 between a candidate's predicted GO-id set and the
row's gold GO-id set -- NOT Fmax/Smin/AUPR (those need a threshold frozen
across the whole corpus and are not meaningfully computable for one example
in isolation). F1 was chosen over MCC because MCC needs a true-negative count,
which requires a fixed GO-term vocabulary/index space; F1 only needs set
sizes and overlap, so it decomposes cleanly per example with nothing else on
hand. This is a directly-computed label-overlap score, not a learned reward
model -- no neural judge is trained or used anywhere in this file (that would
be RLAIF/RLHF territory, explicitly deferred per 02_alignment.md section 3).

Wiring status (updated): `run_alignment(forward_head, training_rows, cfg,
device, out_dir)` below is now the real, intended entrypoint for this module
-- it is what a later main.py wave is expected to call as its alignment
stage, dispatching to RAFT (`raft_filter_and_retrain`, unchanged), DPO
(`dpo_train`, new), or a loud decline for RLHF/RLAIF per the reasoning in
research_workspace/literature/02_alignment.md section 2/3.

IMPORTANT PRECONDITION `run_alignment` does NOT check itself: alignment (any
method) is only scientifically meaningful once `forward_head` has actually
been SFT'd -- i.e. once the project's training-status string starts with
"sft_complete". This function is only given `forward_head`/`training_rows`/
`cfg`/`device`/`out_dir`, with no access to that status string by default,
so it cannot re-validate this internally. The CALLER (main.py's stage-flow
integration) is responsible for checking the status string starts with
"sft_complete" before invoking `run_alignment` -- do not skip that check when
wiring this in.
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from pipeline.config import log
from pipeline.instruction_formatting import parse_go_response

DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_BASE_TEMPERATURE = 0.8
DEFAULT_LR = 1.0e-4
DEFAULT_DPO_BETA = 0.1
DEFAULT_DPO_EPOCHS = 1

# Pre-RAFT generation-quality gate (arXiv:2408.13296v1 -- the RAFT paper --
# section on validating the SFT'd policy before alignment: wait for the SFT
# loss curve to plateau and require a non-degenerate reward signal before
# preference-filtering). This project ran RAFT after only 3 SFT epochs and
# got a 100%-zero-F1 reward on every sampled candidate -- exactly the failure
# mode this gate exists to catch before `raft_filter_and_retrain` wastes a
# sample/filter/retrain pass on a policy that cannot yet generate ANY correct
# GO terms.
GENERATION_QUALITY_SAMPLE_SIZE = 100  # "50-100 rows", per the brief -- cheap enough to run every time
# Small but genuinely non-zero, not an arbitrary round number: GO multi-label
# sets are sparse (a protein typically has on the order of tens of gold terms
# out of many thousands of possible ones), so a policy with no real seq->GO
# signal yields a mean F1 on real data that is close to 0.0, not close to
# some other small constant -- there is no way to "accidentally" clear a
# threshold this low without the model actually naming at least some correct
# terms some of the time. 0.05 is comfortably above that near-zero
# degenerate floor while staying far below a healthy SFT'd model's expected
# F1 (commonly 0.2-0.4+ for CAFA-style GO prediction per the literature), so
# it only blocks RAFT when generation is genuinely broken, not merely
# mediocre.
GENERATION_QUALITY_THRESHOLD = 0.05


def per_example_reward(predicted_go_ids: list, gold_go_ids: list) -> float:
    """Per-example F1 between a predicted GO-id set and the gold GO-id set.

    Deliberately NOT Fmax/Smin/AUPR (those are corpus-level, threshold-chosen
    curves -- see module docstring / GUARDRAILS.md) and NOT a learned reward
    model -- this is the directly-computable label-overlap score 02_alignment.md
    recommends for RAFT. Both empty sets score 1.0 (trivially correct, avoids
    a 0/0 division); one empty and the other non-empty scores 0.0.
    """
    pred_set = set(predicted_go_ids)
    gold_set = set(gold_go_ids)
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    true_positives = len(pred_set & gold_set)
    precision = true_positives / len(pred_set)
    recall = true_positives / len(gold_set)
    if precision + recall == 0:
        return 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def sample_candidates(forward_head, sequence: str, cfg: dict, n_samples: int = 4) -> list:
    """Sample n_samples candidate GO-term-set predictions for one sequence.

    `ForwardHead.generate_go_terms` (pipeline/model.py) calls the underlying
    HF `.generate()` with no sampling kwargs (deterministic/greedy) and we are
    not allowed to edit that file. Calling it n_samples times would therefore
    return n_samples identical candidates -- useless for RAFT, which needs
    genuine diversity to rank. Instead, this is a thin wrapper around the same
    underlying pieces `generate_go_terms` itself uses (forward_head.tokenizer,
    forward_head.model, forward_head.device, forward_head._hierarchy_filter)
    but calling `.generate(..., do_sample=True, temperature=...)` directly, so
    each draw is an independent, temperature-varied stochastic decode. Output
    still goes through the same hierarchy filter/propagation as
    generate_go_terms, so these remain hierarchy-constrained candidate sets.
    """
    alignment_cfg = cfg.get("alignment", {}) or {}
    max_new_tokens = int(alignment_cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    base_temperature = float(alignment_cfg.get("sample_temperature", DEFAULT_BASE_TEMPERATURE))

    log("alignment", f"sample_candidates: sequence_len={len(sequence)}, n_samples={n_samples}")
    prompts = forward_head.build_prompts([sequence])
    # max_length bound: T5's tokenizer has no useful default model_max_length,
    # so bare truncation=True against a full amino-acid-sequence prompt is a
    # no-op -- confirmed live to cause a 90GB CUDA OOM in the unbounded case
    # (pipeline/train.py's _sft_forward_head, at batch_size=256; batch=1 here
    # is lower risk but bounded for consistency with every other prompt
    # tokenizer call in this file).
    encoded = forward_head.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    encoded = {k: v.to(forward_head.device) for k, v in encoded.items()}

    candidates = []
    for i in range(n_samples):
        # Mild temperature spread across draws (0.8, 0.9, 1.0, 1.1, ...) so the
        # n_samples decodes are not just n_samples draws from one fixed
        # distribution -- cheap extra diversity for the reward ranking below.
        temperature = base_temperature + 0.1 * i
        with torch.no_grad():
            output_ids = forward_head.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
            )
        text = forward_head.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
        terms = parse_go_response(text)
        if forward_head.go_graph is not None:
            terms = forward_head._hierarchy_filter(terms)
        candidates.append(terms)
        print(f"[alignment]   sample {i + 1}/{n_samples}: temperature={temperature:.2f}, {len(terms)} GO terms")

    log("alignment", f"sample_candidates: produced {len(candidates)} candidate term-sets")
    return candidates


def _reward_stats(rewards: list) -> dict:
    """min/mean/max of a reward list, printed and returned as a plain dict."""
    if not rewards:
        return {"min": 0.0, "mean": 0.0, "max": 0.0, "n": 0}
    stats = {
        "min": min(rewards),
        "mean": sum(rewards) / len(rewards),
        "max": max(rewards),
        "n": len(rewards),
    }
    print(f"[alignment]   reward distribution: n={stats['n']}, min={stats['min']:.4f}, "
          f"mean={stats['mean']:.4f}, max={stats['max']:.4f}")
    return stats


def _check_generation_quality(
    forward_head,
    sample_rows: list,
    cfg: dict,
    sample_size: int = GENERATION_QUALITY_SAMPLE_SIZE,
) -> dict:
    """Pre-RAFT generation-quality gate: a cheap, pre-registered check of
    whether `forward_head` (the SFT'd policy) can generate ANY correct GO
    terms at all, before letting `raft_filter_and_retrain` sample/filter/
    retrain on it.

    Deterministically generates GO-term predictions for up to `sample_size`
    rows (via `forward_head.generate_go_terms`, batched -- the SAME
    deterministic decode path pipeline/evaluate.py's `_score_forward_head`
    uses, deliberately NOT this module's own temperature-sampled
    `sample_candidates`, since this check asks about the policy's default
    behavior, not RAFT's own exploration distribution) and scores each
    against the row's gold `go_ids` with `per_example_reward` -- the exact
    same reward RAFT's own filtering step uses, so this gate and RAFT are
    measuring the same thing on the same scale.

    `sample_rows` is reproducibly subsampled (seeded from cfg["seed"], same
    convention `run_alignment`'s own max_rows subsampling uses) down to
    `sample_size` rows if longer. Returns {"mean_f1": float, "n": int,
    "rewards": list[float]} -- {"mean_f1": 0.0, "n": 0, "rewards": []} if
    `sample_rows` is empty (an honest "can't check" floor, never a crash).
    """
    rng = random.Random(int(cfg.get("seed", 0)))
    rows = list(sample_rows)
    if len(rows) > sample_size:
        rows = rng.sample(rows, sample_size)
    if not rows:
        print("[alignment] generation_quality_gate: SKIPPED scoring -- no rows available to sample")
        return {"mean_f1": 0.0, "n": 0, "rewards": []}

    sequences = [row["sequence"] for row in rows]
    gold_lists = [row.get("go_ids", []) for row in rows]

    # Batched for the same OOM-avoidance reason pipeline/evaluate.py's
    # _score_forward_head batches its own generate_go_terms calls.
    gen_batch_size = 16
    predicted_lists = []
    for start in range(0, len(sequences), gen_batch_size):
        batch_seqs = sequences[start:start + gen_batch_size]
        predicted_lists.extend(forward_head.generate_go_terms(batch_seqs))

    rewards = [per_example_reward(pred, gold) for pred, gold in zip(predicted_lists, gold_lists)]
    stats = _reward_stats(rewards)
    print(
        f"[alignment] generation_quality_gate: scored {stats['n']} sampled rows, "
        f"mean_f1={stats['mean']:.4f} (min={stats['min']:.4f}, max={stats['max']:.4f})"
    )
    return {"mean_f1": stats["mean"], "n": stats["n"], "rewards": rewards}


def raft_filter_and_retrain(
    forward_head,
    training_rows: list,
    cfg: dict,
    device,
    out_dir,
    n_samples: int = 4,
    keep_fraction: float = 0.25,
) -> dict:
    """Main RAFT loop: sample, score, filter, retrain.

    For each row {"sequence": str, "go_ids": list[str]} in training_rows:
      1. sample n_samples hierarchy-constrained candidate GO-term-sets
      2. score each against the row's gold go_ids with per_example_reward
      3. keep only the single best-reward candidate for that row

    Across the whole batch, keep only the top `keep_fraction` of rows by that
    best-reward value, then run one short teacher-forcing SFT pass of
    forward_head on (sequence -> best candidate text) for the kept rows only,
    reusing forward_head.build_prompts/.forward (same call shape as ordinary
    seq2seq training in pipeline/model.py). Writes a summary dict to
    out_dir/"raft_result.json" and returns it.
    """
    log("alignment", f"raft_filter_and_retrain: {len(training_rows)} rows, n_samples={n_samples}, "
                      f"keep_fraction={keep_fraction}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scored_rows = []
    n_candidates_sampled = 0
    for row_idx, row in enumerate(training_rows):
        sequence = row["sequence"]
        gold_go_ids = row.get("go_ids", [])
        candidates = sample_candidates(forward_head, sequence, cfg, n_samples=n_samples)
        n_candidates_sampled += len(candidates)

        rewards = [per_example_reward(cand, gold_go_ids) for cand in candidates]
        best_i = max(range(len(rewards)), key=lambda i: rewards[i])
        best_candidate, best_reward = candidates[best_i], rewards[best_i]
        print(f"[alignment] row {row_idx}: candidate rewards={[round(r, 3) for r in rewards]}, "
              f"best={best_reward:.4f}")
        scored_rows.append({"sequence": sequence, "go_ids": gold_go_ids,
                             "best_candidate": best_candidate, "best_reward": best_reward})

    log("alignment", "reward distribution BEFORE top-k filter:")
    pre_filter_rewards = [r["best_reward"] for r in scored_rows]
    pre_filter_stats = _reward_stats(pre_filter_rewards)

    n_keep = max(1, round(len(scored_rows) * keep_fraction)) if scored_rows else 0
    scored_rows.sort(key=lambda r: r["best_reward"], reverse=True)
    kept_rows = scored_rows[:n_keep]

    log("alignment", f"reward distribution AFTER top-{keep_fraction:.0%} filter ({len(kept_rows)} rows kept):")
    post_filter_rewards = [r["best_reward"] for r in kept_rows]
    post_filter_stats = _reward_stats(post_filter_rewards)
    log("alignment", f"kept {len(kept_rows)}/{len(scored_rows)} rows for the retrain pass")

    final_loss = _teacher_force_retrain(forward_head, kept_rows, cfg, device)

    summary = {
        "n_candidates_sampled": n_candidates_sampled,
        "n_rows_kept": len(kept_rows),
        "reward_stats": {"pre_filter": pre_filter_stats, "post_filter": post_filter_stats},
        "final_loss": final_loss,
    }
    result_path = out_dir / "raft_result.json"
    with result_path.open("w") as f:
        json.dump(summary, f, indent=2)
    log("alignment", f"raft_filter_and_retrain: wrote summary to {result_path}")
    return summary


def _teacher_force_retrain(forward_head, kept_rows: list, cfg: dict, device) -> float:
    """One short SFT pass on (sequence -> best candidate text) for kept_rows,
    reusing forward_head.build_prompts and forward_head.forward (same
    teacher-forced seq2seq call shape as regular training in pipeline/model.py).
    Returns the mean loss over all mini-batches (0.0 if kept_rows is empty)."""
    if not kept_rows:
        log("alignment", "_teacher_force_retrain: no rows kept, skipping retrain pass")
        return 0.0

    train_cfg = cfg.get("train", {}) or {}
    alignment_cfg = cfg.get("alignment", {}) or {}
    # NOT train_cfg["batch_size"] as the fallback (that's 256, tuned for the
    # cheap mean-pool linear head) -- this path does real seq2seq SFT over
    # full-length amino-acid-sequence prompts, same OOM risk confirmed live
    # in pipeline/train.py's _sft_forward_head. A dedicated small default.
    batch_size = int(alignment_cfg.get("batch_size", 16))
    lr = float(alignment_cfg.get("lr", train_cfg.get("lr", DEFAULT_LR)))

    forward_head.model.train()
    optimizer = torch.optim.AdamW(
        [p for p in forward_head.model.parameters() if p.requires_grad], lr=lr
    )

    tokenizer = forward_head.tokenizer
    losses = []
    for start in range(0, len(kept_rows), batch_size):
        batch = kept_rows[start:start + batch_size]
        sequences = [r["sequence"] for r in batch]
        target_texts = [", ".join(r["best_candidate"]) for r in batch]

        prompts = forward_head.build_prompts(sequences)
        # max_length bound -- see batch_size comment above for why.
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        encoded = {k: v.to(device) for k, v in encoded.items()}  # (batch, src_len)

        label_encoding = tokenizer(target_texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
        labels = label_encoding["input_ids"].to(device)  # (batch, tgt_len)
        labels[labels == tokenizer.pad_token_id] = -100  # ignore pad positions in the loss

        outputs = forward_head.forward(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"], labels=labels
        )
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_value = float(loss.item())
        losses.append(loss_value)
        print(f"[alignment]   retrain batch {start // batch_size + 1} "
              f"({len(batch)} rows): loss={loss_value:.4f}")

    forward_head.model.eval()
    mean_loss = sum(losses) / len(losses) if losses else 0.0
    log("alignment", f"_teacher_force_retrain: {len(losses)} batches, mean_loss={mean_loss:.4f}")
    return mean_loss


# ---------------------------------------------------------------------------
# DPO (Direct Preference Optimization) -- second-choice method per
# research_workspace/literature/02_alignment.md section 3 ("DPO is
# second-choice because AnnoDPO gives real precedent with concrete Fmax
# numbers"). Implemented as a scoped, standalone function so `run_alignment`
# can dispatch to it without touching `raft_filter_and_retrain` above.
# ---------------------------------------------------------------------------


def _noised_fallback(gold_go_ids: list, all_go_ids: list, rng: "random.Random") -> str:
    """Fallback (NOT the primary path) used only when the model's own sampled
    candidate for a row happens to exactly match the gold GO-id text (or
    decodes empty), so there is no genuine model-generated "wrong" answer to
    use as `rejected`. Deterministically swaps one gold GO id for a random
    *other* term drawn from the training vocabulary (`all_go_ids`), using the
    caller-seeded `rng` so the whole triple-construction pass is reproducible.
    """
    gold_sorted = sorted(set(gold_go_ids))
    other_terms = [term for term in all_go_ids if term not in set(gold_go_ids)]
    if not gold_sorted or not other_terms:
        # Degenerate corner case (empty gold set, or no other vocabulary term
        # exists to swap in) -- nothing to noise; fall back to the gold text
        # itself, which simply yields a zero-margin DPO triple for this row.
        return ", ".join(gold_sorted)
    swap_position = rng.randrange(len(gold_sorted))
    noised = list(gold_sorted)
    noised[swap_position] = rng.choice(other_terms)
    return ", ".join(sorted(noised))


def _build_dpo_triples(forward_head, training_rows: list, all_go_ids: list) -> list:
    """Build one (prompt, chosen, rejected) DPO triple per training row.

    - prompt: forward_head.build_prompts (same seq->GO instruction prompt
      ForwardHead already uses for training/generation -- not reinvented
      here).
    - chosen: the gold GO-id text, ", ".join(sorted(go_ids)) -- matching the
      ", ".join(...) target-text convention `_teacher_force_retrain` above
      uses for RAFT's best_candidate text (pipeline/train.py's SFT pass for
      ForwardHead is a documented honest-skip -- no raw sequences reach it --
      so there is no separate SFT target-format to match instead).
    - rejected: the model's OWN current high-confidence sampled candidate for
      that sequence (forward_head.generate_go_terms), used as-is whenever it
      does not already exactly match `chosen`. Only when it DOES match (or
      decodes empty) do we fall back to `_noised_fallback` -- a clearly
      secondary path, not the primary source of negatives.
    """
    rng = random.Random(0)  # fixed seed: fallback-noise draws are reproducible across runs
    triples = []
    for row_idx, row in enumerate(training_rows):
        sequence = row["sequence"]
        gold_go_ids = row.get("go_ids", [])
        prompt = forward_head.build_prompts([sequence])[0]
        chosen = ", ".join(sorted(set(gold_go_ids)))

        sampled_terms = forward_head.generate_go_terms([sequence])[0]
        sampled_text = ", ".join(sorted(set(sampled_terms)))
        if sampled_text and sampled_text != chosen:
            rejected = sampled_text
        else:
            rejected = _noised_fallback(gold_go_ids, all_go_ids, rng)

        print(f"[alignment]   dpo triple {row_idx}: chosen={chosen!r}, rejected={rejected!r}")
        triples.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return triples


def _sequence_logprob(model, tokenizer, prompts: list, targets: list, device) -> torch.Tensor:
    """Summed, pad-masked, teacher-forced log-prob of generating each `targets[i]`
    from `prompts[i]` under `model`. Returns a (batch,) tensor.

    Standard seq2seq log-prob: encode prompts, tokenize targets as the decoder
    labels (HF's T5-style forward() right-shifts `labels` internally to build
    decoder_input_ids -- we discard `outputs.loss` and instead gather our own
    per-token log-probs from `outputs.logits`, masked by the target's own
    attention mask so padding positions don't contribute).
    """
    # max_length bound: see _teacher_force_retrain's comment on why bare
    # truncation=True is a no-op against T5's tokenizer for full-length
    # amino-acid-sequence prompts.
    encoded_prompt = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    encoded_target = tokenizer(targets, return_tensors="pt", padding=True, truncation=True, max_length=64)
    input_ids = encoded_prompt["input_ids"].to(device)
    attention_mask = encoded_prompt["attention_mask"].to(device)
    target_ids = encoded_target["input_ids"].to(device)
    target_mask = encoded_target["attention_mask"].to(device).float()

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=target_ids)
    log_probs = F.log_softmax(outputs.logits, dim=-1)  # (batch, tgt_len, vocab)
    token_logprobs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # (batch, tgt_len)
    token_logprobs = token_logprobs * target_mask
    return token_logprobs.sum(dim=1)  # (batch,)


def dpo_train(forward_head, training_rows: list, cfg: dict, device, out_dir) -> dict:
    """DPO fine-tuning of `forward_head.model` against a frozen reference copy.

    Per research_workspace/literature/02_alignment.md section 3: DPO is the
    documented follow-up to RAFT, with real precedent (AnnoDPO) for GO
    annotation -- chosen = gold annotation, rejected = the model's own wrong
    high-confidence prediction (or synthetic negatives as a fallback).

    Builds (prompt, chosen, rejected) triples via `_build_dpo_triples`, holds
    a frozen `copy.deepcopy(forward_head.model)` reference policy (eval mode,
    no grad) taken BEFORE any optimizer step, then trains with the standard
    DPO loss:
        loss = -log(sigmoid(beta * (log_pi_chosen - log_piref_chosen
                                     - log_pi_rejected + log_piref_rejected)))
    via AdamW over `filter(lambda p: p.requires_grad, forward_head.model.parameters())`.
    Prints per-epoch mean loss. Writes out_dir/"dpo_result.json" and returns it.
    """
    log("alignment", f"dpo_train: {len(training_rows)} rows")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alignment_cfg = cfg.get("alignment", {}) or {}
    train_cfg = cfg.get("train", {}) or {}
    # NOT train_cfg["batch_size"] -- see _teacher_force_retrain's comment;
    # DPO additionally runs 4 forward passes per batch (policy+reference x
    # chosen+rejected), so this default is kept conservative.
    batch_size = int(alignment_cfg.get("batch_size", 16))
    lr = float(alignment_cfg.get("lr", train_cfg.get("lr", DEFAULT_LR)))
    beta = float(alignment_cfg.get("beta", DEFAULT_DPO_BETA))
    n_epochs = int(alignment_cfg.get("epochs", DEFAULT_DPO_EPOCHS))

    # Frozen reference policy: deep-copied BEFORE training starts, eval mode,
    # no grad -- this is the pi_ref the DPO loss measures drift against.
    reference_model = copy.deepcopy(forward_head.model)
    reference_model.eval()
    for p in reference_model.parameters():
        p.requires_grad_(False)

    # Training-vocabulary of GO ids across all rows, for _noised_fallback only.
    all_go_ids = sorted({gid for row in training_rows for gid in row.get("go_ids", [])})

    triples = _build_dpo_triples(forward_head, training_rows, all_go_ids)
    tokenizer = forward_head.tokenizer

    forward_head.model.train()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, forward_head.model.parameters()), lr=lr
    )

    epoch_losses = []
    for epoch in range(n_epochs):
        batch_losses = []
        for start in range(0, len(triples), batch_size):
            batch = triples[start:start + batch_size]
            prompts = [t["prompt"] for t in batch]
            chosen_texts = [t["chosen"] for t in batch]
            rejected_texts = [t["rejected"] for t in batch]

            logpi_chosen = _sequence_logprob(forward_head.model, tokenizer, prompts, chosen_texts, device)
            logpi_rejected = _sequence_logprob(forward_head.model, tokenizer, prompts, rejected_texts, device)
            with torch.no_grad():
                logpiref_chosen = _sequence_logprob(reference_model, tokenizer, prompts, chosen_texts, device)
                logpiref_rejected = _sequence_logprob(reference_model, tokenizer, prompts, rejected_texts, device)

            logits_margin = beta * (
                (logpi_chosen - logpiref_chosen) - (logpi_rejected - logpiref_rejected)
            )
            loss = -F.logsigmoid(logits_margin).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_value = float(loss.item())
            batch_losses.append(loss_value)
            print(f"[alignment]   dpo epoch {epoch + 1} batch {start // batch_size + 1} "
                  f"({len(batch)} rows): loss={loss_value:.4f}")

        mean_epoch_loss = sum(batch_losses) / len(batch_losses) if batch_losses else 0.0
        epoch_losses.append(mean_epoch_loss)
        print(f"[alignment] dpo epoch {epoch + 1}/{n_epochs}: mean_loss={mean_epoch_loss:.4f}")
        log("alignment", f"dpo_train: epoch {epoch + 1}/{n_epochs} mean_loss={mean_epoch_loss:.4f}")

    forward_head.model.eval()

    summary = {
        "n_rows": len(training_rows),
        "n_triples": len(triples),
        "beta": beta,
        "epochs": n_epochs,
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1] if epoch_losses else 0.0,
    }
    result_path = out_dir / "dpo_result.json"
    with result_path.open("w") as f:
        json.dump(summary, f, indent=2)
    log("alignment", f"dpo_train: wrote summary to {result_path}")
    return summary


# ---------------------------------------------------------------------------
# Public entrypoint -- the ONLY thing a later main.py wave should call.
# ---------------------------------------------------------------------------


def run_alignment(
    forward_head,
    training_rows: list,
    cfg: dict,
    device,
    out_dir,
    val_rows: Optional[list] = None,
) -> Optional[dict]:
    """Alignment stage entrypoint: dispatches to RAFT, DPO, or a loud decline
    for RLHF/RLAIF, per `cfg["alignment"]["method"]` (default "raft").

    PRECONDITION the CALLER must check, not this function: `forward_head`
    must already be SFT'd (training-status string starting with
    "sft_complete") before this is invoked. This function receives only
    `forward_head`/`training_rows`/`cfg`/`device`/`out_dir`/`val_rows` -- it
    has no access to that status string, so it cannot and does not
    re-validate it. See the module docstring's "Wiring status" note.

    `val_rows` (optional, same `{"sequence": str, "go_ids": list[str]}` row
    shape as `training_rows`): when the "raft" method is selected, a small
    sample of this is used by `_check_generation_quality` as a pre-RAFT
    generation-quality gate (see that function and GENERATION_QUALITY_*
    constants above) -- held-out validation rows, not training rows, so the
    gate asks "can the SFT'd policy generalize at all", not "did it merely
    memorize training rows". When `val_rows` is None/empty (e.g. the caller
    has no features['val'] with raw sequences), the gate degrades to
    sampling from `training_rows` instead, with a loud print explaining
    that this is a weaker check (it cannot detect memorization-without-
    generalization) -- never a silent skip of the gate itself.

    Returns the dispatched method's result dict (also written to
    out_dir/"raft_result.json" or out_dir/"dpo_result.json"), or a
    `{"status": "raft_skipped_low_generation_quality:mean_f1=X.XX", ...}`
    dict if the pre-RAFT gate fails, or raises ValueError for a declined/
    unknown method.
    """
    alignment_cfg = cfg.get("alignment", {}) or {}
    method = alignment_cfg.get("method", "raft")
    log("alignment", f"run_alignment: dispatching method={method!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Both RAFT (sample_candidates) and DPO (_build_dpo_triples) call
    # forward_head.model.generate()/forward() ONE ROW AT A TIME (batch=1 --
    # see each function's own implementation), never batched across rows.
    # Confirmed live on the real full dataset (85,058 train rows): RAFT's
    # candidate-sampling phase alone ran at ~1.4s/row, i.e. ~33 hours for the
    # full training set -- intractable for one pipeline stage. RAFT papers
    # themselves run this expensive sample/score/filter step over a bounded
    # subsample per round, not the entire corpus, so this is a legitimate
    # scope decision, not an arbitrary cut: subsample to a config-overridable
    # max_rows, reproducibly (seeded from cfg["seed"]), rather than silently
    # training on only the first N rows the caller happened to hand in.
    max_rows = int(alignment_cfg.get("max_rows", 2000))
    if len(training_rows) > max_rows:
        rng = random.Random(int(cfg.get("seed", 0)))
        training_rows = rng.sample(training_rows, max_rows)
        log("alignment", f"run_alignment: subsampled training_rows to max_rows={max_rows} "
                          f"-- see this function's docstring/comment on why RAFT/DPO's per-row, "
                          f"unbatched generate() calls make the full corpus intractable for this "
                          f"stage; override via cfg['alignment']['max_rows']")

    if method == "raft":
        if val_rows:
            gate_rows, gate_source = val_rows, "features['val'] (validation split)"
        else:
            gate_rows, gate_source = training_rows, (
                "training_rows -- no val_rows given to run_alignment, so this check cannot "
                "detect memorization-without-generalization; it is a weaker substitute, not "
                "the intended check"
            )
        print(f"[alignment] pre-RAFT generation-quality gate: sampling up to "
              f"{GENERATION_QUALITY_SAMPLE_SIZE} rows from {gate_source}")
        gate_result = _check_generation_quality(forward_head, gate_rows, cfg)
        mean_f1 = gate_result["mean_f1"]
        if mean_f1 <= GENERATION_QUALITY_THRESHOLD:
            status = f"raft_skipped_low_generation_quality:mean_f1={mean_f1:.2f}"
            print(
                f"[alignment] RAFT SKIPPED -- mean F1 {mean_f1:.2f} over {gate_result['n']} sampled "
                f"rows is at or below threshold {GENERATION_QUALITY_THRESHOLD:.2f}. The SFT'd policy "
                f"likely needs more epochs (let the SFT loss curve plateau first), or a decoding/"
                f"output-format fix, before alignment has a non-degenerate reward signal to filter "
                f"on. This mirrors arXiv:2408.13296v1's own guidance to validate the SFT'd model "
                f"generalizes and confirm a non-degenerate reward signal BEFORE preference-filtering "
                f"-- running raft_filter_and_retrain now would sample/filter/retrain on a reward "
                f"signal this project has already seen collapse to 100%-zero-F1 once before."
            )
            log("alignment", f"run_alignment: {status}")
            return {"status": status, "generation_quality_gate": gate_result}
        print(
            f"[alignment] pre-RAFT generation-quality gate PASSED: mean_f1={mean_f1:.4f} > "
            f"threshold={GENERATION_QUALITY_THRESHOLD:.2f} -- proceeding to raft_filter_and_retrain"
        )

        n_samples = int(alignment_cfg.get("n_samples", 4))
        keep_fraction = float(alignment_cfg.get("keep_fraction", 0.25))
        # raft_filter_and_retrain is called unchanged (same signature, same
        # internals) -- it already writes out_dir/"raft_result.json" itself,
        # so there is nothing extra to save here.
        result = raft_filter_and_retrain(
            forward_head, training_rows, cfg, device, out_dir,
            n_samples=n_samples, keep_fraction=keep_fraction,
        )
        result["generation_quality_gate"] = gate_result
        return result

    if method == "dpo":
        return dpo_train(forward_head, training_rows, cfg, device, out_dir)

    if method == "rlhf":
        raise ValueError(
            "alignment method 'rlhf' is declined, not unimplemented: per "
            "research_workspace/literature/02_alignment.md section 2, GO annotation is "
            "the opposite of RLHF's target case -- IA-weighted correctness is computable "
            "exactly from the gold label, so learning a reward model to approximate "
            "something already computable would add instability for no information gain "
            "(that doc's RLHF discussion also notes no protein-GO RLHF precedent exists; "
            "the closest analogue, RLXF, aligns to wet-lab fluorescence where no label "
            "exists at all -- not this task). See that doc section 3 before building this."
        )

    if method == "rlaif":
        raise ValueError(
            "alignment method 'rlaif' is declined, not unimplemented: per "
            "research_workspace/literature/02_alignment.md section 2, RLAIF's enabling "
            "premise -- a trustworthy automatic judge where gold labels are missing -- is "
            "exactly where this project's guardrails report negative results (InterPro2GO "
            "alone loses even to the frequency baseline, and the ortholog channel was "
            "redundant with DIAMOND); the auxiliary 'judges' already on hand are too weak "
            "or redundant to serve as an RLAIF reward source. See that doc section 3 "
            "before building this."
        )

    raise ValueError(f"unknown alignment method: {method}")
