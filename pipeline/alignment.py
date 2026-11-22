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

Wiring status: this module is NOT called from main.py's default 9-stage flow
and is not imported by anything else in pipeline/ -- it is an optional stage
meant to be invoked explicitly by a future training script/wave, once RAFT's
real prerequisites exist. As of this writing, `pipeline/train.py` (which
would produce a trained `forward_head` and real raw training rows) does not
exist yet in this repo -- main.py's stage 6 import of
`pipeline.train.run_training` fails and is skipped. `build_model` (pipeline/
model.py) does construct a `ForwardHead`, but only with the base
google/flan-t5-small decoder weights (+ untrained PEFT adapter, if
configured) -- it has never seen a single supervised gradient step. Running
`raft_filter_and_retrain` today is mechanically possible (verified below with
a synthetic ForwardHead + fake rows) but is not yet scientifically meaningful:
RAFT is meant to sharpen an already-SFT'd policy, not bootstrap one from
scratch. Re-check this note once pipeline/train.py lands.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from pipeline.config import log
from pipeline.instruction_formatting import parse_go_response

DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_BASE_TEMPERATURE = 0.8
DEFAULT_LR = 1.0e-4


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
    encoded = forward_head.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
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
    batch_size = int(alignment_cfg.get("batch_size", train_cfg.get("batch_size", 8)))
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
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        encoded = {k: v.to(device) for k, v in encoded.items()}  # (batch, src_len)

        label_encoding = tokenizer(target_texts, return_tensors="pt", padding=True, truncation=True)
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
