"""Post-training int8 quantization (PTQ) for the frozen ESM2 encoder.

Per research_workspace/literature/04_quant_pruning.md section 3: quantization
is NOT a near-term accuracy/latency lever for Phase I -- there is plenty of
VRAM on the 2x H100 96GB GPUs, and the GUARDRAILS.md capacity-ladder finding
(8M->3B ESM2 barely moves the MP-vs-PK ranking) suggests compression is
similarly unlikely to change which architecture wins. It IS worth doing now
for two purely operational reasons (section 3/4): (a) disk savings on cached
capacity-ladder checkpoints -- the home disk is nearly full, large storage
lives on /mnt/storage, see scripts/env.sh -- and (b) cheaper/faster embedding
extraction during capacity-ladder sweeps, which is friendlier to other users
sharing the GPUs.

Only PTQ (int8, LLM.int8()-style, via bitsandbytes) is implemented here.
QAT (needs a full retrain pass -- not worth it without a latency-bound Phase
II serving target) and GPTQ/AWQ's heavier one-shot calibration machinery
(marginal gain over int8 on a frozen encoder, and built/validated for
decoder-only causal LMs -- section 5 flags their layer-wise reconstruction
assumptions as untested on ESM2's bidirectional encoder) are both explicitly
deferred per 04_quant_pruning.md section 4. Neither is implemented here.

This module is not wired into main.py's 9-stage flow -- it is a standalone
utility meant to be called against an already-built EsmEncoder (see
pipeline/esm_encoder.py), e.g. right before a capacity-ladder embedding
sweep, once that sweep is actually wired up.

Implementation note on *how* the int8 swap is done, since it matters for
reproducing this: the "clean" path -- transformers.integrations.bitsandbytes.
replace_with_bnb_linear, the helper HF's own from_pretrained(load_in_8bit=True)
uses internally -- allocates replacement Linear8bitLt modules on the meta
device and errors with "Cannot copy out of meta tensor; no data!" when you
try to move them to cuda, because it is built for the flow where quantized
weights get streamed in from a checkpoint afterward, not for retrofitting an
already-loaded model's real in-memory weights. That path does not apply
cleanly here, since EsmEncoder (pipeline/esm_encoder.py) already loads the
model once via AutoModel.from_pretrained before this module ever sees it and
re-downloading/re-loading it just to quantize would defeat the point. The
fallback used below -- manually swapping each nn.Linear for a
bitsandbytes.nn.Linear8bitLt(has_fp16_weights=False) and copying the existing
weight/bias tensors in directly, then moving the module to cuda -- is
bitsandbytes' own supported in-place-quantization pattern (predates the HF
integration) and was confirmed working end-to-end against a real EsmEncoder
in this session, including a forward pass and a cosine-similarity check
against the unquantized embeddings.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

from pipeline.config import log

# LLM.int8() default outlier threshold (Dettmers et al., 2022) -- activations
# whose magnitude exceeds this are kept in fp16 instead of quantized, which is
# what makes int8 PTQ match fp16 accuracy without retraining.
DEFAULT_OUTLIER_THRESHOLD = 6.0

# A handful of sequences for the post-quantization embedding sanity check --
# not a benchmark (see GUARDRAILS.md: any real accuracy claim must be
# validated against the frozen mean-pool + TRIV-3 baseline on real eval
# metrics, not assumed from a geometry check like this one). Two real,
# well-known short peptides plus two synthetic amino-acid strings for length
# diversity, so the check covers more than one sequence length.
SANITY_CHECK_SEQUENCES = [
    "FVNQHLCGSHLVEALYLVCGERGFFYTPKA",  # insulin B-chain, 30 aa (real, well-known)
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",  # ubiquitin, 76 aa (real, well-known)
    "MSTNPKPQRVLADEFGHIKLMNPQRSTVWYMSTNPKPQRVLADEFGHIKLMNPQRSTVWY",  # synthetic, 61 aa, valid-alphabet filler
    "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",  # synthetic, 80 aa, valid-alphabet filler
]


def _replace_linear_with_int8(module: nn.Module, threshold: float = DEFAULT_OUTLIER_THRESHOLD) -> Tuple[int, int]:
    """Recursively swap nn.Linear submodules for bitsandbytes Linear8bitLt, in place.

    Copies each original layer's weight/bias tensors into the replacement
    before swapping it in, so no retraining/recalibration is needed -- this
    is pure PTQ. Returns (num_replaced, num_skipped); a layer is skipped (left
    as fp32) if the swap itself raises, so one odd-shaped layer can't crash
    the whole pass.
    """
    import bitsandbytes as bnb

    num_replaced, num_skipped = 0, 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            try:
                new_linear = bnb.nn.Linear8bitLt(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    has_fp16_weights=False,
                    threshold=threshold,
                )
                new_linear.weight.data = child.weight.data.clone()
                if child.bias is not None:
                    new_linear.bias.data = child.bias.data.clone()
                setattr(module, name, new_linear)
                num_replaced += 1
            except Exception as e:
                print(f"[quantization] WARNING: could not quantize layer '{name}' ({child}) -- left as fp32: {e}")
                num_skipped += 1
        else:
            sub_replaced, sub_skipped = _replace_linear_with_int8(child, threshold)
            num_replaced += sub_replaced
            num_skipped += sub_skipped
    return num_replaced, num_skipped


def _mean_pool_with_model(model: nn.Module, tokenizer, sequences: list, device: torch.device) -> torch.Tensor:
    """Attention-mask-weighted mean pool against an arbitrary model/tokenizer pair.

    Mirrors EsmEncoder._forward + mean_pool (pipeline/esm_encoder.py) exactly,
    so the quantized copy of encoder.model can be probed the same way without
    modifying esm_encoder.py itself. Returns (batch, hidden_dim).
    """
    encoded = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt")
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded)
    hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)
    attention_mask = encoded["attention_mask"]  # (batch, seq_len)
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)  # (batch, seq_len, 1)
    summed = (hidden_states * mask).sum(dim=1)  # (batch, hidden_dim)
    counts = mask.sum(dim=1).clamp(min=1e-9)  # (batch, 1)
    pooled = summed / counts  # (batch, hidden_dim)
    return pooled


def quantize_encoder_ptq(encoder, cfg: dict, out_dir) -> dict:
    """Apply int8 PTQ to a copy of a frozen EsmEncoder's linear layers.

    Does NOT mutate `encoder` in place -- quantizes a deep copy of
    encoder.model, so the caller keeps an untouched full-precision encoder.
    Saves both the original and quantized encoder.model state_dicts under
    out_dir and compares their on-disk size (the concrete "disk savings"
    evidence 04_quant_pruning.md section 3 asks for), then sanity-checks
    embedding geometry by comparing mean-pooled embeddings for a handful of
    sequences before/after quantization via cosine similarity (the open
    question in section 5: does int8 PTQ distort ESM2 embedding geometry).

    cfg is accepted for interface consistency with the rest of pipeline/
    (e.g. a future cfg["encoder"]["quantize"] flag) but is not read yet --
    threshold/sequences are the module-level defaults above.

    Returns a summary dict with original/quantized sizes, the size reduction
    ratio, and the embedding-similarity sanity check values.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "quantize_encoder_ptq requires a CUDA device -- bitsandbytes int8 "
            "matmul (Linear8bitLt) only runs on GPU. No CUDA device visible here."
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log("quantization", f"starting PTQ int8 quantization, out_dir={out_dir}")
    print(f"[quantization] encoder before quantization: {encoder.describe()}")

    # Embed the sanity-check sequences with the ORIGINAL encoder first --
    # encoder itself is never mutated by this function.
    with torch.no_grad():
        original_embeddings = encoder.mean_pool(SANITY_CHECK_SEQUENCES)  # (n, hidden_dim)
    print(f"[quantization] original mean-pool embeddings: shape={tuple(original_embeddings.shape)}")

    # Save the original state_dict for a concrete on-disk size comparison.
    original_path = out_dir / "encoder_original_fp.pt"
    torch.save(encoder.model.state_dict(), original_path)
    original_size = os.path.getsize(original_path)
    print(f"[quantization] saved original state_dict -> {original_path} ({original_size:,} bytes)")

    # Quantize a deep copy so encoder.model is left untouched.
    log("quantization", "deep-copying encoder.model before quantizing")
    quantized_model = copy.deepcopy(encoder.model)

    log(
        "quantization",
        f"replacing nn.Linear submodules with bnb.nn.Linear8bitLt (threshold={DEFAULT_OUTLIER_THRESHOLD})",
    )
    num_replaced, num_skipped = _replace_linear_with_int8(quantized_model)
    print(f"[quantization] replaced {num_replaced} linear layers with int8, skipped {num_skipped}")

    quantized_model = quantized_model.to(encoder.device)
    quantized_model.eval()

    quantized_embeddings = _mean_pool_with_model(
        quantized_model, encoder.tokenizer, SANITY_CHECK_SEQUENCES, encoder.device
    )  # (n, hidden_dim)
    print(f"[quantization] quantized mean-pool embeddings: shape={tuple(quantized_embeddings.shape)}")

    # Save the quantized state_dict for the disk-size comparison.
    quantized_path = out_dir / "encoder_int8_quantized.pt"
    torch.save(quantized_model.state_dict(), quantized_path)
    quantized_size = os.path.getsize(quantized_path)
    print(f"[quantization] saved quantized state_dict -> {quantized_path} ({quantized_size:,} bytes)")

    size_reduction_ratio = original_size / quantized_size if quantized_size else float("inf")
    print(
        f"[quantization] disk size: original={original_size:,} bytes, "
        f"quantized={quantized_size:,} bytes, reduction_ratio={size_reduction_ratio:.2f}x"
    )

    # Per-sequence cosine similarity between original and quantized mean-pool
    # embeddings -- the geometry sanity check, not an accuracy claim.
    cos = torch.nn.functional.cosine_similarity(
        original_embeddings.float(), quantized_embeddings.float().to(original_embeddings.device), dim=-1
    )  # (n,)
    mean_cosine_similarity = float(cos.mean().item())
    min_cosine_similarity = float(cos.min().item())
    print(
        f"[quantization] embedding sanity check: mean_cosine_similarity={mean_cosine_similarity:.6f}, "
        f"min_cosine_similarity={min_cosine_similarity:.6f}, per_sequence={[round(c, 4) for c in cos.tolist()]}"
    )
    print(
        "[quantization] NOTE: this is a geometry sanity check only -- per GUARDRAILS.md discipline, "
        "any claim that quantized embeddings are 'good enough' must still be validated against the "
        "frozen mean-pool + TRIV-3 baseline on real Fmax/IA metrics, not assumed from cosine similarity alone."
    )

    summary = {
        "original_size_bytes": original_size,
        "quantized_size_bytes": quantized_size,
        "size_reduction_ratio": size_reduction_ratio,
        "num_layers_quantized": num_replaced,
        "num_layers_skipped": num_skipped,
        "mean_cosine_similarity": mean_cosine_similarity,
        "min_cosine_similarity": min_cosine_similarity,
        "original_state_dict_path": str(original_path),
        "quantized_state_dict_path": str(quantized_path),
    }
    log("quantization", f"PTQ complete: {summary}")
    return summary
