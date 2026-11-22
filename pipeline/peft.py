"""Decoder-side PEFT wrappers for the flan-t5-small instruction head.

This is the DECODER/HEAD side of parameter-efficient fine-tuning. The
ENCODER side (LoRA on ESM2) is a separate concern, consumed inside
pipeline/esm_encoder.py from cfg["encoder"]["peft"] -- not handled here.

Per research_workspace/literature/03_peft.md section 3, the two axes worth
testing on the decoder that neither prior repo (PFA, Ontologue-PK) ever
tried are prefix-tuning and prompt-tuning: both are input-space
interventions (no backbone weight is touched), which is mechanistically
distinct from every LoRA/adapter variant GUARDRAILS.md already ran to its
ceiling. We lean on the HF `peft` library (PrefixTuningConfig /
PromptTuningConfig + get_peft_model) rather than hand-rolling either, since
that library already matches the paper mechanics and reports clean
trainable-param counts.
"""
from __future__ import annotations

from typing import Optional, Tuple

from peft import PeftModel, PrefixTuningConfig, PromptTuningConfig, TaskType, get_peft_model

from pipeline.config import log

DEFAULT_NUM_VIRTUAL_TOKENS = 20


def count_trainable_params(model) -> Tuple[int, int]:
    """Return (trainable_params, total_params) for any nn.Module."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


class PrefixTuningWrapper:
    """Prepends trainable continuous key/value prefixes to every decoder
    layer's attention (Li & Liang, 2021 / P-Tuning-v2-style), with the
    flan-t5-small backbone fully frozen.
    """

    def __init__(self, base_model, num_virtual_tokens: int = DEFAULT_NUM_VIRTUAL_TOKENS):
        config = PrefixTuningConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            num_virtual_tokens=num_virtual_tokens,
        )
        self.model: PeftModel = get_peft_model(base_model, config)
        trainable, total = count_trainable_params(self.model)
        print(
            f"[peft] PrefixTuningWrapper applied: num_virtual_tokens={num_virtual_tokens}, "
            f"trainable={trainable:,} / total={total:,} ({100 * trainable / total:.3f}%)"
        )

    def forward(self, *args, **kwargs):
        """Delegate to the wrapped peft model (kept nn.Module-shaped)."""
        return self.model(*args, **kwargs)


class PromptTuningWrapper:
    """Prepends trainable "soft token" embeddings to the input sequence only
    (Lester et al., 2021), the lighter-weight sibling of prefix-tuning --
    no per-layer intervention, flan-t5-small backbone fully frozen.
    """

    def __init__(self, base_model, num_virtual_tokens: int = DEFAULT_NUM_VIRTUAL_TOKENS):
        config = PromptTuningConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            num_virtual_tokens=num_virtual_tokens,
        )
        self.model: PeftModel = get_peft_model(base_model, config)
        trainable, total = count_trainable_params(self.model)
        print(
            f"[peft] PromptTuningWrapper applied: num_virtual_tokens={num_virtual_tokens}, "
            f"trainable={trainable:,} / total={total:,} ({100 * trainable / total:.3f}%)"
        )

    def forward(self, *args, **kwargs):
        """Delegate to the wrapped peft model (kept nn.Module-shaped)."""
        return self.model(*args, **kwargs)


def apply_peft(decoder_model, cfg: dict):
    """Factory/glue: read cfg["model"]["peft"] and return the (possibly
    PEFT-wrapped) decoder model.

    Expected shape: {"method": "prefix"|"prompt", "num_virtual_tokens": int}
    or None/absent for no decoder-side PEFT (full/frozen decoder as given).
    Deliberately excludes LoRA/adapter/QLoRA here: GUARDRAILS.md already
    ran that family to its ceiling on the encoder side, and 03_peft.md
    singles out prefix/prompt-tuning as the genuinely untested decoder axis
    for this project.
    """
    peft_cfg: Optional[dict] = (cfg.get("model", {}) or {}).get("peft")
    if not peft_cfg:
        trainable, total = count_trainable_params(decoder_model)
        log("peft", f"no decoder-side PEFT configured -- decoder left as-is "
                     f"(trainable={trainable:,} / total={total:,})")
        return decoder_model

    method = peft_cfg.get("method")
    num_virtual_tokens = int(peft_cfg.get("num_virtual_tokens", DEFAULT_NUM_VIRTUAL_TOKENS))
    log("peft", f"applying decoder-side PEFT method={method!r} (num_virtual_tokens={num_virtual_tokens})")

    if method == "prefix":
        wrapper = PrefixTuningWrapper(decoder_model, num_virtual_tokens=num_virtual_tokens)
        return wrapper.model
    if method == "prompt":
        wrapper = PromptTuningWrapper(decoder_model, num_virtual_tokens=num_virtual_tokens)
        return wrapper.model

    raise ValueError(f"unknown decoder PEFT method: {method!r} (expected 'prefix' or 'prompt')")
