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

goal.md also names a fourth decoder-side technique: Pfeiffer-style
bottleneck adapters. HF's `peft` package has no vanilla Houlsby/Pfeiffer
adapter implementation built in, and pulling in a new heavy dependency
(`adapter-transformers`) isn't worth it for one small module, so that one
technique is hand-rolled below (`AdapterModule` / `_insert_adapters`)
instead of going through `get_peft_model`.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch.nn as nn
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


class AdapterModule(nn.Module):
    """Pfeiffer-style bottleneck adapter: down-project -> nonlinearity ->
    up-project, added back to the input as a residual (Pfeiffer et al.,
    2020 / Houlsby et al., 2019 placement). `up_proj` is zero-initialized
    so the adapter starts as a near-identity no-op -- the standard
    adapter init trick that keeps the pretrained flan-t5-small backbone's
    behavior intact at step 0, before any adapter training has happened.
    """

    def __init__(self, hidden_dim: int, bottleneck_dim: int = 64):
        super().__init__()
        self.down_proj = nn.Linear(hidden_dim, bottleneck_dim)
        self.nonlin = nn.GELU()
        self.up_proj = nn.Linear(bottleneck_dim, hidden_dim)
        nn.init.zeros_(self.up_proj.weight)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        return x + self.up_proj(self.nonlin(self.down_proj(x)))


def _insert_adapters(base_model, bottleneck_dim: int = 64) -> List[AdapterModule]:
    """Freeze the entire flan-t5-small backbone, then register one
    AdapterModule per decoder block via a forward hook on that block's FFN
    sub-layer (`block.layer[-1]`, T5's T5LayerFF -- which already applies
    its own internal residual add, so hooking its output inserts the
    adapter right after the standard FFN+residual, per Pfeiffer placement).

    `base_model` is the same HF seq2seq object (AutoModelForSeq2SeqLM,
    e.g. T5ForConditionalGeneration) that PrefixTuningWrapper/
    PromptTuningWrapper above hand to `get_peft_model` -- its decoder
    blocks live at `base_model.decoder.block` (a ModuleList of T5Block).

    Freeze-then-insert order matters: freezing first means every backbone
    parameter defaults to requires_grad=False, and only the freshly
    created AdapterModule parameters (created after the freeze loop, so
    they keep nn.Linear's default requires_grad=True) end up trainable.

    Returns the list of created AdapterModule instances so the caller can
    attach them to the model (e.g. as an nn.ModuleList attribute, so
    `base_model.parameters()`/`state_dict()` pick them up for the
    optimizer and for checkpointing).
    """
    for p in base_model.parameters():
        p.requires_grad = False

    decoder_blocks = base_model.decoder.block
    hidden_dim = base_model.config.d_model

    adapters: List[AdapterModule] = []
    for block in decoder_blocks:
        adapter = AdapterModule(hidden_dim, bottleneck_dim=bottleneck_dim)
        ffn_sublayer = block.layer[-1]

        def _adapter_hook(module, inputs, output, _adapter=adapter):
            return _adapter(output)

        ffn_sublayer.register_forward_hook(_adapter_hook)
        adapters.append(adapter)

    # Register as a submodule so the new (trainable) adapter parameters are
    # captured by base_model.parameters()/state_dict() -- same reasoning as
    # PEFT's own virtual-token embeddings being part of the wrapped model.
    base_model.decoder_adapters = nn.ModuleList(adapters)

    trainable, total = count_trainable_params(base_model)
    print(
        f"[peft] AdapterModule inserted on {len(adapters)} decoder blocks: "
        f"bottleneck_dim={bottleneck_dim}, trainable={trainable:,} / total={total:,} "
        f"({100 * trainable / total:.3f}%)"
    )
    return adapters


def apply_peft(decoder_model, cfg: dict):
    """Factory/glue: read cfg["model"]["peft"] and return the (possibly
    PEFT-wrapped) decoder model.

    Expected shape: {"method": "prefix"|"prompt"|"adapter", ...} or
    None/absent for no decoder-side PEFT (full/frozen decoder as given).
    "prefix"/"prompt" read "num_virtual_tokens"; "adapter" reads
    "bottleneck_dim" (default 64) and hand-rolls Pfeiffer-style bottleneck
    adapters via `_insert_adapters` (see module docstring for why this one
    isn't routed through HF `peft`'s `get_peft_model`). LoRA on the
    encoder side (ESM2) is a separate concern handled by
    pipeline/esm_encoder.py, not here.
    """
    peft_cfg: Optional[dict] = (cfg.get("model", {}) or {}).get("peft")
    if not peft_cfg:
        trainable, total = count_trainable_params(decoder_model)
        log("peft", f"no decoder-side PEFT configured -- decoder left as-is "
                     f"(trainable={trainable:,} / total={total:,})")
        return decoder_model

    method = peft_cfg.get("method")
    log("peft", f"applying decoder-side PEFT method={method!r}")

    if method == "prefix":
        num_virtual_tokens = int(peft_cfg.get("num_virtual_tokens", DEFAULT_NUM_VIRTUAL_TOKENS))
        wrapper = PrefixTuningWrapper(decoder_model, num_virtual_tokens=num_virtual_tokens)
        return wrapper.model
    if method == "prompt":
        num_virtual_tokens = int(peft_cfg.get("num_virtual_tokens", DEFAULT_NUM_VIRTUAL_TOKENS))
        wrapper = PromptTuningWrapper(decoder_model, num_virtual_tokens=num_virtual_tokens)
        return wrapper.model
    if method == "adapter":
        bottleneck_dim = int(peft_cfg.get("bottleneck_dim", 64))
        _insert_adapters(decoder_model, bottleneck_dim=bottleneck_dim)
        return decoder_model

    raise ValueError(f"unknown decoder PEFT method: {method!r} (expected 'prefix', 'prompt', or 'adapter')")
