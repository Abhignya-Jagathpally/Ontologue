"""Wrap a frozen (or LoRA-adapted) ESM2 backbone for mean-pool / per-residue embeddings.

Per research_workspace/GUARDRAILS.md and research_workspace/literature/05_architecture_novelty.md,
this module produces plain, reusable embeddings only -- no learned pooling/
routing network over residues (a dense local-evidence router over ESM2
residues lost to frozen mean-pool at every scale tested, 8M->3B). LoRA
placement follows research_workspace/literature/03_peft.md section 3
(target q,v attention projections at a fixed rank, the established ceiling
for this task; MLP/last-k placement is a separate experiment controlled via
cfg, not hardcoded here).
"""
from __future__ import annotations

import re

import torch
from transformers import AutoModel, AutoTokenizer

from pipeline.config import log

# Default LoRA placement per 03_peft.md section 3: attention q,v projections,
# rank 8 -- the best adapter-style result found on frozen ESM2 for this task.
DEFAULT_LORA_TARGET_MODULES = ["query", "value"]
DEFAULT_LORA_R = 8
DEFAULT_LORA_ALPHA = 8

# ESM2's tokenizer has no effective max_length by default (ESM uses relative
# position embeddings, not a fixed absolute limit), so a single outlier
# sequence can silently blow up attention-mask memory quadratically --
# confirmed directly: one real sequence in wanglab/gogpt-training-data is
# long enough that a batch containing it tried to allocate 118GB for its
# attention mask alone. 1022 residues (+BOS/EOS = 1024 tokens) matches the
# context ESM-1b/ESM2 were actually trained at, so this is a real modeling
# limit, not an arbitrary cutoff.
DEFAULT_MAX_SEQUENCE_LENGTH = 1022


def _count_params(module: torch.nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params) for a module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total


# The only two documented/expected categories of state-dict key mismatch when
# loading a raw ESM2 checkpoint into a plain AutoModel (encoder-only, no MLM
# head, no separate pooler head trained by this project):
#   - unexpected: lm_head.* -- ESM2 checkpoints bundle their own MLM pretraining
#     head; this project only uses the encoder for pooling, so those weights
#     are irrelevant here and never loaded.
#   - missing: pooler.dense.* -- HF's AutoModel exposes an optional
#     dense+tanh pooler head that ESM2 checkpoints never shipped weights for;
#     this project never trains or uses that separate pooler head, so its
#     absence is expected, not a real problem.
_EXPECTED_UNEXPECTED_KEY_PATTERN = re.compile(r"^lm_head\.")
_EXPECTED_MISSING_KEY_PATTERN = re.compile(r"^pooler\.dense\.")


def _assert_expected_key_mismatch(missing: list[str], unexpected: list[str], checkpoint: str) -> None:
    """Validate that any missing/unexpected state-dict keys from an ESM2
    AutoModel.from_pretrained() load are exactly the two documented, expected
    categories -- never silently accept an unknown mismatch.

    Allowed in `missing`: only keys matching ^pooler\\.dense\\. (this project
    never trains a separate HF pooler head).
    Allowed in `unexpected`: only keys matching ^lm_head\\. (ESM2's own bundled
    MLM pretraining head, irrelevant to this project's encoder-only pooling use).
    Anything else in either list raises RuntimeError, loudly, because it means
    something real (e.g. a wrong/corrupted checkpoint, or an architecture
    mismatch) is going on, not an expected/benign mismatch.
    """
    bad_missing = [k for k in missing if not _EXPECTED_MISSING_KEY_PATTERN.match(k)]
    bad_unexpected = [k for k in unexpected if not _EXPECTED_UNEXPECTED_KEY_PATTERN.match(k)]

    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"[esm_encoder] checkpoint load for '{checkpoint}' has state-dict key "
            f"mismatches outside the two documented/expected categories "
            f"(unexpected lm_head.* from ESM2's own MLM head, missing pooler.dense.* "
            f"from HF's unused optional pooler head). This is a real problem -- e.g. a "
            f"wrong/corrupted checkpoint or an architecture mismatch -- not an expected "
            f"one, so it must be loud and investigated, not silently accepted. "
            f"Unexplained missing_keys: {bad_missing}. Unexplained unexpected_keys: {bad_unexpected}."
        )

    if missing or unexpected:
        print(
            "[esm_encoder] missing/unexpected_keys are the documented/expected ESM2 "
            "pooler.dense.* (missing) + lm_head.* (unexpected) mismatch -- safe to "
            "ignore for this encoder-only use case"
        )


class EsmEncoder:
    """Wraps a HuggingFace ESM2 model + tokenizer behind mean-pool / per-residue APIs.

    Frozen by default (cfg["encoder"]["frozen"]=True). If cfg["encoder"]["peft"]
    is a dict, wraps the backbone with a `peft` LoRA adapter instead of fully
    freezing it. Never builds a learned pooling head over residues -- see
    module docstring.
    """

    def __init__(self, cfg: dict, device: torch.device):
        encoder_cfg = cfg["encoder"]
        self.checkpoint = encoder_cfg["checkpoint"]
        self.frozen = bool(encoder_cfg.get("frozen", True))
        raw_peft = encoder_cfg.get("peft")
        # Normalize goal.md / cases shorthand: peft: lora → Schmirler q,v r=8 dict
        if raw_peft is True or raw_peft == "lora":
            self.peft_cfg = {
                "r": DEFAULT_LORA_R,
                "lora_alpha": DEFAULT_LORA_ALPHA,
                "target_modules": list(DEFAULT_LORA_TARGET_MODULES),
                "lora_dropout": 0.0,
            }
        elif isinstance(raw_peft, dict):
            self.peft_cfg = dict(raw_peft)
        else:
            self.peft_cfg = None
        self.max_sequence_length = int(encoder_cfg.get("max_sequence_length", DEFAULT_MAX_SEQUENCE_LENGTH))
        self.device = device

        log("esm_encoder", f"loading tokenizer + model from checkpoint={self.checkpoint}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
            self.model, loading_info = AutoModel.from_pretrained(
                self.checkpoint, output_loading_info=True
            )
        except (OSError, ConnectionError) as e:
            print(
                f"[esm_encoder] ERROR: could not load '{self.checkpoint}' from HuggingFace Hub "
                f"(or local cache) -- {e}. This is a real failure, not a 'not implemented yet' "
                f"stage skip, so it is NOT silently faked with a placeholder encoder."
            )
            raise

        # Deliberately outside the except above: a RuntimeError raised by
        # _assert_expected_key_mismatch below is a real validation failure,
        # not a network/IO error, and must propagate -- it must not be caught
        # by the (OSError, ConnectionError) handler.
        # transformers returns missing_keys/unexpected_keys as sets (not
        # lists) as of at least transformers 5.x; sort into lists here so
        # downstream slicing/printing is deterministic and subscriptable.
        missing = sorted(loading_info.get("missing_keys", []))
        unexpected = sorted(loading_info.get("unexpected_keys", []))
        print(f"[esm_encoder] checkpoint load: {len(missing)} missing_keys, {len(unexpected)} unexpected_keys")
        if missing:
            print(f"[esm_encoder] missing_keys (sample): {missing[:10]}")
        if unexpected:
            print(f"[esm_encoder] unexpected_keys (sample): {unexpected[:10]}")
        _assert_expected_key_mismatch(missing, unexpected, self.checkpoint)

        self.hidden_dim = int(self.model.config.hidden_size)
        print(f"[esm_encoder] model loaded: checkpoint={self.checkpoint} hidden_dim={self.hidden_dim}")

        print(f"[esm_encoder] max_sequence_length={self.max_sequence_length} (truncates outlier sequences, see module docstring)")
        self.model.to(self.device)

        if self.peft_cfg:
            self._apply_lora(self.peft_cfg)
        elif self.frozen:
            for param in self.model.parameters():
                param.requires_grad = False
            trainable, total = _count_params(self.model)
            print(
                f"[esm_encoder] backbone frozen: trainable_params={trainable} total_params={total}"
            )
        else:
            trainable, total = _count_params(self.model)
            print(
                f"[esm_encoder] backbone NOT frozen (frozen=False, peft=None): "
                f"trainable_params={trainable} total_params={total}"
            )

        self.model.eval()

    def _apply_lora(self, peft_cfg: dict) -> None:
        """Wrap self.model with a `peft` LoRA adapter per 03_peft.md section 3."""
        from peft import LoraConfig, get_peft_model

        target_modules = peft_cfg.get("target_modules", DEFAULT_LORA_TARGET_MODULES)
        r = int(peft_cfg.get("r", DEFAULT_LORA_R))
        lora_alpha = int(peft_cfg.get("lora_alpha", DEFAULT_LORA_ALPHA))
        lora_dropout = float(peft_cfg.get("lora_dropout", 0.0))
        layers_to_transform = peft_cfg.get("layers_to_transform")  # e.g. last-k layers

        lora_config = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            layers_to_transform=layers_to_transform,
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_config)
        trainable, total = _count_params(self.model)
        pct = 100.0 * trainable / total if total else 0.0
        print(
            f"[esm_encoder] LoRA applied: target_modules={target_modules} r={r} "
            f"lora_alpha={lora_alpha} layers_to_transform={layers_to_transform or 'all'} "
            f"trainable_params={trainable} total_params={total} ({pct:.4f}% trainable)"
        )

    def _tokenize(self, sequences: list[str]):
        n_truncated = sum(1 for seq in sequences if len(seq) > self.max_sequence_length)
        if n_truncated:
            print(
                f"[esm_encoder] truncating {n_truncated}/{len(sequences)} sequences in this "
                f"batch to max_sequence_length={self.max_sequence_length}"
            )
        encoded = self.tokenizer(
            sequences, padding=True, truncation=True, max_length=self.max_sequence_length,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    def _forward(self, sequences: list[str], force_grad: bool = False):
        encoded = self._tokenize(sequences)
        # Frozen + no LoRA -> no_grad, unless a caller explicitly asks for
        # gradients anyway (force_grad, used by pipeline/train.py's joint
        # LoRA fine-tuning path via mean_pool(..., grad_enabled=True)).
        # Already gradient-enabled whenever LoRA (self.peft_cfg) is active,
        # regardless of force_grad -- LoRA params need backprop to train.
        use_no_grad = self.frozen and not self.peft_cfg and not force_grad
        if use_no_grad:
            with torch.no_grad():
                outputs = self.model(**encoded)
        else:
            outputs = self.model(**encoded)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)
        attention_mask = encoded["attention_mask"]  # (batch, seq_len)
        return hidden_states, attention_mask

    def mean_pool(self, sequences: list[str], grad_enabled: bool = False) -> torch.Tensor:
        """Attention-mask-weighted mean pool over the sequence dimension.

        grad_enabled: force this call to run with gradients even when the
        frozen/peft gating in `_forward` would otherwise use no_grad (used by
        pipeline/train.py's joint LoRA + mean-pool-baseline fine-tuning path).
        Defaults to False, preserving the old no-grad-when-frozen behavior
        for every other caller (static feature extraction, frozen inference).
        When self.peft_cfg is set (LoRA active), `_forward` already runs with
        gradients regardless of this flag.

        Returns (batch, hidden_dim).
        """
        hidden_states, attention_mask = self._forward(sequences, force_grad=grad_enabled)  # (batch, seq_len, hidden_dim), (batch, seq_len)
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)  # (batch, seq_len, 1)
        summed = (hidden_states * mask).sum(dim=1)  # (batch, hidden_dim)
        counts = mask.sum(dim=1).clamp(min=1e-9)  # (batch, 1)
        pooled = summed / counts  # (batch, hidden_dim)
        return pooled

    def per_residue(self, sequences: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-residue embeddings + attention mask, for auxiliary heads built elsewhere.

        Returns (hidden_states, attention_mask) of shapes (batch, seq_len, hidden_dim)
        and (batch, seq_len).
        """
        hidden_states, attention_mask = self._forward(sequences)
        return hidden_states, attention_mask

    def encode_residues(self, sequences: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-residue hidden states + attention mask, for SparseTermLocalHead
        ("STLE", pipeline/model.py) and other per-residue heads built elsewhere.
        Reuses this file's existing tokenization/truncation logic (the
        1022-residue cap documented above `DEFAULT_MAX_SEQUENCE_LENGTH`) via
        `_forward`/`per_residue` -- this is a thin, explicitly-named alias of
        `per_residue` so pipeline/train.py's per-residue training callers have
        a name that matches this head's vocabulary.

        Gradients flow through whenever self.peft_cfg is set (LoRA active) --
        `_forward` already skips `torch.no_grad()` in that case; when frozen
        with no LoRA, this runs under no_grad like any other frozen-encoder
        call (fine either way, since frozen params have requires_grad=False).

        Returns (hidden_states, attention_mask) of shapes
        (batch, seq_len, hidden_dim) and (batch, seq_len).
        """
        return self.per_residue(sequences)

    def describe(self) -> str:
        """One-line summary of checkpoint, hidden_dim, and frozen/peft/param status."""
        trainable, total = _count_params(self.model)
        if self.peft_cfg:
            status = f"peft=LoRA({self.peft_cfg})"
        elif self.frozen:
            status = "frozen=True"
        else:
            status = "frozen=False"
        return (
            f"EsmEncoder(checkpoint={self.checkpoint}, hidden_dim={self.hidden_dim}, "
            f"{status}, trainable_params={trainable}, total_params={total})"
        )


def build_encoder(cfg: dict, device: torch.device) -> EsmEncoder:
    """Factory used by main.py Stage 4. Lets real OSError/RuntimeError propagate
    (not caught as ImportError) so a Hub/load failure is visible, not faked."""
    log("esm_encoder", "building EsmEncoder")
    encoder = EsmEncoder(cfg, device)
    print(f"[esm_encoder] {encoder.describe()}")
    return encoder
