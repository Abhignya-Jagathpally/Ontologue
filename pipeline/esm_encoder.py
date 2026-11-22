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
        self.peft_cfg = encoder_cfg.get("peft")
        self.max_sequence_length = int(encoder_cfg.get("max_sequence_length", DEFAULT_MAX_SEQUENCE_LENGTH))
        self.device = device

        log("esm_encoder", f"loading tokenizer + model from checkpoint={self.checkpoint}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
            self.model = AutoModel.from_pretrained(self.checkpoint)
        except (OSError, ConnectionError) as e:
            print(
                f"[esm_encoder] ERROR: could not load '{self.checkpoint}' from HuggingFace Hub "
                f"(or local cache) -- {e}. This is a real failure, not a 'not implemented yet' "
                f"stage skip, so it is NOT silently faked with a placeholder encoder."
            )
            raise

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

    def _forward(self, sequences: list[str]):
        encoded = self._tokenize(sequences)
        if self.frozen and not self.peft_cfg:
            with torch.no_grad():
                outputs = self.model(**encoded)
        else:
            outputs = self.model(**encoded)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)
        attention_mask = encoded["attention_mask"]  # (batch, seq_len)
        return hidden_states, attention_mask

    def mean_pool(self, sequences: list[str]) -> torch.Tensor:
        """Attention-mask-weighted mean pool over the sequence dimension.

        Returns (batch, hidden_dim).
        """
        hidden_states, attention_mask = self._forward(sequences)  # (batch, seq_len, hidden_dim), (batch, seq_len)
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
