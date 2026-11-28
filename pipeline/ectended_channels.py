"""ectended_Data_Table.txt channels — aux only, with pre-registered kill tests.

§1 Contacts  — residue contact maps from structures/shards (AUX loss, not bolted feature)
§2 Conservation — MMseqs2 MSA column entropy → residue weights / aux target
§3 Sites — ACT_SITE / BINDING spans as masked site-prediction aux (unannotated ≠ negative)

GUARDRAILS: bolted contact *features* had no signal. This module only exposes
aux tensors + shuffle controls. Metric path must keep kill-test evidence before
claiming lift.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pipeline.config import log
from pipeline.data_loading import DataBundle, Split


KILL_DELTA = 0.005  # pre-registered min IA-Fw lift vs matched baseline to keep a channel


def conservation_from_sites(split: Split) -> List[Optional[np.ndarray]]:
    """Weak §2 seed: UniProt conserved_site spans → {0,1} residue mask (length L).

    Real MSA conservation is built by `build_msa_conservation` when hits exist.
    """
    out: List[Optional[np.ndarray]] = []
    for i, seq in enumerate(split.sequences):
        L = len(seq)
        sites = (split.sites or [None])[i] or {}
        spans = sites.get("conserved_site") or []
        if not spans:
            out.append(None)
            continue
        arr = np.zeros(L, np.float32)
        for start, end in spans:
            a = max(0, start - 1)
            b = min(L, end)
            if a < b:
                arr[a:b] = 1.0
        out.append(arr)
    n = sum(1 for x in out if x is not None)
    print(f"[ectended] {split.name}: conserved_site seed on {n}/{len(split)} proteins")
    return out


def build_msa_conservation(
    cfg: dict,
    bundle: DataBundle,
    hb,
    *,
    min_pident: float = 30.0,
) -> Dict[str, np.ndarray]:
    """§2: reuse HomologyBundle.conservation if present (MMseqs aligned columns)."""
    cons = getattr(hb, "conservation", None) or {}
    n = sum(1 for v in cons.values() if v is not None and float(np.max(v)) > 0)
    print(f"[ectended] MSA/homology conservation vectors with signal: {n}")
    meta = {
        "channel": "conservation",
        "source": "homology_bundle.conservation",
        "n_with_signal": n,
        "kill_delta": KILL_DELTA,
        "role": "aux_or_attention_weight",
    }
    cache = Path(cfg["data"]["cache_root"]) / f"ectended_cons_{bundle.meta['cache_key']}"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "conservation_meta.json").write_text(json.dumps(meta, indent=2))
    return dict(cons)


def site_targets(split: Split, kinds: Tuple[str, ...] = ("ACT_SITE", "BINDING")) -> List[Optional[np.ndarray]]:
    """§3: multi-kind residue masks; None = no annotation (do not treat as negative)."""
    out: List[Optional[np.ndarray]] = []
    for i, seq in enumerate(split.sequences):
        L = len(seq)
        sites = (split.sites or [None])[i] or {}
        any_span = False
        arr = np.zeros((L, len(kinds)), np.float32)
        for k, kind in enumerate(kinds):
            for start, end in sites.get(kind) or []:
                a = max(0, start - 1)
                b = min(L, end)
                if a < b:
                    arr[a:b, k] = 1.0
                    any_span = True
        out.append(arr if any_span else None)
    n = sum(1 for x in out if x is not None)
    print(f"[ectended] {split.name}: site aux labels on {n}/{len(split)} "
          f"(kinds={list(kinds)}; unannotated=None not 0)")
    return out


def shuffle_control(arr: np.ndarray, seed: int = 0) -> np.ndarray:
    """Null control for kill tests — permute residues within each protein row."""
    rng = np.random.default_rng(seed)
    out = arr.copy()
    if out.ndim == 1:
        rng.shuffle(out)
    else:
        for j in range(out.shape[1]):
            rng.shuffle(out[:, j])
    return out


def write_kill_test_stub(cfg: dict, channel: str, delta: float, passed: bool, note: str) -> Path:
    out_dir = Path(cfg["train"]["output_dir"]) / "ectended_kill_tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{channel}.json"
    path.write_text(json.dumps({
        "channel": channel,
        "delta_ia_fw": delta,
        "kill_delta": KILL_DELTA,
        "passed": passed,
        "note": note,
    }, indent=2))
    log("ectended", f"kill-test stub {path} passed={passed}")
    return path


def register_pending_kill_tests(cfg: dict) -> None:
    """Pre-register kill tests before any claim (plan Phase C)."""
    for ch, note in (
        ("contacts", "aux contact head vs GO-only; drop if ΔIA-Fw < kill_delta "
         "(GUARDRAILS: bolted contact feature previously no signal)"),
        ("conservation", "MSA conservation aux/weight vs matched baseline"),
        ("sites", "site aux loss; unannotated≠negative; never eval-feature leak"),
    ):
        write_kill_test_stub(cfg, ch, delta=0.0, passed=False, note=f"PENDING: {note}")
