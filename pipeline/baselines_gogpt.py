"""GO-GPT / BioReason-Pro baseline comparison -- re-flattened orchestration only.

Per the plan, this module reuses the ORCHESTRATION LOGIC of the prior repo's
cafa6.prepare_gogpt / cafa6.bench_gogpt / benchmarks/gogpt_eval.py (download
GO-GPT's released checkpoint -> run its own generation -> score per identity
bin), re-expressed in this repo's flat-function, print-banner style. It does
NOT re-derive the ESM2-3B layer-30 KV-cache beam/greedy decoding internals
those files hand-rolled (install_protein_cache/_protein_stream/_go_stream in
benchmarks/gogpt_eval.py) -- that is real, already-working generation code
tied to one specific checkpoint's custom architecture, not something to
reimplement from a description.

Investigation done before writing this file (2026-11-22), so the next reader
does not have to redo it:
  * No PyPI package named "gogpt" exists. `pip index versions gogpt` and
    `pip download gogpt` both fail with "No matching distribution found",
    and https://pypi.org/pypi/gogpt/json returns 404. `pip show gogpt` /
    `python -c "import gogpt"` also fail in this environment -- it is not
    installed here either.
  * The HuggingFace repo `wanglab/gogpt` is NOT a standard transformers
    checkpoint. Its file list (checked via the HF Hub) is: .gitattributes,
    README.md, config.yaml, go_tokenizer.json, model.ckpt (3.18GB, lfs),
    organism_list.txt, organism_mapper.json, tokenizer_info.json. There is
    no config.json, no *.safetensors/pytorch_model.bin, and no auto_map --
    so `AutoModelForCausalLM.from_pretrained("wanglab/gogpt", ...)` (with or
    without trust_remote_code) has nothing to load; this is confirmed by the
    file listing, and the attempt below still tries it live rather than
    assuming, in case the repo is ever updated to ship a transformers-format
    checkpoint. model.ckpt is a raw PyTorch-Lightning-style state dict for a
    custom ESM2-3B + 12-layer prefix-causal-attention GPT decoder (~3.2B
    params total); the model card's own README says to use the GitHub repo.
  * The only real, working loader for these weights is
    `gogpt.inference.GOGPTPredictor.from_pretrained("wanglab/gogpt")`, which
    lives in github.com/bowang-lab/BioReason-Pro's `gogpt/` subtree (found
    checked out at
    /home/aj0486@students.ad.unt.edu/PFA/cafa6/external/BioReason-Pro-github/gogpt/src/gogpt
    in a sibling repo). It is a plain Python package (no setup.py/
    pyproject.toml of its own) -- never pip-installable, only usable from a
    source checkout on sys.path.
  * UPDATE (2026-11-22, same day): per instruction, that source has now been
    vendored verbatim (`cp -r`, Python files only, no checkpoint) into this
    repo at vendor/gogpt/gogpt/ -- see vendor/gogpt/README_VENDORED.md.
    load_gogpt_predictor() below adds a third attempt, `_try_vendored_gogpt`,
    that puts vendor/gogpt/ on sys.path and imports
    `gogpt.inference.GOGPTPredictor` from there. This was tried live:
    importing it works (verified with `from_pretrained`'s HF Hub download of
    model.ckpt/config.yaml/go_tokenizer.json/organism_mapper.json/
    tokenizer_info.json), but gogpt/__init__.py eagerly imports
    gogpt.models.gogpt_lightning, which requires `pytorch_lightning` -- not
    installed in this environment and not needed for inference (only
    GOGPTPredictor + gogpt.models.gogpt + gogpt.config.model_config are
    actually used). `_try_vendored_gogpt` works around this by registering a
    bare namespace-package stub for `gogpt` in sys.modules before importing
    `gogpt.inference`, so the real (eager) gogpt/__init__.py never executes
    -- this keeps the vendored source byte-for-byte untouched. See
    load_gogpt_predictor()'s docstring and the live-run notes below attempt 3
    for what was actually observed when run end-to-end in this environment
    (short answer: it got all the way to downloading GO-GPT's own weights
    and ESM2-3B successfully, then needed enough free disk / HF cache
    redirected off the (near-full) root filesystem -- see HF_HOME note).
  * Conclusion: as of the original investigation, in THIS environment, no
    loadable GO-GPT predictor was available via pip or a transformers-format
    Hub checkpoint. load_gogpt_predictor() below still makes those two real
    attempts first (so it will transparently start working if the `gogpt`
    package is ever `pip install`-ed, or if wanglab/gogpt ever ships a
    transformers-compatible checkpoint), then the vendored-source attempt
    above, and otherwise raises GoGptUnavailableError with all three failure
    reasons, rather than fabricating scores.

Flat function module (no classes besides the one exception type) -- see
pipeline/config.py and pipeline/evaluate.py for the style this project
follows. Every meaningful step prints a "[baselines_gogpt] ..." banner line.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from pipeline.config import log
from pipeline.evaluate import binarize_go_ids

# Repo root (this file lives at <repo_root>/pipeline/baselines_gogpt.py), used
# to locate the vendored `gogpt` source at <repo_root>/vendor/gogpt/.
REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_GOGPT_SRC = REPO_ROOT / "vendor" / "gogpt"

# HuggingFace Hub repo id for the released GO-GPT checkpoint (wanglab/gogpt).
GOGPT_HF_REPO_ID = "wanglab/gogpt"

# Identity-bin label convention already emitted by pipeline/data_preprocessing.py
# (configs/base.yaml: data.split.identity_bins) -- reused verbatim here, not
# reinvented. score_gogpt_baseline() does not validate against this list (the
# caller may pass any subset/ordering); it is documented here for reference.
IDENTITY_BIN_LABELS = ("lt30", "30_50", "50_80", "ge80", "no_hit")


class GoGptUnavailableError(Exception):
    """Raised by load_gogpt_predictor() when no real, runnable GO-GPT
    predictor could be loaded in this environment -- neither a pip package
    nor a working HuggingFace checkpoint. Carries the exact reasons so the
    caller (a later wave's main.py) can print them and skip this baseline
    loudly, rather than this module silently faking a predictor."""


# ---------------------------------------------------------------------------
# Predictor loading
# ---------------------------------------------------------------------------

def _try_installed_gogpt_package(repo_id: str, device) -> tuple[Optional[Callable], str]:
    """Attempt 1: a pip-installed (or otherwise sys.path-importable) `gogpt`
    package exposing GOGPTPredictor.from_pretrained, per the prior repo's
    benchmarks/gogpt_eval.py:load_predictor(). Returns (predict_fn, reason);
    predict_fn is None on failure and reason explains why."""
    if importlib.util.find_spec("gogpt") is None:
        return None, (
            "no `gogpt` package importable on sys.path (no PyPI package named "
            "`gogpt` exists -- confirmed via `pip index versions gogpt` / "
            "https://pypi.org/pypi/gogpt/json -- and none is vendored or "
            "pip-installed in this environment)"
        )
    try:
        from gogpt import GOGPTPredictor  # type: ignore
    except Exception as exc:  # pragma: no cover -- exercised only if gogpt appears
        return None, f"`gogpt` is importable but `from gogpt import GOGPTPredictor` failed: {exc!r}"
    try:
        print(f"[baselines_gogpt] `gogpt` package found -- loading GOGPTPredictor.from_pretrained({repo_id!r})")
        predictor = GOGPTPredictor.from_pretrained(repo_id, device=str(device), verbose=True)
    except Exception as exc:  # pragma: no cover -- exercised only if gogpt appears
        return None, f"GOGPTPredictor.from_pretrained({repo_id!r}) raised: {exc!r}"

    def predict_fn(sequences: list) -> list:
        out = []
        for i, seq in enumerate(sequences):
            result = predictor.predict(sequence=seq, organism="Unknown")
            terms = list(result.get("MF", [])) + list(result.get("BP", [])) + list(result.get("CC", []))
            out.append(terms)
            if (i + 1) % 25 == 0 or (i + 1) == len(sequences):
                print(f"[baselines_gogpt]   gogpt predict: {i + 1}/{len(sequences)} proteins done")
        return out

    return predict_fn, "loaded via installed `gogpt` package"


def _try_hf_automodel(repo_id: str, device) -> tuple[Optional[Callable], str]:
    """Attempt 2: a standard transformers AutoModelForCausalLM load (with
    trust_remote_code, in case the Hub repo ships custom modeling code). Made
    for real rather than assumed, even though the repo's file listing (no
    config.json/*.safetensors/auto_map -- only a raw model.ckpt + YAML/JSON
    artifacts) already indicates this will fail."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:  # pragma: no cover -- transformers is a hard dependency elsewhere in this repo
        return None, f"transformers not importable: {exc!r}"
    try:
        print(f"[baselines_gogpt] attempting AutoModelForCausalLM.from_pretrained({repo_id!r}, trust_remote_code=True)")
        model = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    except Exception as exc:
        return None, (
            f"AutoModelForCausalLM.from_pretrained({repo_id!r}, trust_remote_code=True) failed: {exc!r} "
            "-- expected, since the Hub repo ships a raw model.ckpt + config.yaml/"
            "go_tokenizer.json/organism_mapper.json, not a transformers config.json/"
            "*.safetensors checkpoint with an auto_map"
        )
    model = model.to(device)
    model.eval()

    def predict_fn(sequences: list) -> list:  # pragma: no cover -- unreachable unless the Hub repo changes format
        raise GoGptUnavailableError(
            "AutoModelForCausalLM load for wanglab/gogpt succeeded unexpectedly, but this module has no "
            "generic text-generation-to-GO-id-list decoding logic for an unknown checkpoint format -- "
            "a later wave should wire real decoding once a transformers-format checkpoint actually exists."
        )

    return predict_fn, "loaded via transformers AutoModelForCausalLM(trust_remote_code=True)"


def _set_hf_cache_env(cfg: dict) -> str:
    """Point every standard HuggingFace cache env var (HF_HOME, HF_HUB_CACHE,
    HUGGINGFACE_HUB_CACHE, TRANSFORMERS_CACHE) at this project's configured
    cache directory (cfg["data"]["cache_dir"], configs/phase1.yaml -- the same
    key pipeline/data_loading.py's load_datasets() already reads via
    `data_cfg["cache_dir"]`), BEFORE any of load_gogpt_predictor()'s three
    loader attempts run.

    Env vars (not a `cache_dir=` kwarg threaded through every call site) are
    used deliberately: two of the three attempts here go through loaders this
    module does not fully control -- `_try_hf_automodel`'s
    AutoModelForCausalLM/AutoTokenizer.from_pretrained(...) do accept a
    cache_dir kwarg, but `_try_installed_gogpt_package`/`_try_vendored_gogpt`'s
    `GOGPTPredictor.from_pretrained(repo_id, device=..., verbose=...)` is a
    vendored/third-party call chain that does not expose a cache_dir
    parameter at all, and that call chain is free to do its own internal HF
    Hub downloads (model.ckpt, ESM2-3B, tokenizer/config files) however it
    likes. Setting the env vars up front makes every downstream `from_pretrained`/
    `hf_hub_download` call -- including ones several layers inside the
    vendored `gogpt` source this module cannot edit -- respect the configured
    cache location without needing to know each call site individually. This
    is the fix for the `No space left on device` failure: without this,
    GO-GPT's loaders fall through to the default `~/.cache/huggingface`
    location on the near-full home filesystem (`/`) instead of this project's
    configured `data.cache_dir`, which has 4TB free.

    Returns the cache_dir string used (also printed here for log visibility).
    """
    data_cfg = (cfg or {}).get("data", {}) or {}
    cache_dir = data_cfg.get("cache_dir")
    if not cache_dir:
        print(
            "[baselines_gogpt] WARNING: cfg['data']['cache_dir'] is not set -- cannot redirect "
            "GO-GPT's HuggingFace downloads off the default (potentially near-full) home-directory "
            "cache. Leaving HF_HOME/HF_HUB_CACHE/HUGGINGFACE_HUB_CACHE/TRANSFORMERS_CACHE untouched."
        )
        return ""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir
    os.environ["TRANSFORMERS_CACHE"] = cache_dir
    print(
        f"[baselines_gogpt] HF cache redirected to cfg['data']['cache_dir']={cache_dir!r} "
        "(HF_HOME, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, TRANSFORMERS_CACHE all set to this path -- "
        "keeps GO-GPT's HF Hub downloads, including the vendored loader's, off the near-full home "
        "filesystem)"
    )
    return cache_dir


def _try_vendored_gogpt(repo_id: str, device) -> tuple[Optional[Callable], str]:
    """Attempt 3: the real GO-GPT predictor, vendored verbatim from
    github.com/bowang-lab/BioReason-Pro's `gogpt/` subtree into this repo at
    vendor/gogpt/gogpt/ (see vendor/gogpt/README_VENDORED.md) -- not a pip
    package, just a source checkout copied in because that is what the
    released wanglab/gogpt checkpoint actually requires (see module
    docstring). Adds vendor/gogpt/ to sys.path and imports
    `gogpt.inference.GOGPTPredictor` from there.

    gogpt/__init__.py eagerly imports gogpt.models.gogpt_lightning (needs
    `pytorch_lightning`, a training-only dependency not installed in this
    environment and not required for inference -- GOGPTPredictor only uses
    gogpt.models.gogpt + gogpt.config.model_config). Rather than patch the
    vendored source, a bare namespace-package stub for `gogpt` is registered
    in sys.modules first, so importing `gogpt.inference` does not execute
    the real gogpt/__init__.py at all. This was verified live: without the
    stub, `import gogpt.inference` raises ModuleNotFoundError for
    `pytorch_lightning`; with it, the import succeeds and
    GOGPTPredictor.from_pretrained() runs (see load_gogpt_predictor()'s
    module-docstring update for what was observed end-to-end).
    """
    we_inserted_stub = False
    try:
        vendor_src = str(VENDOR_GOGPT_SRC)
        if not (VENDOR_GOGPT_SRC / "gogpt" / "inference.py").is_file():
            return None, (
                f"vendored source not found at {VENDOR_GOGPT_SRC / 'gogpt'} "
                "(expected inference.py there) -- vendor/gogpt/ has not been populated"
            )
        if vendor_src not in sys.path:
            sys.path.insert(0, vendor_src)
        if "gogpt" not in sys.modules:
            stub = types.ModuleType("gogpt")
            stub.__path__ = [str(VENDOR_GOGPT_SRC / "gogpt")]
            sys.modules["gogpt"] = stub
            we_inserted_stub = True
        inference_mod = importlib.import_module("gogpt.inference")
        GOGPTPredictor = inference_mod.GOGPTPredictor  # type: ignore
    except Exception as exc:
        # Clean up the half-registered stub (and any partially-imported
        # gogpt.* submodule) on failure -- otherwise a LATER call to
        # load_gogpt_predictor() (e.g. scoring the val split right after the
        # test split failed here) sees "gogpt" already sitting in
        # sys.modules, skips a clean re-attempt, and hits this same broken
        # stub again (observed live as `gogpt.__spec__ is None` on the
        # subsequent split). Only torn down if THIS call is the one that
        # inserted it -- never remove a `gogpt` module some other, already
        # -successful loader left behind.
        if we_inserted_stub:
            sys.modules.pop("gogpt", None)
            sys.modules.pop("gogpt.inference", None)
        return None, f"vendored `gogpt.inference` import (from {VENDOR_GOGPT_SRC}) failed: {exc!r}"

    try:
        print(
            f"[baselines_gogpt] vendored gogpt source found at {VENDOR_GOGPT_SRC} -- "
            f"loading GOGPTPredictor.from_pretrained({repo_id!r}) (downloads weights from HF Hub)"
        )
        predictor = GOGPTPredictor.from_pretrained(repo_id, device=str(device), verbose=True)
    except Exception as exc:
        # Same cleanup as above -- from_pretrained() (the HF Hub download /
        # disk-space step) is exactly where the test-split run failed with
        # `No space left on device`, so this is the path that must leave
        # sys.modules clean for the val-split retry right after it.
        if we_inserted_stub:
            sys.modules.pop("gogpt", None)
            sys.modules.pop("gogpt.inference", None)
        return None, f"vendored GOGPTPredictor.from_pretrained({repo_id!r}) raised: {exc!r}"

    def predict_fn(sequences: list) -> list:
        out = []
        for i, seq in enumerate(sequences):
            result = predictor.predict(sequence=seq, organism="Unknown")
            terms = list(result.get("MF", [])) + list(result.get("BP", [])) + list(result.get("CC", []))
            out.append(terms)
            if (i + 1) % 25 == 0 or (i + 1) == len(sequences):
                print(f"[baselines_gogpt]   gogpt predict: {i + 1}/{len(sequences)} proteins done")
        return out

    return predict_fn, f"loaded via vendored gogpt.inference.GOGPTPredictor ({VENDOR_GOGPT_SRC})"


def load_gogpt_predictor(cfg: dict, device) -> Callable:
    """Load a real, runnable GO-GPT predictor and return it as a callable
    `predict_fn(sequences: list[str]) -> list[list[str]]` (predicted GO ids,
    MF+BP+CC flattened per protein, matching bench_gogpt.py's convention that
    GO-GPT emits binary term sets rather than calibrated scores).

    Tries, in order:
      1. an installed `gogpt` package (pip or otherwise importable) exposing
         GOGPTPredictor.from_pretrained -- the real loader used by the prior
         repo's benchmarks/gogpt_eval.py.
      2. a standard transformers AutoModelForCausalLM(trust_remote_code=True)
         load of the Hub checkpoint, in case it is ever republished in
         transformers format.
      3. the real GO-GPT predictor vendored into this repo at
         vendor/gogpt/gogpt/ (copied from github.com/bowang-lab/BioReason-Pro's
         `gogpt/` subtree -- see vendor/gogpt/README_VENDORED.md), via
         `_try_vendored_gogpt`. This is the one attempt that actually works
         against the real wanglab/gogpt checkpoint in this environment,
         modulo enough free disk for the HF Hub downloads (model.ckpt +
         ESM2-3B) -- see the module docstring for what was actually observed.

    Raises GoGptUnavailableError (does NOT fabricate a predictor) if none of
    the three works, with all three failure reasons in the message -- see
    the module docstring for what was actually found when this was
    investigated.
    """
    _set_hf_cache_env(cfg)  # before any of the 3 attempts -- see docstring above and _set_hf_cache_env's own

    gogpt_cfg = (cfg or {}).get("baselines", {}).get("gogpt", {})
    repo_id = gogpt_cfg.get("hf_repo_id", GOGPT_HF_REPO_ID)
    log("baselines_gogpt", f"load_gogpt_predictor: attempting to load a real GO-GPT predictor (repo_id={repo_id!r}, device={device})")

    predict_fn, reason1 = _try_installed_gogpt_package(repo_id, device)
    if predict_fn is not None:
        print(f"[baselines_gogpt] load_gogpt_predictor: SUCCESS -- {reason1}")
        return predict_fn
    print(f"[baselines_gogpt] load_gogpt_predictor: attempt 1 (installed `gogpt` package) failed -- {reason1}")

    predict_fn, reason2 = _try_hf_automodel(repo_id, device)
    if predict_fn is not None:
        print(f"[baselines_gogpt] load_gogpt_predictor: SUCCESS -- {reason2}")
        return predict_fn
    print(f"[baselines_gogpt] load_gogpt_predictor: attempt 2 (transformers AutoModelForCausalLM) failed -- {reason2}")

    predict_fn, reason3 = _try_vendored_gogpt(repo_id, device)
    if predict_fn is not None:
        print(f"[baselines_gogpt] load_gogpt_predictor: SUCCESS -- {reason3}")
        return predict_fn
    print(f"[baselines_gogpt] load_gogpt_predictor: attempt 3 (vendored gogpt source at {VENDOR_GOGPT_SRC}) failed -- {reason3}")

    message = (
        "No loadable GO-GPT predictor is available in this environment. Tried:\n"
        f"  1. installed `gogpt` package: {reason1}\n"
        f"  2. transformers AutoModelForCausalLM(trust_remote_code=True) on {repo_id!r}: {reason2}\n"
        f"  3. vendored gogpt.inference.GOGPTPredictor ({VENDOR_GOGPT_SRC}): {reason3}\n"
        "The caller should skip the GO-GPT baseline loudly rather than treat this as a silent zero-score result."
    )
    print(f"[baselines_gogpt] load_gogpt_predictor: UNAVAILABLE -- {message}")
    raise GoGptUnavailableError(message)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_gogpt_baseline(
    sequences: list,
    go_ids_true: list,
    identity_bins: list,
    cfg: dict,
    device,
    metric_fns: dict,
) -> dict:
    """Run the GO-GPT baseline over `sequences` and score it overall AND per
    identity bin with `metric_fns`.

    Args:
      sequences: list[str] of protein sequences (test split).
      go_ids_true: list[list[str]], one GO-id list per sequence (parallel to
        `sequences`) -- same shape pipeline/evaluate.py's split["go_ids"] uses.
      identity_bins: list[str], one bin label per sequence (parallel to
        `sequences`), using the exact labels pipeline/data_preprocessing.py
        already emits (configs/base.yaml data.split.identity_bins, e.g.
        {"lt30", "30_50", "50_80", "ge80", "no_hit"} -- see IDENTITY_BIN_LABELS
        above). This function does NOT recompute identity/DIAMOND -- it only
        consumes whatever bin labels the caller (data_preprocessing.py's
        output) already computed, per the plan.
      cfg, device: passed straight through to load_gogpt_predictor(cfg, device).
      metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]], e.g.
        {"fmax": pipeline.evaluate.compute_fmax, "auc": pipeline.evaluate.macro_auc,
        "aupr": pipeline.evaluate.macro_aupr, "mcc": pipeline.evaluate.macro_mcc,
        "smin": pipeline.evaluate.compute_smin} -- the exact (y_true, y_score)
        -> float calling convention pipeline/evaluate.py's score_all_metrics()
        dispatches to, so a later wave can pass that same dict in directly.

    Returns:
      {"overall": {metric_name: float, ...},
       "by_identity_bin": {bin_label: {metric_name: float, ...}, ...},
       "n": int, "term_vocab_size": int}
      -- "overall" has the same {metric_name: float} shape as one row of
      pipeline/evaluate.py's per-model `results[model_name]` dict, so a later
      wave can drop it into that same table (e.g.
      metrics["test"]["gogpt_baseline"] = score_gogpt_baseline(...)["overall"]).

    Raises GoGptUnavailableError (propagated, not caught) if no real GO-GPT
    predictor could be loaded -- callers should catch this themselves and
    skip the baseline loudly, per load_gogpt_predictor()'s docstring.
    """
    n = len(sequences)
    if len(go_ids_true) != n or len(identity_bins) != n:
        raise ValueError(
            f"[baselines_gogpt] score_gogpt_baseline: length mismatch -- "
            f"sequences={n}, go_ids_true={len(go_ids_true)}, identity_bins={len(identity_bins)} (must all match)"
        )
    print(f"[baselines_gogpt] score_gogpt_baseline: scoring GO-GPT baseline over n={n} proteins, metrics={list(metric_fns)}")

    predict_fn = load_gogpt_predictor(cfg, device)  # not caught here -- see docstring

    print(f"[baselines_gogpt] running GO-GPT predictor over {n} sequences")
    predicted_go_ids = predict_fn(sequences)
    print(f"[baselines_gogpt] predictor returned predictions for {len(predicted_go_ids)}/{n} proteins")

    term_vocab = sorted({term for terms in (list(go_ids_true) + list(predicted_go_ids)) for term in (terms or [])})
    print(f"[baselines_gogpt] combined true+predicted term vocab size={len(term_vocab)}")

    y_true = binarize_go_ids(go_ids_true, term_vocab)
    # GO-GPT emits binary term sets, not calibrated probabilities (bench_gogpt.py:
    # "GO-GPT outputs binary term sets (score 1)") -- so the "score" matrix here
    # is itself 0/1 presence, not a continuous score.
    y_score = binarize_go_ids(predicted_go_ids, term_vocab)

    overall = {name: fn(y_true, y_score) for name, fn in metric_fns.items()}
    print(f"[baselines_gogpt] overall metrics: {overall}")

    identity_bins_arr = np.asarray(identity_bins, dtype=object)
    by_identity_bin = {}
    for bin_label in sorted(set(identity_bins)):
        idx = np.where(identity_bins_arr == bin_label)[0]
        if idx.size == 0:
            continue
        bin_metrics = {name: fn(y_true[idx], y_score[idx]) for name, fn in metric_fns.items()}
        by_identity_bin[bin_label] = bin_metrics
        print(f"[baselines_gogpt]   identity_bin={bin_label!r} n={idx.size} metrics={bin_metrics}")

    return {
        "overall": overall,
        "by_identity_bin": by_identity_bin,
        "n": n,
        "term_vocab_size": len(term_vocab),
    }
