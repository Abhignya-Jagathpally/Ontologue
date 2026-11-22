"""Load the GO-GPT training set and BioReason-Pro test set from HuggingFace.

Flat function module (no classes) -- see pipeline/config.py and main.py for the
style this project follows. Every meaningful step prints row counts so a run
reads as a plain chronological transcript.
"""
from __future__ import annotations

from pathlib import Path

from pipeline.config import log


def load_datasets(cfg: dict) -> dict:
    """Load train/test protein-GO datasets via HF `datasets`.

    Returns {"train": <Dataset>, "test": <Dataset>, "synthetic": bool}. Falls
    back to a tiny, clearly-labeled synthetic placeholder (synthetic=True) if
    the Hub is unreachable from this sandbox, so the rest of the pipeline can
    still be exercised end-to-end.
    """
    data_cfg = cfg["data"]
    train_source = data_cfg["train_source"]
    test_source = data_cfg["test_source"]
    cache_dir = data_cfg["cache_dir"]
    debug_max_rows = data_cfg.get("debug_max_rows")

    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    import datasets as hf_datasets  # not caught below: a missing package is an
    # environment problem, not the "Hub unreachable" case this function handles.

    try:
        log("data_loading", f"loading train split from {train_source} (cache_dir={cache_dir})")
        train_ds = _first_split(hf_datasets.load_dataset(train_source, cache_dir=cache_dir))
        print(f"[data_loading] train rows loaded: {len(train_ds)}")

        log("data_loading", f"loading test split from {test_source} (cache_dir={cache_dir})")
        test_ds = _first_split(hf_datasets.load_dataset(test_source, cache_dir=cache_dir))
        print(f"[data_loading] test rows loaded: {len(test_ds)}")
    except OSError as e:
        # requests.exceptions.ConnectionError and huggingface_hub's offline/hub
        # errors are all OSError subclasses, so this one catch covers the
        # realistic "no network from this sandbox" case without swallowing
        # unrelated bugs (e.g. a bad dataset name raises ValueError, not this).
        print(
            f"[data_loading] could not reach HuggingFace Hub ({e}) -- generating a small "
            f"synthetic placeholder dataset instead so the pipeline still runs end-to-end"
        )
        return _make_synthetic_placeholder(hf_datasets, debug_max_rows)

    if debug_max_rows:
        print(f"[data_loading] train rows before debug cap: {len(train_ds)}")
        train_ds = train_ds.select(range(min(debug_max_rows, len(train_ds))))
        print(f"[data_loading] train rows after debug cap ({debug_max_rows}): {len(train_ds)}")

        print(f"[data_loading] test rows before debug cap: {len(test_ds)}")
        test_ds = test_ds.select(range(min(debug_max_rows, len(test_ds))))
        print(f"[data_loading] test rows after debug cap ({debug_max_rows}): {len(test_ds)}")

    return {"train": train_ds, "test": test_ds, "synthetic": False}


def _first_split(dataset_dict):
    """Pick the 'train' split if present, else whichever single split exists."""
    if "train" in dataset_dict:
        return dataset_dict["train"]
    if "test" in dataset_dict:
        return dataset_dict["test"]
    return dataset_dict[list(dataset_dict.keys())[0]]


def _make_synthetic_placeholder(hf_datasets, debug_max_rows) -> dict:
    """Build a tiny, unmistakably-fake dataset so the pipeline can run offline.

    Five short made-up amino acid strings paired with plausible-looking GO
    term IDs. Not real proteins, not real annotations -- for smoke-testing the
    pipeline shape only (hence the "synthetic": True flag on the return dict).
    """
    synthetic_sequences = [
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWELVMGDGE",
        "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVYLLPRRGPRLGVRATRKTSERSQPRGRRQPIPKARRPEGRTWAQPGYPWPLYGNEGCGWAGWLLSPRGSRPSWGPTDPRRRSRNLGKV",
        "MADEEKLPPGWEKRMSRSSGRVYYFNHITNASQWERPSGNSSSYNGPDLPVVKPATVKLRTRQVESTLSAALYAEHKPAPLVEPLEEATHMIANGLFVNWSVSMTD",
        "MGSSHHHHHHSSGLVPRGSHMRGPNPTAASLEASAGPFTVRSFTVSRPSGYGAGTVYYPTNAGGTVGAIAIVPGYTARQSSIKWWGPRLASHGFVVITIDTNSTLDQPSSRSSQQMAALRQVASLNGTS",
        "MKAILVVLLYTFATANADTLCIGYHANNSTDTVDTVLEKNVTVTHSVNLLEDSHNGKLCRLKGIAPLQLGKCNVAGWLLGNPECDRLLSVAPGRCVTAPQCLPVAVPSNTCVHRQ",
    ]
    synthetic_go_terms = [
        ["GO:0003677", "GO:0006351", "GO:0005634"],
        ["GO:0003723", "GO:0019012", "GO:0005198"],
        ["GO:0008270", "GO:0003676"],
        ["GO:0016787", "GO:0005737"],
        ["GO:0046789", "GO:0016032", "GO:0005886"],
    ]
    records = [
        {"id": f"SYNTH{i:03d}", "sequence": seq, "go_ids": terms}
        for i, (seq, terms) in enumerate(zip(synthetic_sequences, synthetic_go_terms))
    ]
    print(f"[data_loading] synthetic placeholder rows generated: {len(records)}")

    train_ds = hf_datasets.Dataset.from_list(records)
    test_ds = hf_datasets.Dataset.from_list(records)

    if debug_max_rows:
        train_ds = train_ds.select(range(min(debug_max_rows, len(train_ds))))
        test_ds = test_ds.select(range(min(debug_max_rows, len(test_ds))))
        print(
            f"[data_loading] synthetic rows after debug cap ({debug_max_rows}): "
            f"train={len(train_ds)} test={len(test_ds)}"
        )

    return {"train": train_ds, "test": test_ds, "synthetic": True}
