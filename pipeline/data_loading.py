"""Stage 1 data layer — goal.md × ectended_Data_Table (SOTA plan).

Metric-path sources:
  - Train labels/sequences: wanglab/gogpt-training-data (primary, high-quality GO-GPT)
  - Test: wanglab/bioreason-pro-test-data only
  - Feature join by protein_id: BioReason-Pro-v2 / UniProt fields + structure_path
    solely to populate ectended_Data_Table.txt columns (contacts / conservation seed /
    binding-catalytic sites). Not a reasoning-model train set.

Out of metric path: bioreason-pro-sft/rl reasoning corpora (never loaded here).

See ectended_Data_Table.txt and research_workspace/design_notes/V2_DATA_INVENTORY.md.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp

from pipeline.config import log
from pipeline.go_ontology import GeneOntology, ROOTS

NS_LIST = ("MFO", "BPO", "CCO")
_NONSTANDARD = re.compile(r"[UZOB]")
# UniProt / InterPro-ish feature types that map to ectended_Data_Table §3.
_SITE_TYPES = {
    "ACT_SITE", "BINDING", "SITE", "METAL", "NP_BIND", "CA_BIND",
    "DNA_BIND", "ZN_FING", "BINDING_SITE", "active_site", "binding_site",
    "conserved_site",  # weak conservation seed; real conservation = MSA later
}


def _as_list(x) -> list:
    if x is None:
        return []
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return []
        try:
            v = ast.literal_eval(x)
            return list(v) if isinstance(v, (list, tuple)) else [v]
        except (ValueError, SyntaxError):
            return [t for t in re.split(r"[,\s]+", x) if t]
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _as_spans(x) -> Dict[str, list]:
    if not x:
        return {}
    if isinstance(x, dict):
        return x
    try:
        return json.loads(x)
    except (ValueError, TypeError):
        return {}


def _extract_sites(features) -> Dict[str, List[Tuple[int, int]]]:
    """Parse UniProt-style feature dicts into {kind: [(start, end), ...]} (1-based)."""
    out: Dict[str, List[Tuple[int, int]]] = {}
    if not features:
        return out
    for f in features:
        if not isinstance(f, dict):
            continue
        kind = str(f.get("type") or "").strip()
        if kind not in _SITE_TYPES:
            continue
        try:
            start = int(f.get("start") or f.get("begin") or 0)
            end = int(f.get("end") or start)
        except (TypeError, ValueError):
            continue
        if start <= 0:
            continue
        out.setdefault(kind, []).append((start, max(end, start)))
    return out


@dataclass
class Split:
    name: str
    ids: List[str]
    sequences: List[str]
    organisms: List[str]
    interpro: List[List[str]]
    interpro_spans: List[Dict[str, list]]
    terms: List[set]
    go_pred_text: Optional[List[str]] = None
    structure_paths: Optional[List[Optional[str]]] = None
    sites: Optional[List[Dict[str, List[Tuple[int, int]]]]] = None  # ectended §3
    reasoning: Optional[List[Optional[str]]] = None
    source: Optional[List[str]] = None  # which HF dataset preferred the row

    def __len__(self) -> int:
        return len(self.ids)


@dataclass
class DataBundle:
    train: Split
    val: Split
    test: Split
    vocab: Dict[str, List[str]]
    ia: Dict[str, float]
    interpro_vocab: List[str]
    taxon_vocab: List[str]
    meta: dict = field(default_factory=dict)

    def labels(self, split: Split, ns: str) -> sp.csr_matrix:
        index = {t: j for j, t in enumerate(self.vocab[ns])}
        rows, cols = [], []
        for i, terms in enumerate(split.terms):
            for t in terms:
                j = index.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        return sp.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)),
            shape=(len(split), len(self.vocab[ns])),
        )

    def interpro_matrix(self, split: Split) -> sp.csr_matrix:
        index = {t: j for j, t in enumerate(self.interpro_vocab)}
        rows, cols = [], []
        for i, ipr in enumerate(split.interpro):
            for t in ipr:
                j = index.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        return sp.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)),
            shape=(len(split), len(self.interpro_vocab)),
        )

    def taxon_ids(self, split: Split) -> np.ndarray:
        index = {t: j for j, t in enumerate(self.taxon_vocab)}
        return np.array([index.get(o, 0) for o in split.organisms], dtype=np.int64)


def _row_dict(row: dict, source: str) -> dict:
    """Normalise one HF row into a plain dict (lists, not stringified)."""
    go = _as_list(row.get("go_ids"))
    if not go:
        for k in ("go_bp", "go_mf", "go_cc"):
            go += _as_list(row.get(k))
    return {
        "protein_id": str(row["protein_id"]),
        "sequence": (row.get("sequence") or "").strip().upper(),
        "organism": row.get("organism") or "<unknown>",
        "go_ids": go,
        "interpro_ids": sorted(set(_as_list(row.get("interpro_ids")))),
        "interpro_spans": _as_spans(row.get("interpro_location")),
        "structure_path": row.get("structure_path") or None,
        "go_pred": row.get("go_pred") or "",
        "reasoning": row.get("reasoning") or None,
        "sites": _extract_sites(row.get("features")),
        "source": source,
    }


def _load_hf(name: str, cache_dir: str):
    import datasets as hf_datasets
    log("data_loading", f"loading {name}")
    return hf_datasets.load_dataset(name, cache_dir=cache_dir)


def _feature_fields_from_row(row) -> dict:
    """ectended_Data_Table feature columns only (never replaces GO labels/sequence)."""
    return {
        "interpro_ids": sorted(set(_as_list(row.get("interpro_ids")))),
        "interpro_spans": _as_spans(row.get("interpro_location")),
        "structure_path": row.get("structure_path") or None,
        "sites": _extract_sites(row.get("features")),
        "organism": str(row.get("organism") or row.get("organism_name") or "unknown"),
    }


def _merge_features(dst: dict, feat: dict, stats: Counter, tag: str) -> None:
    """Fill empty ectended / InterPro / taxon fields from a feature-join row."""
    if feat.get("structure_path") and not dst.get("structure_path"):
        dst["structure_path"] = feat["structure_path"]
        stats[f"joined_structure_{tag}"] += 1
    if feat.get("sites") and not dst.get("sites"):
        dst["sites"] = feat["sites"]
        stats[f"joined_sites_{tag}"] += 1
    elif feat.get("sites") and dst.get("sites"):
        for k, spans in feat["sites"].items():
            if k not in dst["sites"]:
                dst["sites"][k] = spans
                stats[f"joined_site_kind_{tag}"] += 1
    if feat.get("interpro_ids") and not dst.get("interpro_ids"):
        dst["interpro_ids"] = feat["interpro_ids"]
        dst["interpro_spans"] = feat.get("interpro_spans") or {}
        stats[f"joined_interpro_{tag}"] += 1
    if feat.get("organism") and feat["organism"] != "unknown":
        if not dst.get("organism") or dst.get("organism") == "unknown":
            dst["organism"] = feat["organism"]
            stats[f"joined_organism_{tag}"] += 1


def _collect_train_rows(cfg: dict) -> Tuple[Dict[str, dict], dict]:
    """GO-GPT primary train; BioReason-Pro-v2 is feature-join only (ectended columns).

    SFT/RL reasoning corpora are never loaded (not a reasoning-model pipeline).
    """
    data_cfg = cfg["data"]
    cache = data_cfg["cache_dir"]
    stats = Counter()

    gogpt = _load_hf(data_cfg["train_source"], cache)
    by_id: Dict[str, dict] = {}
    for split in gogpt.values():
        for row in split:
            r = _row_dict(row, "gogpt-training-data")
            if not r["sequence"] or not r["sequence"].isalpha():
                stats["dropped_bad_seq"] += 1
                continue
            # Metric path: no reasoning traces
            r["reasoning"] = None
            by_id[r["protein_id"]] = r
            stats["from_gogpt"] += 1
    print(f"[data_loading] GO-GPT primary train rows: {stats['from_gogpt']} "
          f"(source={data_cfg['train_source']})")

    # Feature join: BioReason-Pro-v2 by protein_id → ectended_Data_Table columns only.
    # Does not add new proteins or overwrite GO labels / sequences.
    v2_src = data_cfg.get("bioreason_v2_source")
    if v2_src and data_cfg.get("feature_join_bioreason_v2", True):
        try:
            v2 = _load_hf(v2_src, cache)
            n_hit = 0
            for split_name, split in v2.items():
                if split_name == "test":
                    stats["v2_test_rows_skipped"] = len(split)
                    continue
                for row in split:
                    pid = str(row.get("protein_id") or "")
                    if pid not in by_id:
                        stats["v2_feature_miss_no_gogpt_id"] += 1
                        continue
                    _merge_features(by_id[pid], _feature_fields_from_row(row), stats, "v2")
                    n_hit += 1
            stats["v2_feature_join_hits"] = n_hit
            print(f"[data_loading] ectended feature-join from bioreason-pro-v2: "
                  f"matched {n_hit} gogpt ids (no new proteins, labels untouched)")
        except Exception as e:
            print(f"[data_loading] WARNING: bioreason-pro-v2 feature join skipped ({e})")
    else:
        print("[data_loading] bioreason-pro-v2 feature join disabled")

    if data_cfg.get("bioreason_sft_source") or data_cfg.get("bioreason_rl_source"):
        print("[data_loading] NOTE: SFT/RL reasoning sources are configured but "
              "IGNORED on the metric path (not a BioReason reasoner)")

    print(f"[data_loading] train pool before test-overlap filter: {len(by_id)} proteins; "
          f"stats={dict(stats)}")
    return by_id, dict(stats)


def _load_test_rows(cfg: dict) -> List[dict]:
    data_cfg = cfg["data"]
    ds = _load_hf(data_cfg["test_source"], data_cfg["cache_dir"])
    split = ds["test"] if "test" in ds else list(ds.values())[0]
    rows = []
    n_bad = 0
    for row in split:
        r = _row_dict(row, "bioreason-pro-test-data")
        if not r["sequence"] or not r["sequence"].isalpha():
            n_bad += 1
            continue
        rows.append(r)
    print(f"[data_loading] test rows kept: {len(rows)} (dropped {n_bad} bad sequences) "
          f"from {data_cfg['test_source']}")
    return rows


def _propagate_pool(rows: List[dict], go: GeneOntology) -> None:
    n_remap = n_empty = 0
    raw_total = prop_total = 0
    for r in rows:
        canon = []
        for t in r["go_ids"]:
            c = go.canonical(t)
            if c is None:
                continue
            if c != t:
                n_remap += 1
            canon.append(c)
        prop = go.propagate(canon)
        raw_total += len(set(r["go_ids"]))
        prop_total += len(prop)
        r["terms"] = prop
        r["sequence"] = _NONSTANDARD.sub("X", r["sequence"])
        if not prop:
            n_empty += 1
    n = max(len(rows), 1)
    print(f"[data_loading] GO canonicalise+propagate: n={len(rows)} alt_id remaps={n_remap} "
          f"empty_after={n_empty} mean_raw={raw_total/n:.1f} mean_prop={prop_total/n:.1f}")


def _to_split(rows: List[dict], name: str) -> Split:
    return Split(
        name=name,
        ids=[r["protein_id"] for r in rows],
        sequences=[r["sequence"] for r in rows],
        organisms=[r["organism"] for r in rows],
        interpro=[r["interpro_ids"] for r in rows],
        interpro_spans=[r["interpro_spans"] for r in rows],
        terms=[r["terms"] for r in rows],
        go_pred_text=[r.get("go_pred") or "" for r in rows],
        structure_paths=[r.get("structure_path") for r in rows],
        sites=[r.get("sites") or {} for r in rows],
        reasoning=[r.get("reasoning") for r in rows],
        source=[r.get("source") or "?" for r in rows],
    )


def _print_extended_coverage(split: Split) -> None:
    n = len(split)
    if n == 0:
        return
    n_struct = sum(1 for p in (split.structure_paths or []) if p)
    n_site = sum(1 for s in (split.sites or []) if s)
    n_act = sum(1 for s in (split.sites or []) if "ACT_SITE" in s)
    n_bind = sum(1 for s in (split.sites or []) if "BINDING" in s)
    n_ipr = sum(1 for x in split.interpro if x)
    n_reason = sum(1 for r in (split.reasoning or []) if r)
    print(
        f"[data_loading] ectended_Data_Table coverage on {split.name}: "
        f"structure_path={n_struct}/{n} ({n_struct/n:.1%}) | "
        f"any_site_feature={n_site}/{n} ({n_site/n:.1%}) "
        f"(ACT_SITE={n_act}, BINDING={n_bind}) | "
        f"InterPro={n_ipr}/{n} ({n_ipr/n:.1%}) | "
        f"reasoning_text={n_reason}/{n} (metric_path=ignored) | "
        f"conservation=MSA_PENDING (ectended §2) | "
        f"contact_maps=structures/shards (ectended §1 aux)"
    )


def _subset(split: Split, keep: List[int], name: str) -> Split:
    pick = lambda xs: [xs[i] for i in keep] if xs is not None else None
    return Split(
        name, pick(split.ids), pick(split.sequences), pick(split.organisms),
        pick(split.interpro), pick(split.interpro_spans), pick(split.terms),
        pick(split.go_pred_text), pick(split.structure_paths), pick(split.sites),
        pick(split.reasoning), pick(split.source),
    )


def _cache_key(cfg: dict) -> str:
    d = cfg["data"]
    g = cfg.get("go") or {}
    payload = json.dumps(
        {k: d.get(k) for k in (
            "train_source", "test_source", "bioreason_v2_source",
            "feature_join_bioreason_v2",
            "loader_contract",  # gogpt_primary_v1 — busts v2-preferred caches
            "val_fraction", "min_term_count", "min_interpro_count",
            "remove_test_overlap", "debug_max_rows",
        )},
        sort_keys=True,
    ) + str(g.get("obo_path")) + str(g.get("ia_source", "train")) + str(g.get("ia_path") or "") + str(cfg["seed"])
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def build_data_bundle(cfg: dict) -> DataBundle:
    data_cfg = cfg["data"]
    cache_dir = Path(data_cfg.get("cache_root") or data_cfg.get("v2_cache_dir"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(cfg)
    cache_path = cache_dir / f"databundle_{key}.pkl"
    if cache_path.exists() and not data_cfg.get("rebuild", False):
        log("data_loading", f"loading cached DataBundle {cache_path}")
        with open(cache_path, "rb") as f:
            bundle = pickle.load(f)
        _print_bundle(bundle)
        return bundle

    go = GeneOntology(cfg["go"]["obo_path"])
    by_id, load_stats = _collect_train_rows(cfg)
    test_rows_raw = _load_test_rows(cfg)

    debug = data_cfg.get("debug_max_rows")
    if debug:
        rng = np.random.default_rng(int(cfg["seed"]))
        keep_ids = list(by_id.keys())
        keep_ids = list(rng.choice(keep_ids, min(int(debug), len(keep_ids)), replace=False))
        by_id = {k: by_id[k] for k in keep_ids}
        test_rows_raw = [test_rows_raw[i] for i in sorted(
            rng.choice(len(test_rows_raw), min(max(int(debug) // 10, 200), len(test_rows_raw)), replace=False)
        )]
        print(f"[data_loading] debug_max_rows={debug}: train_pool={len(by_id)} test={len(test_rows_raw)}")

    _propagate_pool(list(by_id.values()), go)
    _propagate_pool(test_rows_raw, go)

    test_ids = {r["protein_id"] for r in test_rows_raw}
    test_seqs = {r["sequence"] for r in test_rows_raw}
    overlap = [pid for pid, r in by_id.items() if pid in test_ids or r["sequence"] in test_seqs]
    if data_cfg.get("remove_test_overlap", True):
        for pid in overlap:
            del by_id[pid]
        print(f"[data_loading] removed {len(overlap)} train proteins overlapping test "
              f"(id or exact sequence) -> train_pool={len(by_id)}")
    else:
        print(f"[data_loading] KEEPING {len(overlap)} train/test overlaps (remove_test_overlap=false)")

    # Dedup by exact sequence, unioning terms + sites.
    first: Dict[str, str] = {}
    n_merged = 0
    for pid, r in list(by_id.items()):
        s = r["sequence"]
        if s not in first:
            first[s] = pid
            continue
        keep = by_id[first[s]]
        keep["terms"] = keep["terms"] | r["terms"]
        # Merge site annotations.
        for kind, spans in (r.get("sites") or {}).items():
            keep.setdefault("sites", {}).setdefault(kind, [])
            keep["sites"][kind].extend(spans)
        if r.get("structure_path") and not keep.get("structure_path"):
            keep["structure_path"] = r["structure_path"]
        del by_id[pid]
        n_merged += 1
    print(f"[data_loading] dedup by exact sequence: merged {n_merged} -> {len(by_id)} unique sequences")

    train_rows = [r for r in by_id.values() if r["terms"]]
    print(f"[data_loading] dropped {len(by_id) - len(train_rows)} train rows with no live GO term "
          f"after OBO filter -> {len(train_rows)}")

    rng = np.random.default_rng(int(cfg["seed"]))
    perm = rng.permutation(len(train_rows))
    n_val = int(round(float(data_cfg.get("val_fraction", 0.05)) * len(train_rows)))
    val_rows = [train_rows[i] for i in sorted(perm[:n_val].tolist())]
    tr_rows = [train_rows[i] for i in sorted(perm[n_val:].tolist())]
    print(f"[data_loading] seeded holdout seed={cfg['seed']} val_fraction={data_cfg.get('val_fraction', 0.05)}: "
          f"train={len(tr_rows)} val={len(val_rows)} test={len(test_rows_raw)}")

    train, val, test = _to_split(tr_rows, "train"), _to_split(val_rows, "val"), _to_split(test_rows_raw, "test")
    for sp in (train, val, test):
        _print_extended_coverage(sp)

    # Vocabularies from train only.
    min_count = int(data_cfg.get("min_term_count", 1))
    counts = Counter(t for s in train.terms for t in s)
    vocab = {}
    for ns in NS_LIST:
        terms_ns = [t for t, c in counts.items() if go.namespace.get(t) == ns and c >= min_count]
        terms_ns.sort(key=lambda t: (-counts[t], t))
        vocab[ns] = terms_ns
        test_terms = {t for s in test.terms for t in s if go.namespace.get(t) == ns}
        covered = len(test_terms & set(terms_ns))
        n_ann = sum(1 for s in test.terms for t in s if go.namespace.get(t) == ns)
        n_cov = sum(1 for s in test.terms for t in s if go.namespace.get(t) == ns and t in set(terms_ns))
        print(f"[data_loading] vocab {ns}: {len(terms_ns)} terms; test distinct={len(test_terms)} "
              f"in_vocab={covered}; annotations covered {n_cov}/{n_ann}")

    # IA: train-estimated (scientific default) OR external file (parity-only vs PFA)
    go_cfg = cfg.get("go") or {}
    ia_source = str(go_cfg.get("ia_source", "train")).lower()
    ia_path = go_cfg.get("ia_path")
    if ia_source == "file" and ia_path and Path(ia_path).exists():
        ia = {}
        with open(ia_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0].startswith("GO:"):
                    try:
                        ia[parts[0]] = float(parts[1])
                    except ValueError:
                        continue
        print(f"[data_loading] IA loaded from file ({ia_path}): n={len(ia)} "
              f"[PARITY MODE — not train-estimated; see KNN_IA_OBO_PROBE.md]", flush=True)
    else:
        ia = go.compute_ia(train.terms)
        print(f"[data_loading] IA train-estimated Clark–Radivojac n={len(ia)}", flush=True)
    min_ipr = int(data_cfg.get("min_interpro_count", 3))
    ipr_counts = Counter(t for s in train.interpro for t in s)
    interpro_vocab = sorted(t for t, c in ipr_counts.items() if c >= min_ipr)
    taxon_counts = Counter(train.organisms)
    taxon_vocab = ["<unknown>"] + sorted(
        o for o, c in taxon_counts.items() if c >= 5 and o != "<unknown>"
    )
    print(f"[data_loading] InterPro vocab={len(interpro_vocab)} (count>={min_ipr}); "
          f"taxon vocab={len(taxon_vocab)}")

    meta = {
        "cache_key": key,
        "load_stats": load_stats,
        "n_test_overlap_removed": len(overlap) if data_cfg.get("remove_test_overlap", True) else 0,
        "n_train_dups_merged": n_merged,
        "term_names": {t: go.name.get(t, "") for ns in NS_LIST for t in vocab[ns]},
        "term_defs": {t: go.definition.get(t, "") for ns in NS_LIST for t in vocab[ns]},
        "term_parents": {
            t: [p for p in go.parents.get(t, []) if go.namespace.get(p) == go.namespace.get(t)]
            for ns in NS_LIST for t in vocab[ns]
        },
        "roots": ROOTS,
        "train_term_counts": {t: counts[t] for ns in NS_LIST for t in vocab[ns]},
        "ectended_data_table": {
            "contacts": "§1 aux from structures/shards; kill-test required (GUARDRAILS)",
            "conservation": "§2 MSA/homology conservation + conserved_site seed",
            "binding_sites": "§3 UniProt ACT_SITE/BINDING/...; unannotated≠negative",
        },
        "loader_contract": data_cfg.get("loader_contract", "gogpt_primary_v1"),
        "metric_path_excludes": ["bioreason_sft_reasoning", "bioreason_rl_reasoning"],
    }
    bundle = DataBundle(train, val, test, vocab, ia, interpro_vocab, taxon_vocab, meta)
    with open(cache_path, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    log("data_loading", f"cached DataBundle -> {cache_path}")
    write_fastas(bundle, cache_dir / f"fasta_{key}")
    _print_bundle(bundle)
    return bundle


def write_fastas(bundle: DataBundle, out_dir: Path) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in (bundle.train, bundle.val, bundle.test):
        p = out_dir / f"{split.name}.fasta"
        with open(p, "w") as f:
            for pid, seq in zip(split.ids, split.sequences):
                f.write(f">{pid}\n{seq}\n")
        paths[split.name] = p
    print(f"[data_loading] FASTA -> {out_dir}: {[p.name for p in paths.values()]}")
    return paths


def fasta_dir(bundle: DataBundle, cfg: dict) -> Path:
    return Path(cfg["data"].get("cache_root") or cfg["data"].get("v2_cache_dir")) / f"fasta_{bundle.meta['cache_key']}"


def _print_bundle(bundle: DataBundle) -> None:
    for split in (bundle.train, bundle.val, bundle.test):
        ns_cov = {ns: 0 for ns in NS_LIST}
        for s in split.terms:
            for ns in NS_LIST:
                if bundle.meta["roots"][ns] in s:
                    ns_cov[ns] += 1
        lens = np.array([len(x) for x in split.sequences])
        src = Counter(split.source or [])
        print(
            f"[data_loading] {split.name:<5} n={len(split):>6} | MFO/BPO/CCO labeled="
            f"{ns_cov['MFO']}/{ns_cov['BPO']}/{ns_cov['CCO']} | "
            f"len median={int(np.median(lens))} p90={int(np.percentile(lens, 90))} "
            f"max={lens.max()} | sources={dict(src)}"
        )
        _print_extended_coverage(split)
    print(f"[data_loading] vocab sizes: { {ns: len(v) for ns, v in bundle.vocab.items()} }")
