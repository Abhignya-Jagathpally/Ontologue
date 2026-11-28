"""v2 Stage 1 structures → contact maps (ectended_Data_Table §1).

Downloads `wanglab/bioreason-pro-structures` shards into the Ontologue store
(not PFA), extracts CIF(.gz) files referenced by DataBundle.structure_paths,
and computes Cα–Cα contact maps (default 8 Å).

GUARDRAILS.md: "Contact maps as a feature → no signal". This module ships the
channel as an **aux / ablation** artefact only. The headline HiGO-R3 path does
not consume contact maps unless an explicit ablation flag is set. Do not treat
coverage here as a claimed Fmax lift.
"""
from __future__ import annotations

import gzip
import json
import pickle
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pipeline.config import log
from pipeline.data_loading import DataBundle

CONTACT_ANGSTROM = 8.0


def structures_root(cfg: dict) -> Path:
    root = Path(cfg["data"].get(
        "structures_dir",
        str(Path(cfg["data"].get("cache_root") or cfg["data"].get("v2_cache_dir")).parent / "structures"),
    ))
    root.mkdir(parents=True, exist_ok=True)
    return root


def download_structure_shards(
    cfg: dict,
    *,
    max_shards: Optional[int] = None,
    num_workers: int = 4,
) -> Path:
    """Resumable download of wanglab/bioreason-pro-structures shard_*.tar.gz."""
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = cfg["data"].get("structures_source", "wanglab/bioreason-pro-structures")
    cache = cfg["data"]["cache_dir"]
    out = structures_root(cfg) / "shards"
    out.mkdir(parents=True, exist_ok=True)
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".tar.gz")]
    files.sort()
    if max_shards is not None:
        files = files[: int(max_shards)]
    print(f"[structures] downloading {len(files)} shards from {repo} -> {out}")

    def _one(name: str) -> str:
        # Prefer local copy under structures/shards if already present & non-empty.
        dest = out / Path(name).name
        if dest.exists() and dest.stat().st_size > 1_000_000:
            return f"skip-existing {dest.name} ({dest.stat().st_size/1e9:.2f} GB)"
        path = hf_hub_download(
            repo, name, repo_type="dataset", cache_dir=cache,
            local_dir=str(out), local_dir_use_symlinks=False,
        )
        # hf may place under out/name; ensure flat.
        p = Path(path)
        if p.resolve() != dest.resolve() and p.exists():
            if dest.exists():
                dest.unlink()
            shutil.move(str(p), str(dest))
        return f"ok {dest.name} ({dest.stat().st_size/1e9:.2f} GB)"

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futs = {ex.submit(_one, f): f for f in files}
        for fut in as_completed(futs):
            print(f"[structures] {fut.result()}", flush=True)
    print(f"[structures] shard download pass done under {out}")
    return out


def extract_needed_cifs(
    cfg: dict,
    needed_names: Set[str],
    *,
    force: bool = False,
) -> Dict[str, Path]:
    """Extract only CIF files whose basename is in needed_names from local shards.

    Returns mapping basename -> extracted path (uncompressed .cif).
    """
    root = structures_root(cfg)
    extracted = root / "cif"
    extracted.mkdir(parents=True, exist_ok=True)
    shards = sorted((root / "shards").glob("*.tar.gz"))
    found: Dict[str, Path] = {}
    # Already extracted?
    for name in list(needed_names):
        p = extracted / name
        if p.exists() and p.stat().st_size > 0:
            found[name] = p
    still = needed_names - set(found)
    print(f"[structures] need {len(needed_names)} CIFs; already on disk={len(found)}; "
          f"still searching={len(still)} across {len(shards)} shards")
    if not still:
        return found
    if not shards:
        print("[structures] WARNING: no shards under structures/shards — "
              "run download_structure_shards first (AFDB direct fetch is blocked here)")
        return found

    for shard in shards:
        if not still:
            break
        print(f"[structures] scanning {shard.name} for {len(still)} remaining…", flush=True)
        try:
            with tarfile.open(shard, "r:gz") as tar:
                members = [m for m in tar.getmembers() if m.isfile()]
                for m in members:
                    base = Path(m.name).name
                    # shards store .cif.gz; datasets reference .cif
                    if base.endswith(".cif.gz"):
                        key = base[:-3]  # strip .gz -> .cif
                    elif base.endswith(".cif"):
                        key = base
                    else:
                        continue
                    if key not in still:
                        continue
                    dest = extracted / key
                    if dest.exists() and dest.stat().st_size > 0 and not force:
                        found[key] = dest
                        still.discard(key)
                        continue
                    fobj = tar.extractfile(m)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    if base.endswith(".gz"):
                        raw = gzip.decompress(raw)
                    dest.write_bytes(raw)
                    found[key] = dest
                    still.discard(key)
        except Exception as e:
            print(f"[structures] WARNING: failed reading {shard.name}: {e}")
        print(f"[structures] after {shard.name}: found={len(found)} still={len(still)}")
    print(f"[structures] CIF extract done: {len(found)}/{len(needed_names)} "
          f"({len(found)/max(len(needed_names),1):.1%})")
    return found


def _ca_coords_from_cif(path: Path) -> Optional[np.ndarray]:
    """Minimal mmCIF CA parser (no Biopython dependency required)."""
    xs, ys, zs, seqids = [], [], [], []
    try:
        text = path.read_text(errors="ignore")
    except Exception:
        return None
    # Very small state machine over _atom_site loop.
    in_loop = False
    cols: List[str] = []
    for line in text.splitlines():
        if line.startswith("loop_"):
            in_loop = True
            cols = []
            continue
        if in_loop and line.startswith("_atom_site."):
            cols.append(line.strip())
            continue
        if in_loop and cols and not line.startswith("_") and line.strip() and not line.startswith("#"):
            # data row
            parts = line.split()
            if len(parts) < len(cols):
                continue
            row = {cols[i].split(".")[-1]: parts[i] for i in range(len(cols))}
            if row.get("group_PDB") not in ("ATOM", "HETATM"):
                # some CIFs omit group_PDB label name variants
                pass
            if row.get("label_atom_id") not in ("CA", '"CA"'):
                # also try auth_atom_id
                if row.get("auth_atom_id") not in ("CA", '"CA"'):
                    continue
            try:
                x = float(row["Cartn_x"])
                y = float(row["Cartn_y"])
                z = float(row["Cartn_z"])
                sid = int(float(row.get("label_seq_id") or row.get("auth_seq_id") or 0))
            except (KeyError, ValueError):
                continue
            if sid <= 0:
                continue
            xs.append(x); ys.append(y); zs.append(z); seqids.append(sid)
        elif in_loop and cols and (line.startswith("_") or line.startswith("#") or not line.strip()):
            if xs:
                break  # finished atom_site loop
            in_loop = line.startswith("loop_")
            if not in_loop:
                cols = []
    if not xs:
        return None
    # Map to contiguous array indexed by seq id order
    order = np.argsort(seqids)
    coords = np.stack([
        np.asarray(xs, dtype=np.float32)[order],
        np.asarray(ys, dtype=np.float32)[order],
        np.asarray(zs, dtype=np.float32)[order],
    ], axis=1)
    return coords


def contact_map_from_coords(coords: np.ndarray, threshold: float = CONTACT_ANGSTROM) -> np.ndarray:
    """Boolean L×L contact map (Cα distance ≤ threshold). Excludes |i-j|<3."""
    L = coords.shape[0]
    # pairwise squared distances
    d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    cm = d2 <= (threshold ** 2)
    # remove local sequence neighbours
    idx = np.arange(L)
    cm &= np.abs(idx[:, None] - idx[None, :]) >= 3
    np.fill_diagonal(cm, False)
    return cm


def build_contact_maps(
    cfg: dict,
    bundle: DataBundle,
    *,
    download: bool = False,
    max_shards: Optional[int] = None,
    threshold: float = CONTACT_ANGSTROM,
) -> Dict[str, Path]:
    """Ensure CIFs for bundle proteins exist and write contact-map npz files.

    Returns protein_id -> path to .npz with keys: contact (bool LxL), coords (Lx3).
    Missing structures are skipped with a printed count — never invent contacts.
    """
    cache = Path(cfg["data"].get("cache_root") or cfg["data"].get("v2_cache_dir")) / f"contacts_{bundle.meta['cache_key']}"
    cache.mkdir(parents=True, exist_ok=True)
    index_path = cache / "contact_index.pkl"
    if index_path.exists() and not cfg["data"].get("rebuild", False) and not download:
        with open(index_path, "rb") as f:
            index = pickle.load(f)
        print(f"[structures] loaded contact index {index_path} ({len(index)} maps)")
        return index

    if download:
        download_structure_shards(cfg, max_shards=max_shards)

    needed: Set[str] = set()
    pid_to_name: Dict[str, str] = {}
    for split in (bundle.train, bundle.val, bundle.test):
        for pid, spath in zip(split.ids, split.structure_paths or []):
            if not spath:
                continue
            name = Path(spath).name
            if not name.endswith(".cif"):
                name = name + ".cif" if not name.endswith(".cif.gz") else name[:-3]
            needed.add(name)
            pid_to_name[pid] = name

    cifs = extract_needed_cifs(cfg, needed)
    index: Dict[str, Path] = {}
    n_fail_parse = 0
    n_ok = 0
    for pid, name in pid_to_name.items():
        cif = cifs.get(name)
        if cif is None:
            continue
        out = cache / f"{pid}.npz"
        if out.exists() and not cfg["data"].get("rebuild", False):
            index[pid] = out
            n_ok += 1
            continue
        coords = _ca_coords_from_cif(cif)
        if coords is None or len(coords) < 5:
            n_fail_parse += 1
            continue
        cm = contact_map_from_coords(coords, threshold=threshold)
        np.savez_compressed(out, contact=cm.astype(np.bool_), coords=coords.astype(np.float32))
        index[pid] = out
        n_ok += 1
    with open(index_path, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    summary = {
        "n_with_structure_path": len(pid_to_name),
        "n_cif_found": len(cifs),
        "n_contact_maps": n_ok,
        "n_parse_fail": n_fail_parse,
        "threshold_angstrom": threshold,
        "guardrail": "contact maps are aux/ablation only — GUARDRAILS: no signal as bolted feature",
    }
    (cache / "contacts_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[structures] contact maps: {n_ok}/{len(pid_to_name)} proteins "
          f"(cif_found={len(cifs)} parse_fail={n_fail_parse}) -> {cache}")
    print("[structures] NOTE: GUARDRAILS — contact maps are ablation/aux only, "
          "not on the headline HiGO-R3 path.")
    return index
