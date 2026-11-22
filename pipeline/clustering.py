"""Clustering / embedding-geometry diagnostics -- Stage 8b of main.py.

Per research_workspace/literature/05_architecture_novelty.md Section 5, these
are SANITY-CHECK DIAGNOSTICS ONLY: UMAP (for a 2D look at the embedding
geometry), NMI/ARI/average-silhouette-width against a GO-derived label (the
scIB/scGPT-style battery), and a PCA eigenvalue spectrum. Nothing here feeds
back into model training or architecture -- GUARDRAILS.md records that shape
of mistake (cluster assignment feeding back into routing/loss) as already
failed under several names (dense local-evidence router, two-expert MoE
novelty gate), and 05_architecture_novelty.md Section 6 explicitly says to
skip any path where clustering feeds back into the model.

Flat function module, print-instrumented at every step, per this project's
style (pipeline/config.py, pipeline/go_vocabulary.py).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from pipeline.config import log

# Cap on k-means k and on silhouette sample size, so this stays CPU-cheap
# even if a run has many thousands of proteins (silhouette_score is O(n^2)).
MAX_K = 50
MAX_SILHOUETTE_SAMPLES = 5000


def _to_numpy(x: Any) -> np.ndarray:
    """Accept a torch.Tensor or anything array_like and return a plain ndarray."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _reduce_go_ids_to_label(go_ids_list: list, name: str) -> np.ndarray:
    """Reduce each protein's multi-label GO-id list to one comparison label.

    True top-level BP/MF/CC root classification needs the full GO DAG, which
    is more machinery than a diagnostic needs. Simple documented rule used
    instead: build a global frequency count of GO ids over this split, then
    label each protein with the single GO id in ITS OWN list that is most
    frequent globally (a cheap proxy for "its most generic/common
    annotation"). Proteins with an empty go_ids list get the sentinel label
    "UNKNOWN". This is a diagnostic reduction, not a biological claim.
    """
    freq = Counter()
    for ids in go_ids_list:
        freq.update(ids or [])
    print(f"[clustering] ({name}) {len(freq)} distinct GO ids seen across {len(go_ids_list)} proteins")

    labels = []
    for ids in go_ids_list:
        if not ids:
            labels.append("UNKNOWN")
            continue
        # most frequent globally among this protein's own ids; ties broken lexically
        best = max(ids, key=lambda go_id: (freq[go_id], go_id))
        labels.append(best)
    labels = np.array(labels)
    n_unique = len(set(labels.tolist()))
    print(f"[clustering] ({name}) reduced to {n_unique} distinct single-label classes (incl. UNKNOWN if present)")
    return labels


def _pca_eigenvalue_spectrum(embeddings: np.ndarray, name: str) -> dict:
    """Fit PCA on `embeddings` and print/report its explained-variance spectrum."""
    n_samples, n_dim = embeddings.shape
    n_components = min(n_samples, n_dim)
    if n_components < 2:
        print(f"[clustering] ({name}) too few samples/dims ({n_samples}x{n_dim}) for a PCA spectrum, skipping")
        return {"n_components": 0, "explained_variance_ratio": []}
    pca = PCA(n_components=n_components)
    pca.fit(embeddings)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    print(f"[clustering] ({name}) PCA eigenvalue spectrum over {n_components} components:")
    print(f"[clustering] ({name}) top-5 explained_variance_ratio: {np.round(evr[:5], 4).tolist()}")
    print(f"[clustering] ({name}) cumulative variance at k=5/10/20: "
          f"{cum[min(4, len(cum) - 1)]:.4f} / {cum[min(9, len(cum) - 1)]:.4f} / {cum[min(19, len(cum) - 1)]:.4f}")
    return {"n_components": int(n_components), "explained_variance_ratio": evr[:50].tolist()}


def _choose_k(labels: np.ndarray) -> int:
    """Non-learned rule: k = number of distinct reduced GO labels, capped to
    MAX_K so k-means/silhouette stay tractable on CPU."""
    n_unique = len(set(labels.tolist()))
    k = max(2, min(n_unique, MAX_K))
    print(f"[clustering] choosing k={k} (distinct reduced labels={n_unique}, cap={MAX_K})")
    return k


def _cluster_and_score(embeddings: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    """K-means cluster `embeddings`, then score cluster assignments against
    `labels` with NMI/ARI, and score the embedding geometry itself with
    average silhouette width. All three are diagnostics on representation
    quality, never fed back into training."""
    n_samples = embeddings.shape[0]
    k = _choose_k(labels)
    if n_samples <= k:
        print(f"[clustering] n_samples={n_samples} <= k={k}, cannot cluster meaningfully, skipping")
        return {"k": k, "nmi": None, "ari": None, "asw": None}

    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    cluster_ids = kmeans.fit_predict(embeddings)

    nmi = normalized_mutual_info_score(labels, cluster_ids)
    ari = adjusted_rand_score(labels, cluster_ids)
    print(f"[clustering] NMI(cluster_ids, go_derived_label)={nmi:.4f}")
    print(f"[clustering] ARI(cluster_ids, go_derived_label)={ari:.4f}")

    sample_size = min(n_samples, MAX_SILHOUETTE_SAMPLES)
    asw = silhouette_score(embeddings, cluster_ids, sample_size=sample_size, random_state=seed)
    print(f"[clustering] average silhouette width (ASW), sample_size={sample_size}: {asw:.4f}")

    return {"k": int(k), "nmi": float(nmi), "ari": float(ari), "asw": float(asw)}


def _umap_projection(embeddings: np.ndarray, out_dir: Path, color_by: np.ndarray, seed: int) -> str:
    """Compute a 2D UMAP projection for visualization and save it. Falls back
    to sklearn's TSNE, then plain PCA, if umap-learn is not importable --
    CPU-bound either way, fine on this machine's 128 CPUs without a GPU."""
    n_samples = embeddings.shape[0]
    if n_samples < 4:
        print(f"[clustering] only {n_samples} samples, too few for a 2D projection, skipping")
        return ""
    method = "umap"
    try:
        import umap

        reducer = umap.UMAP(n_components=2, random_state=seed)
        coords = reducer.fit_transform(embeddings)
    except ImportError:
        print("[clustering] umap-learn not importable, falling back to sklearn TSNE")
        method = "tsne"
        try:
            from sklearn.manifold import TSNE

            coords = TSNE(n_components=2, random_state=seed, init="pca").fit_transform(embeddings)
        except Exception as exc:
            print(f"[clustering] TSNE failed ({exc}), falling back to plain PCA(2)")
            method = "pca"
            coords = PCA(n_components=2).fit_transform(embeddings)

    npy_path = out_dir / "clustering_projection_2d.npy"
    np.save(npy_path, coords)
    print(f"[clustering] saved {method} 2D projection ({coords.shape}) to {npy_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _, color_codes = np.unique(color_by, return_inverse=True)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(coords[:, 0], coords[:, 1], c=color_codes, cmap="tab20", s=8, alpha=0.7)
        ax.set_title(f"{method.upper()} projection of train embeddings (colored by reduced GO label)")
        png_path = out_dir / "clustering_projection_2d.png"
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[clustering] saved scatter plot to {png_path}")
    except Exception as exc:
        print(f"[clustering] plotting failed ({exc}), .npy projection was still saved")

    return method


def run_clustering_diagnostics(features: dict, cfg: dict, out_dir) -> dict:
    """Entry point called by main.py Stage 8.

    Diagnostic-only: UMAP/t-SNE 2D projection, NMI/ARI/ASW against a
    GO-derived label, and PCA eigenvalue spectra pre- vs post-selection.
    Never claims a model improvement, never feeds back into training.
    """
    out_dir = Path(out_dir)
    log("clustering", "Stage 8b: clustering/UMAP/PCA diagnostics (sanity checks only, not a model component)")

    train_split = features["train"]
    embeddings = _to_numpy(train_split["embeddings"])  # (n, hidden_dim_selected)
    go_ids_list = train_split["go_ids"]
    seed = int(cfg.get("seed", 0))
    print(f"[clustering] train embeddings shape={embeddings.shape}, n_proteins={len(go_ids_list)}")

    labels = _reduce_go_ids_to_label(go_ids_list, "train")

    cluster_scores = _cluster_and_score(embeddings, labels, seed)

    projection_method = _umap_projection(embeddings, out_dir, labels, seed)

    # Post-selection spectrum: PCA computed directly on the (already
    # selected, lower-dim) embeddings in `features`, to see how much further
    # compressible structure remains.
    post_selection_spectrum = _pca_eigenvalue_spectrum(embeddings, "post-selection")

    # Pre-selection spectrum: reuse feature_selection.py's own
    # explained_variance_ratio (computed against the original high-dim
    # embeddings before truncation) if it is present in `features`, per the
    # brief's instruction to reuse it rather than recompute. We cannot
    # recompute a genuine pre-selection PCA ourselves because the original
    # full-dimensional embeddings are not threaded through `features`.
    pre_selection_evr = train_split.get("explained_variance_ratio")
    if pre_selection_evr is not None:
        pre_selection_evr = _to_numpy(pre_selection_evr)
        cum = np.cumsum(pre_selection_evr)
        print(f"[clustering] (pre-selection, from feature_selection.py) "
              f"n_components={train_split.get('n_components')}, "
              f"top-5 explained_variance_ratio: {np.round(pre_selection_evr[:5], 4).tolist()}, "
              f"cumulative variance at full retained k: {cum[-1]:.4f}")
        pre_selection_spectrum = {
            "n_components": int(train_split.get("n_components", len(pre_selection_evr))),
            "explained_variance_ratio": pre_selection_evr[:50].tolist(),
        }
    else:
        print("[clustering] features['explained_variance_ratio'] not present -- "
              "cannot report a pre-selection spectrum, only post-selection above")
        pre_selection_spectrum = {"n_components": 0, "explained_variance_ratio": []}

    selection_method = train_split.get("selection_method")
    print(f"[clustering] selection_method={selection_method!r} -- "
          f"comparing pre- vs post-selection spectra is a sanity check on whether "
          f"selection preserved cluster structure, not evidence of a model improvement by itself")

    summary = {
        "status": "diagnostics_only",
        "n_proteins": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "n_distinct_go_labels": int(len(set(labels.tolist()))),
        "k": cluster_scores["k"],
        "nmi": cluster_scores["nmi"],
        "ari": cluster_scores["ari"],
        "asw": cluster_scores["asw"],
        "projection_method": projection_method,
        "selection_method": selection_method,
        "pre_selection_pca": pre_selection_spectrum,
        "post_selection_pca": post_selection_spectrum,
    }

    summary_path = out_dir / "clustering_diagnostics.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[clustering] wrote diagnostics summary to {summary_path}")
    print(f"[clustering] SUMMARY (diagnostic only, not fed back into training): {json.dumps(summary, indent=2)}")

    return summary
