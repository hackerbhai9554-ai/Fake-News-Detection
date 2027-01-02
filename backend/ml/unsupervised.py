"""
TruthLens AI — Phase 1: Unsupervised Learning & Exploratory Analysis
====================================================================

Demonstrates 5 unsupervised ML techniques for exploratory news analysis:
  1. K-Means Clustering         (groups similar claims/headlines into themes)
  2. DBSCAN                     (density-based clustering to spot outliers/noise)
  3. Agglomerative Clustering   (hierarchical topic grouping)
  4. PCA                        (2D dimensionality reduction for visualization)
  5. LDA Topic Modeling         (discovers latent vocabulary topics)

Also demonstrates **near-duplicate article discovery** via cosine similarity!

CRITICAL PRINCIPLE:
  Unsupervised algorithms NEVER label a claim as Fake or Real. They only reveal
  structure, themes, clusters, duplicate patterns, and unusual outliers for
  human review.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import LatentDirichletAllocation, PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import EN_PROCESSED_DIR, REPORTS_DIR


def _top_terms_per_cluster(tfidf_matrix, labels: np.ndarray, feature_names: np.ndarray, top_n: int = 8) -> Dict[str, List[str]]:
    summary = {}
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        mask = labels == cid
        if mask.sum() == 0:
            continue
        centroid = np.asarray(tfidf_matrix[mask].mean(axis=0)).ravel()
        top_idx = centroid.argsort()[::-1][:top_n]
        summary[f"cluster_{int(cid)}"] = [str(feature_names[i]) for i in top_idx]
    return summary


def run_unsupervised_analysis(dataset_name: str = "liar2", sample_size: int = 2500) -> dict:
    train_df = pd.read_csv(EN_PROCESSED_DIR / dataset_name / "train.csv")
    if len(train_df) > sample_size:
        df = train_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        df = train_df.reset_index(drop=True)

    texts = df["clean_text"].fillna("").astype(str).tolist()
    print(f"\n[unsupervised] Running on {dataset_name.upper()} (sample={len(df)})...")

    # Vectorize
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3, max_df=0.90)
    X_tfidf = tfidf.fit_transform(texts)
    feature_names = np.array(tfidf.get_feature_names_out())

    # Drop any row whose TF-IDF vector became all-zero (short headlines with rare words)
    # so cosine-based clustering (DBSCAN & Agglomerative) never divides by zero.
    nonzero_mask = np.asarray(X_tfidf.sum(axis=1)).ravel() > 0
    if not nonzero_mask.all():
        dropped = int((~nonzero_mask).sum())
        print(f"  Dropped {dropped} all-zero TF-IDF rows before cosine clustering.")
        df = df.loc[nonzero_mask].reset_index(drop=True)
        texts = [texts[i] for i in range(len(texts)) if nonzero_mask[i]]
        X_tfidf = X_tfidf[nonzero_mask]

    # Reduce to 50D latent space + L2-normalize (cosine-friendly Euclidean geometry)
    svd = TruncatedSVD(n_components=50, random_state=42)
    X_svd_raw = svd.fit_transform(X_tfidf)
    svd_nonzero = np.linalg.norm(X_svd_raw, axis=1) > 1e-8
    if not svd_nonzero.all():
        df = df.loc[svd_nonzero].reset_index(drop=True)
        texts = [texts[i] for i in range(len(texts)) if svd_nonzero[i]]
        X_tfidf = X_tfidf[svd_nonzero]
        X_svd_raw = X_svd_raw[svd_nonzero]
    X_svd = normalize(X_svd_raw)

    # 1. K-Means (test k=4..8 by silhouette score on sample)
    sil_scores = {}
    best_k, best_sil, best_km = 5, -1.0, None
    for k in (4, 5, 6, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_svd)
        sil = float(silhouette_score(X_svd, lbl, sample_size=min(1000, len(df)), random_state=42))
        sil_scores[str(k)] = round(sil, 4)
        if sil > best_sil:
            best_sil, best_k, best_km = sil, k, km
    km_labels = best_km.labels_
    km_terms = _top_terms_per_cluster(X_tfidf, km_labels, feature_names, top_n=7)
    print(f"  K-Means: best_k={best_k}, silhouette={best_sil:.4f}")

    # 2. DBSCAN (density-based anomaly/outlier detection in cosine SVD space)
    db = DBSCAN(eps=0.35, min_samples=10, metric="cosine")
    db_labels = db.fit_predict(X_svd)
    n_db_clusters = len(set(db_labels) - {-1})
    n_db_noise = int((db_labels == -1).sum())
    print(f"  DBSCAN: clusters={n_db_clusters}, outlier/noise points={n_db_noise} ({n_db_noise/len(df):.1%})")

    # 3. Agglomerative Clustering (hierarchical, on 1200 subset for speed & low RAM)
    agg_n = min(1200, len(df))
    agg = AgglomerativeClustering(n_clusters=best_k, metric="cosine", linkage="average")
    agg_labels = agg.fit_predict(X_svd[:agg_n])
    agg_sil = float(silhouette_score(X_svd[:agg_n], agg_labels))
    print(f"  Agglomerative (n={agg_n}, k={best_k}): silhouette={agg_sil:.4f}")

    # 4. PCA (2D projection for visualization)
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_svd)
    pca_var = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    print(f"  PCA 2D explained variance ratio: {pca_var}")

    # 5. LDA Topic Modeling (using raw term counts, NOT TF-IDF, as LDA models word counts)
    cnt_vec = CountVectorizer(max_features=3000, min_df=5, max_df=0.85)
    X_cnt = cnt_vec.fit_transform(texts)
    cnt_names = np.array(cnt_vec.get_feature_names_out())
    lda = LatentDirichletAllocation(n_components=6, max_iter=15, learning_method="online", random_state=42)
    lda.fit(X_cnt)
    lda_topics = {}
    for tid, comp in enumerate(lda.components_):
        top_idx = comp.argsort()[::-1][:8]
        lda_topics[f"topic_{tid}"] = [str(cnt_names[i]) for i in top_idx]
    print(f"  LDA: extracted {len(lda_topics)} latent topics.")

    # Near-duplicate discovery (high cosine similarity > 0.85, distinct rows)
    sim_sub_n = min(800, len(df))
    sim_mat = cosine_similarity(X_tfidf[:sim_sub_n])
    np.fill_diagonal(sim_mat, 0.0)
    pairs = np.argwhere(np.triu(sim_mat, k=1) >= 0.80)
    near_dups = []
    for i, j in pairs[:6]:
        near_dups.append({
            "similarity": round(float(sim_mat[i, j]), 4),
            "text_a": str(df.loc[i, "text"])[:140],
            "text_b": str(df.loc[j, "text"])[:140],
        })
    print(f"  Near-duplicate pairs (cos >= 0.80 in first {sim_sub_n} rows): {len(pairs)}")

    # Save PCA + KMeans & DBSCAN visualization
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sc1 = axes[0].scatter(X_2d[:, 0], X_2d[:, 1], c=km_labels, cmap="tab10", s=12, alpha=0.6)
    axes[0].set_title(f"{dataset_name.upper()} — PCA 2D colored by K-Means (k={best_k})")
    axes[0].set_xlabel(f"PC1 ({pca_var[0]:.1%} var)")
    axes[0].set_ylabel(f"PC2 ({pca_var[1]:.1%} var)")
    plt.colorbar(sc1, ax=axes[0], label="Cluster ID")

    noise_mask = db_labels == -1
    axes[1].scatter(X_2d[~noise_mask, 0], X_2d[~noise_mask, 1], c="steelblue", s=12, alpha=0.55, label="Core / Clustered")
    axes[1].scatter(X_2d[noise_mask, 0], X_2d[noise_mask, 1], c="crimson", s=16, alpha=0.75, marker="x", label="DBSCAN Outliers")
    axes[1].set_title(f"{dataset_name.upper()} — DBSCAN Outlier Discovery")
    axes[1].set_xlabel(f"PC1 ({pca_var[0]:.1%} var)")
    axes[1].set_ylabel(f"PC2 ({pca_var[1]:.1%} var)")
    axes[1].legend(fontsize=8)

    fig.suptitle("Exploratory Unsupervised Analysis (NOT Fake/Real Classification)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / f"{dataset_name}_unsupervised_pca_clusters.png", dpi=150)
    plt.close(fig)

    summary = {
        "dataset": dataset_name,
        "sample_size": len(df),
        "note": "Unsupervised methods are strictly exploratory (topic discovery, clustering, near-duplicates, outliers) — never Fake/Real verdicts.",
        "kmeans": {
            "silhouette_by_k": sil_scores,
            "best_k": best_k,
            "best_silhouette": round(best_sil, 4),
            "cluster_sizes": {f"cluster_{int(c)}": int((km_labels == c).sum()) for c in sorted(set(km_labels))},
            "top_terms": km_terms,
        },
        "dbscan": {
            "eps": 0.35,
            "min_samples": 10,
            "clusters_found": n_db_clusters,
            "outlier_count": n_db_noise,
            "outlier_fraction": round(n_db_noise / len(df), 4),
        },
        "agglomerative": {
            "subset_size": agg_n,
            "n_clusters": best_k,
            "silhouette": round(agg_sil, 4),
        },
        "pca_2d_explained_variance": pca_var,
        "lda_topics": lda_topics,
        "near_duplicate_pairs_found": int(len(pairs)),
        "near_duplicate_examples": near_dups,
    }

    with open(REPORTS_DIR / f"{dataset_name}_unsupervised_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    for ds in ("liar2", "fakenewsnet"):
        run_unsupervised_analysis(ds, sample_size=2500)
    print(f"\n[unsupervised] Saved exploratory reports & plots to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
