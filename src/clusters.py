import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score


def prepare_matrix(
    df, service_cols=("ID", "Distance(mi)", "Severity"), sample_size=30000, seed=42
):
    """Берёт выборку и стандартизирует признаки без цели."""
    if sample_size and len(df) > sample_size:
        sample = df.sample(n=sample_size, random_state=seed).copy()
    else:
        sample = df.copy()
    feat_cols = [c for c in sample.columns if c not in service_cols]
    X_raw = sample[feat_cols].fillna(sample[feat_cols].median())
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    return sample, feat_cols, X


def scan_kmeans(X, k_range=range(2, 11), seed=42):
    """Считает инерцию и силуэт для каждого k."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X)
        sil = silhouette_score(
            X, labels, sample_size=min(10000, len(X)), random_state=seed
        )
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
    return pd.DataFrame(rows)


def run_dbscan(X, eps=3.0, min_samples=15, seed=42):
    """Запускает DBSCAN и возвращает число кластеров, долю шума и силуэт без шума."""
    sub_idx = np.random.default_rng(seed).choice(
        len(X), size=min(10000, len(X)), replace=False
    )
    X_sub = X[sub_idx]
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_sub)
    noise_share = float((labels == -1).mean())
    mask = labels != -1
    n_clusters = len(set(labels[mask])) if mask.any() else 0
    if n_clusters >= 2:
        sil = float(
            silhouette_score(
                X_sub[mask],
                labels[mask],
                sample_size=min(5000, mask.sum()),
                random_state=seed,
            )
        )
    else:
        sil = np.nan
    return n_clusters, noise_share, sil
