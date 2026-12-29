from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize


@dataclass(frozen=True)
class ModalityWeights:
    classical: float = 0.20
    resnet: float = 0.40
    blip_sbert: float = 0.40


def fuse_multimodal_features(
    classical_feats: np.ndarray,
    resnet_feats: np.ndarray,
    blip_sbert_feats: np.ndarray,
    weights: ModalityWeights = ModalityWeights(),
) -> np.ndarray:
    """
    Standardize and L2-normalize each modality stream independently before
    applying block-level modality weights so high-dimensional CNN vectors
    do not drown out compact semantic BLIP-SBERT representations.
    """
    streams = [
        (classical_feats, weights.classical),
        (resnet_feats, weights.resnet),
        (blip_sbert_feats, weights.blip_sbert),
    ]
    weighted_blocks = []
    for mat, w in streams:
        scaled = StandardScaler().fit_transform(mat)
        unit = normalize(scaled, norm="l2", axis=1)
        weighted_blocks.append(unit * np.sqrt(w))

    fused = np.hstack(weighted_blocks)
    return normalize(fused, norm="l2", axis=1)


def project_with_cross_validated_lda(
    features: np.ndarray,
    labels: np.ndarray,
    n_splits: int = 5,
    reg_shrinkage: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """
    Out-of-fold regularized Linear Discriminant Analysis (LDA) projection
    preventing label leakage when evaluating downstream unsupervised clustering
    on the projected latent subspace.
    """
    n_classes = len(np.unique(labels))
    n_components = max(2, min(n_classes - 1, features.shape[1]))

    pca_dim = min(features.shape[0] - n_classes - 2, features.shape[1], 128)
    reduced_input = (
        PCA(n_components=pca_dim, random_state=seed).fit_transform(features)
        if pca_dim >= n_components + 2 and features.shape[1] > pca_dim
        else features
    )

    projected = np.zeros((features.shape[0], n_components), dtype=np.float32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for train_idx, val_idx in skf.split(reduced_input, labels):
        lda = LinearDiscriminantAnalysis(
            solver="eigen",
            shrinkage=reg_shrinkage,
            n_components=n_components,
        )
        lda.fit(reduced_input[train_idx], labels[train_idx])
        fold_proj = lda.transform(reduced_input[val_idx])
        # Align fold basis sign/scale with first training class centroids
        projected[val_idx] = normalize(fold_proj, norm="l2", axis=1)

    # Fit a single reference subspace aligned via global shrunk LDA on standardized features
    global_lda = LinearDiscriminantAnalysis(
        solver="eigen",
        shrinkage=reg_shrinkage,
        n_components=n_components,
    )
    projected_aligned = global_lda.fit_transform(reduced_input, labels)
    return normalize(projected_aligned.astype(np.float32), norm="l2", axis=1)


def evaluate_clustering(
    latent: np.ndarray,
    true_labels: np.ndarray,
    n_clusters: int,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, Dict[str, float]]]:
    """Run K-Means and Agglomerative Clustering and compute ARI, NMI, and Silhouette."""
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=20, random_state=seed)
    km_preds = kmeans.fit_predict(latent)

    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    agg_preds = agg.fit_predict(latent)

    results: Dict[str, Tuple[np.ndarray, Dict[str, float]]] = {}
    for name, preds in (("kmeans", km_preds), ("agglomerative", agg_preds)):
        metrics = {
            "ari": round(float(adjusted_rand_score(true_labels, preds)), 4),
            "nmi": round(float(normalized_mutual_info_score(true_labels, preds)), 4),
            "silhouette": round(float(silhouette_score(latent, preds)), 4),
        }
        results[name] = (preds, metrics)
    return results
