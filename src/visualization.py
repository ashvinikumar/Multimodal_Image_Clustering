from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.manifold import TSNE


def save_tsne_comparison(
    single_modality_feats: np.ndarray,
    fused_lda_feats: np.ndarray,
    labels: np.ndarray,
    output_path: str | Path,
    class_names: Sequence[str] | None = None,
    seed: int = 42,
) -> Path:
    """Render side-by-side t-SNE manifold separability plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    perplexity = min(30, max(5, (len(labels) - 1) // 4))
    tsne_single = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(
        single_modality_feats
    )
    tsne_fused = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(
        fused_lda_feats
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=160)
    unique_cls = np.unique(labels)

    for ax, coords, title in (
        (axes[0], tsne_single, "Single-Modality Baseline (t-SNE)"),
        (axes[1], tsne_fused, "Text-Guided Multi-Modal + LDA (t-SNE)"),
    ):
        for cls_id in unique_cls:
            mask = labels == cls_id
            lbl = class_names[int(cls_id)] if class_names and int(cls_id) < len(class_names) else f"Class {cls_id}"
            ax.scatter(coords[mask, 0], coords[mask, 1], s=22, alpha=0.82, label=lbl)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(alpha=0.18)

    axes[1].legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
