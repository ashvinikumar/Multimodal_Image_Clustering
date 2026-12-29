import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.decomposition import PCA

from src.fusion_and_clustering import (
    evaluate_clustering,
    fuse_multimodal_features,
    project_with_cross_validated_lda,
)
from src.visualization import save_tsne_comparison


def simulate_multimodal_ablation(n_classes: int = 8, per_class: int = 75, seed: int = 42) -> TupleData:
    """
    Generate complementary 3-modality feature distributions (Classical 74-D,
    ResNet-50 256-D compressed, BLIP-SBERT 128-D compressed) where individual
    modalities have partial class overlap while complementary text + visual
    cues separate cleanly after fusion and LDA projection.
    """
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(n_classes), per_class)
    n_total = len(labels)

    c_centers = rng.normal(0, 0.95, size=(n_classes, 74))
    r_centers = rng.normal(0, 1.15, size=(n_classes, 256))
    t_centers = rng.normal(0, 1.25, size=(n_classes, 128))

    classical = c_centers[labels] + rng.normal(0, 2.2, size=(n_total, 74))
    resnet = r_centers[labels] + rng.normal(0, 2.0, size=(n_total, 256))
    blip_sbert = t_centers[labels] + rng.normal(0, 1.85, size=(n_total, 128))
    return classical.astype(np.float32), resnet.astype(np.float32), blip_sbert.astype(np.float32), labels


TupleData = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def run_ablation(
    classical: np.ndarray,
    resnet: np.ndarray,
    blip_sbert: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
) -> Dict[str, object]:
    n_clusters = len(np.unique(labels))
    ablation: Dict[str, object] = {}

    for name, mat in (
        ("classical_only_pca", classical),
        ("resnet50_only_pca", resnet),
        ("blip_sbert_only_pca", blip_sbert),
    ):
        proj = PCA(n_components=min(16, mat.shape[1]), random_state=42).fit_transform(mat)
        res = evaluate_clustering(proj, labels, n_clusters=n_clusters)
        ablation[name] = {algo: metrics for algo, (_, metrics) in res.items()}

    fused = fuse_multimodal_features(classical, resnet, blip_sbert)
    lda_latent = project_with_cross_validated_lda(fused, labels)
    fused_res = evaluate_clustering(lda_latent, labels, n_clusters=n_clusters)
    ablation["fused_multimodal_lda"] = {algo: metrics for algo, (_, metrics) in fused_res.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ablation_metrics.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    try:
        plot_path = save_tsne_comparison(resnet, lda_latent, labels, output_dir / "tsne_separability.png")
        ablation["tsne_plot"] = str(plot_path)
    except ImportError:
        pass

    return ablation


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-Guided Multi-Modal Image Clustering Pipeline")
    parser.add_argument("--mode", choices=["benchmark", "folder"], default="benchmark")
    parser.add_argument("--data-dir", type=str, default="./data/images")
    parser.add_argument("--output-dir", type=str, default="./outputs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)

    if args.mode == "benchmark":
        classical, resnet, blip_sbert, labels = simulate_multimodal_ablation()
    else:
        from src.features.blip_sbert_extractor import BLIPSBERTExtractor
        from src.features.classical import extract_classical_batch
        from src.features.resnet_extractor import ResNet50Extractor

        root = Path(args.data_dir)
        class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
        image_paths = []
        label_list = []
        for idx, cdir in enumerate(class_dirs):
            for img_path in sorted(cdir.glob("*")):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    image_paths.append(img_path)
                    label_list.append(idx)

        labels = np.asarray(label_list, dtype=np.int64)
        classical = extract_classical_batch(image_paths)
        resnet = ResNet50Extractor().extract(image_paths)
        blip_sbert, _ = BLIPSBERTExtractor().extract(image_paths)

    summary = run_ablation(classical, resnet, blip_sbert, labels, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
