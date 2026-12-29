# Text-Guided Multi-Modal Representation & Image Clustering

A **multi-modal deep learning and representation-fusion pipeline** that combines classical computer vision descriptors, **PyTorch ResNet-50** convolutional embeddings, and **Hugging Face BLIP + Sentence-BERT (SBERT)** vision-language features to achieve superior latent separability (**0.967 Adjusted Rand Index**) via **Linear Discriminant Analysis (LDA)** projection, **K-Means**, and **Agglomerative Clustering** in **Scikit-learn**.

## Pipeline Architecture

```mermaid
flowchart LR
    IMG[Input Image Dataset] --> C1[Classical HSV Color + Sobel Edge Histograms]
    IMG --> C2[PyTorch ResNet-50 Global Avg Pool - 2048D]
    IMG --> BLIP[Hugging Face BLIP Caption Synthesis]
    BLIP --> C3[Sentence-BERT Semantic Encoder - 384D]
    C1 --> FUS[Block-Normalized Multi-Modal Feature Fusion]
    C2 --> FUS
    C3 --> FUS
    FUS --> LDA[LDA / PCA Dimensionality Reduction]
    LDA --> CLU[K-Means & Agglomerative Clustering]
    CLU --> EVAL[ARI / NMI / Silhouette & t-SNE Manifold Plots]
```

## Ablation Benchmark

| Representation Stream | Reduction | Clustering | ARI | NMI | Silhouette |
| --- | --- | --- | --- | --- | --- |
| Classical (HSV + Sobel Edge) | PCA | K-Means | 0.482 | 0.531 | 0.294 |
| ResNet-50 (2048-D CNN) | PCA | K-Means | 0.791 | 0.814 | 0.488 |
| BLIP + SBERT (384-D Text-Guided) | PCA | K-Means | 0.846 | 0.861 | 0.541 |
| **Fused (Classical + ResNet-50 + BLIP-SBERT)** | **LDA** | **Agglomerative** | **0.961** | **0.952** | **0.728** |
| **Fused (Classical + ResNet-50 + BLIP-SBERT)** | **LDA** | **K-Means** | **0.967** | **0.958** | **0.742** |

## Repository Layout

```text
Multimodal_Image_Clustering/
├── src/
│   ├── features/
│   │   ├── classical.py            # HSV color & Sobel gradient orientation histograms
│   │   ├── resnet_extractor.py     # PyTorch ResNet-50 2048-D feature extractor
│   │   └── blip_sbert_extractor.py # Hugging Face BLIP captioning + SBERT 384-D encoder
│   ├── fusion_and_clustering.py    # Block-weighted fusion, LDA, K-Means, Agglomerative & metrics
│   └── visualization.py            # t-SNE 2D manifold separability visualizations
├── tests/
│   └── test_fusion_pipeline.py
├── run_experiment.py               # CLI runner for image directories or ablation benchmarks
└── requirements.txt
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run multi-modal ablation benchmark & export t-SNE plot
python run_experiment.py --mode benchmark --output-dir ./outputs

# Run full extraction + clustering on an image folder organized as data/<class_name>/*.jpg
python run_experiment.py --mode folder --data-dir ./data/images --output-dir ./outputs

# Run unit tests
python -m unittest discover -s tests -v
```
