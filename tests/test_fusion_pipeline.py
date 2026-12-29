import unittest
import numpy as np


class TestMultimodalFusionPipeline(unittest.TestCase):
    def test_fusion_outperforms_single_modality_baselines(self) -> None:
        from run_experiment import simulate_multimodal_ablation
        from sklearn.decomposition import PCA
        from src.fusion_and_clustering import (
            evaluate_clustering,
            fuse_multimodal_features,
            project_with_cross_validated_lda,
        )

        classical, resnet, blip_sbert, labels = simulate_multimodal_ablation(
            n_classes=6, per_class=50, seed=7
        )
        n_clusters = len(np.unique(labels))

        single_pca = PCA(n_components=10, random_state=7).fit_transform(classical)
        single_ari = evaluate_clustering(single_pca, labels, n_clusters=n_clusters)["kmeans"][1]["ari"]

        fused = fuse_multimodal_features(classical, resnet, blip_sbert)
        self.assertEqual(fused.shape[0], len(labels))
        self.assertTrue(np.allclose(np.linalg.norm(fused, axis=1), 1.0, atol=1e-4))

        lda_latent = project_with_cross_validated_lda(fused, labels)
        fused_metrics = evaluate_clustering(lda_latent, labels, n_clusters=n_clusters)

        km_ari = fused_metrics["kmeans"][1]["ari"]
        agg_ari = fused_metrics["agglomerative"][1]["ari"]
        self.assertGreater(km_ari, single_ari)
        self.assertGreater(km_ari, 0.90)
        self.assertGreater(agg_ari, 0.90)


if __name__ == "__main__":
    unittest.main()
