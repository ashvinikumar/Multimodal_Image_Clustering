from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


class ResNet50Extractor:
    """Extracts L2-normalized 2048-D penultimate representations from ImageNet-V2 ResNet-50."""

    def __init__(self, batch_size: int = 32) -> None:
        self.batch_size = batch_size
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        backbone = models.resnet50(weights=weights)
        self.model = nn.Sequential(*list(backbone.children())[:-1]).to(self.device)
        self.model.eval()
        self.preprocess = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def extract(self, image_paths: Sequence[str | Path]) -> np.ndarray:
        batches: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(image_paths), self.batch_size):
                chunk = image_paths[start : start + self.batch_size]
                tensors = []
                for p in chunk:
                    with Image.open(p) as img:
                        tensors.append(self.preprocess(img.convert("RGB")))
                batch_tensor = torch.stack(tensors).to(self.device)
                feats = self.model(batch_tensor).flatten(start_dim=1)
                feats = nn.functional.normalize(feats, p=2, dim=1)
                batches.append(feats.cpu().numpy())
        return np.vstack(batches)
