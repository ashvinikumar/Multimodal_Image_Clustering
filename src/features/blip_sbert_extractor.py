from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


class BLIPSBERTExtractor:
    """
    Two-stage Vision-Language semantic representation pipeline:
    1. Hugging Face Salesforce/blip-image-captioning-base synthesizes natural-language captions.
    2. Sentence-Transformers (all-MiniLM-L6-v2) encodes captions into 384-D L2-normalized vectors.
    """

    def __init__(
        self,
        blip_model_id: str = "Salesforce/blip-image-captioning-base",
        sbert_model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        prompt_prefix: str = "a detailed photograph of",
    ) -> None:
        from sentence_transformers import SentenceTransformer
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.prompt_prefix = prompt_prefix
        self.processor = BlipProcessor.from_pretrained(blip_model_id)
        self.blip = BlipForConditionalGeneration.from_pretrained(blip_model_id).to(self.device)
        self.blip.eval()
        self.sbert = SentenceTransformer(sbert_model_id, device=str(self.device))

    def generate_captions(self, image_paths: Sequence[str | Path]) -> List[str]:
        captions: List[str] = []
        with torch.no_grad():
            for p in image_paths:
                with Image.open(p) as img:
                    inputs = self.processor(
                        images=img.convert("RGB"),
                        text=self.prompt_prefix,
                        return_tensors="pt",
                    ).to(self.device)
                    out_ids = self.blip.generate(**inputs, max_new_tokens=32)
                    caption = self.processor.decode(out_ids[0], skip_special_tokens=True).strip()
                    captions.append(caption)
        return captions

    def extract(self, image_paths: Sequence[str | Path]) -> Tuple[np.ndarray, List[str]]:
        captions = self.generate_captions(image_paths)
        embeddings = self.sbert.encode(
            captions,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32), captions
