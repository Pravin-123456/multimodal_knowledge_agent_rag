from pathlib import Path
from typing import List, Union
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


class VisualEmbedder:
    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: str = "cpu",
    ):
        self.model_id = model_id
        self.device = device
        self.model = None
        self.processor = None

    def load(self):
        if self.model is None:
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = AutoModel.from_pretrained(self.model_id).to(self.device)
            self.model.eval()

    @property
    def dimension(self) -> int:
        self.load()
        cfg = self.model.config
        if hasattr(cfg, "projection_dim"):
            return cfg.projection_dim
        if hasattr(cfg, "vision_config") and hasattr(cfg.vision_config, "hidden_size"):
            return cfg.vision_config.hidden_size
        raise ValueError(f"Cannot determine embedding dimension for {self.model_id}")

    def _extract_tensor(self, output) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            return output
        if hasattr(output, "pooler_output") and output.pooler_output is not None:
            return output.pooler_output
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state[:, 0, :]
        if isinstance(output, (tuple, list)):
            return output[0]
        raise TypeError(f"Unsupported model output type: {type(output)}")

    @torch.inference_mode()
    def embed_images(
        self, image_paths: List[Union[str, Path]], batch_size: int = 16
    ) -> np.ndarray:
        if not image_paths:
            return np.empty((0, self.dimension), dtype="float32")
        self.load()

        all_features = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            pil_images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self.processor(
                images=pil_images, return_tensors="pt", padding=True
            ).to(self.device)
            features = self._extract_tensor(self.model.get_image_features(**inputs))
            features = torch.nn.functional.normalize(features, p=2, dim=-1)
            all_features.append(features.cpu().numpy().astype("float32"))
        return np.vstack(all_features)

    @torch.inference_mode()
    def embed_text_query(self, query: str) -> np.ndarray:
        self.load()
        inputs = self.processor(
            text=[query], return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        features = self._extract_tensor(self.model.get_text_features(**inputs))
        features = torch.nn.functional.normalize(features, p=2, dim=-1)
        return features.cpu().numpy().astype("float32")