from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class TextEmbedder:
    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
    ):
        self.model_id = model_id
        self.device = device
        self.model: SentenceTransformer | None = None

    def load(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_id, device=self.device)

    @property
    def dimension(self) -> int:
        self.load()
        return self.model.get_embedding_dimension()

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype="float32")
        self.load()
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        self.load()
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        vector = self.model.encode(
            [prefixed],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector.astype("float32")