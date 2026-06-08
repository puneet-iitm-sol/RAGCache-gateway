# app/core/embedding.py
from sentence_transformers import SentenceTransformer
from app.config import settings
import logging

logger = logging.getLogger("uvicorn.error")


class EmbeddingEngine:
    """Singleton wrapper around a Sentence-Transformers model.

    Loading the model once at bootstrap eliminates per-request cold-start
    penalties. The model is pinned to CPU to mimic a GPU-less deployment.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingEngine, cls).__new__(cls)
            logger.info(
                f"Loading Embedding Model: {settings.EMBEDDING_MODEL_NAME} onto CPU..."
            )
            # Explicitly force CPU inference to mimic deployment without dedicated GPUs
            cls._instance.model = SentenceTransformer(
                settings.EMBEDDING_MODEL_NAME, device="cpu"
            )
            logger.info("Embedding Model loaded successfully.")
        return cls._instance

    def get_embeddings(self, text: str) -> list[float]:
        """Generates a dense vector representation from a raw text string."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
