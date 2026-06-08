# app/core/search_fusion.py
import numpy as np
from rank_bm25 import BM25Okapi
from app.db.redis_client import redis_manager
from app.core.embedding import EmbeddingEngine
from app.config import settings
from redis.commands.search.query import Query
import uuid
import logging

logger = logging.getLogger("uvicorn.error")


class HybridSearchEngine:
    """Hybrid retrieval: sparse BM25 (in-memory) + dense HNSW (Redis),
    fused with manual Reciprocal Rank Fusion (RRF).
    """

    def __init__(self):
        self.embedding_engine = EmbeddingEngine()
        self.raw_chunks: list[str] = []
        self.bm25 = None

    def ingest_documents(
        self, corpus: list[str], chunk_size: int = 500, overlap: int = 100
    ):
        """Chunks plain text and registers tokens in the BM25 index."""
        processed_chunks = []
        step = max(1, chunk_size - overlap)  # guard against zero/negative stride
        for document in corpus:
            words = document.split()
            if not words:
                continue
            for i in range(0, len(words), step):
                chunk = " ".join(words[i : i + chunk_size])
                if chunk:
                    processed_chunks.append(chunk)

        self.raw_chunks = processed_chunks

        # Tokenize corpus for BM25 processing
        tokenized_corpus = [doc.lower().split(" ") for doc in self.raw_chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        logger.info(
            f"BM25 Token Ingestion complete: Registered {len(self.raw_chunks)} chunks."
        )

    async def sync_to_redis_vector_store(self):
        """Asynchronously writes the processed semantic vector space into Redis Stack."""
        if not self.raw_chunks:
            logger.info("No chunks to sync to Redis vector store.")
            return

        async with redis_manager.client.pipeline(transaction=True) as pipe:
            for chunk in self.raw_chunks:
                chunk_id = f"doc:{uuid.uuid4().hex}"
                vector = self.embedding_engine.get_embeddings(chunk)
                # Convert list of floats to raw bytes for Redis vector storage
                vector_bytes = np.array(vector, dtype=np.float32).tobytes()

                pipe.hset(
                    chunk_id,
                    mapping={"content": chunk, "vector": vector_bytes},
                )
            await pipe.execute()
        logger.info("Successfully mirrored raw text vectors to HNSW Redis instance.")

    async def execute_hybrid_query(self, query_text: str) -> list[str]:
        """Runs parallel BM25 + HNSW vector queries, blending with manual RRF.

        RRF_Score(d) = 1/(k + r_bm25(d)) + 1/(k + r_vector(d))
        where r(d) is the 1-based rank of d in each result list.
        """
        if not self.raw_chunks or self.bm25 is None:
            return []

        # 1. Sparse Keyword Search (BM25)
        tokenized_query = query_text.lower().split(" ")
        bm25_scores = self.bm25.get_scores(tokenized_query)
        # Sort indices by score descending, take a wider candidate pool
        top_bm25_indices = np.argsort(bm25_scores)[::-1][
            : settings.TOP_K_RETRIEVAL * 2
        ]
        bm25_ranked_results = [
            self.raw_chunks[idx]
            for idx in top_bm25_indices
            if bm25_scores[idx] > 0
        ]

        # 2. Dense Vector Similarity Search (Redis HNSW)
        query_vector = self.embedding_engine.get_embeddings(query_text)
        query_vector_bytes = np.array(query_vector, dtype=np.float32).tobytes()

        redis_query = (
            Query(
                f"(*)=>[KNN {settings.TOP_K_RETRIEVAL * 2} @vector $vec_param AS vector_score]"
            )
            .sort_by("vector_score")
            .return_fields("content", "vector_score")
            .dialect(2)
        )
        query_params = {"vec_param": query_vector_bytes}

        vector_ranked_results = []
        try:
            vector_results = await redis_manager.client.ft("document_idx").search(
                redis_query, query_params
            )
            vector_ranked_results = [doc.content for doc in vector_results.docs]
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"Vector search failed, falling back to BM25 only: {e}")

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = {}
        k = settings.RRF_K

        for rank, doc_content in enumerate(bm25_ranked_results, start=1):
            rrf_scores[doc_content] = rrf_scores.get(doc_content, 0.0) + 1.0 / (k + rank)

        for rank, doc_content in enumerate(vector_ranked_results, start=1):
            rrf_scores[doc_content] = rrf_scores.get(doc_content, 0.0) + 1.0 / (k + rank)

        sorted_docs = sorted(
            rrf_scores.items(), key=lambda item: item[1], reverse=True
        )
        final_context = [doc[0] for doc in sorted_docs[: settings.TOP_K_RETRIEVAL]]
        return final_context


hybrid_search_engine = HybridSearchEngine()
