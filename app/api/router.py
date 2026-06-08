# app/api/router.py
from fastapi import APIRouter
from pydantic import BaseModel
import numpy as np
import time
import uuid
import hashlib
from app.db.redis_client import redis_manager
from app.core.embedding import EmbeddingEngine
from app.core.search_fusion import hybrid_search_engine
from app.config import settings
from redis.commands.search.query import Query

router = APIRouter()
embedding_engine = EmbeddingEngine()


class QueryRequest(BaseModel):
    prompt: str


class QueryResponse(BaseModel):
    status: str  # "EXACT_CACHE_HIT", "SEMANTIC_CACHE_HIT", or "CACHE_MISS"
    execution_time_ms: float
    response_text: str
    context_used: list[str]


def simulate_local_llm_inference(prompt: str, context: list[str]) -> str:
    """Mock local LLM compiler. Simulates inference latency so the cache
    layers show a measurable speed-up versus a cache miss."""
    time.sleep(1.2)  # Simulate localized model inference wait-time
    return f"[Generated Answer based on {len(context)} facts] for query: '{prompt}'"


@router.get("/health")
async def health_check():
    """Simple liveness/readiness probe."""
    try:
        ok = await redis_manager.ping()
        return {"status": "ok", "redis": bool(ok)}
    except Exception as e:
        return {"status": "degraded", "redis": False, "detail": str(e)}


@router.post("/query", response_model=QueryResponse)
async def process_gateway_query(request: QueryRequest):
    start_time = time.perf_counter()
    cleaned_prompt = request.prompt.strip()

    # --- LAYER 1: EXACT STRING CACHE LOOKUP ---
    # Hash prompt to avoid key spacing corruptions / arbitrary key contents.
    prompt_hash = hashlib.sha256(cleaned_prompt.encode("utf-8")).hexdigest()
    exact_cache_key = f"exact_cache:{prompt_hash}"

    cached_exact_response = await redis_manager.client.get(exact_cache_key)
    if cached_exact_response:
        elapsed = (time.perf_counter() - start_time) * 1000
        return QueryResponse(
            status="EXACT_CACHE_HIT",
            execution_time_ms=round(elapsed, 2),
            response_text=cached_exact_response.decode("utf-8"),
            context_used=[],
        )

    # --- LAYER 2: SEMANTIC VECTOR CACHE LOOKUP ---
    query_vector = embedding_engine.get_embeddings(cleaned_prompt)
    query_vector_bytes = np.array(query_vector, dtype=np.float32).tobytes()

    cache_query = (
        Query("(*)=>[KNN 1 @query_vector $vec_param AS cache_score]")
        .sort_by("cache_score")
        .return_fields("query_text", "response_text", "cache_score")
        .dialect(2)
    )

    try:
        cache_results = await redis_manager.client.ft("cache_idx").search(
            cache_query, {"vec_param": query_vector_bytes}
        )
    except Exception:
        cache_results = None

    if cache_results and cache_results.docs:
        closest_match = cache_results.docs[0]
        # Redis HNSW Cosine "distance" = (1 - Cosine Similarity)
        calculated_similarity = 1.0 - float(closest_match.cache_score)

        if calculated_similarity >= settings.SEMANTIC_CACHE_THRESHOLD:
            response_text = closest_match.response_text
            if isinstance(response_text, bytes):
                response_text = response_text.decode("utf-8")
            origin_key = closest_match.query_text
            if isinstance(origin_key, bytes):
                origin_key = origin_key.decode("utf-8")

            # Promote into Layer 1 (exact cache) for an instant hit next time.
            await redis_manager.client.setex(exact_cache_key, 3600, response_text)

            elapsed = (time.perf_counter() - start_time) * 1000
            return QueryResponse(
                status="SEMANTIC_CACHE_HIT",
                execution_time_ms=round(elapsed, 2),
                response_text=response_text,
                context_used=[f"Cached Origin Key: {origin_key}"],
            )

    # --- PIPELINE CACHE MISS: EXECUTE RETRIEVAL & INFERENCE ---
    # 1. Hybrid contextual retrieval via custom RRF search.
    retrieved_context = await hybrid_search_engine.execute_hybrid_query(cleaned_prompt)

    # 2. Local inference (mocked).
    generated_answer = simulate_local_llm_inference(cleaned_prompt, retrieved_context)

    # 3. Populate Layer 1 (exact hash cache) with a 1-hour TTL.
    await redis_manager.client.setex(exact_cache_key, 3600, generated_answer)

    # 4. Populate Layer 2 (semantic vector cache) for paraphrase hits.
    new_cache_id = f"cache:{uuid.uuid4().hex}"
    await redis_manager.client.hset(
        new_cache_id,
        mapping={
            "query_text": cleaned_prompt,
            "response_text": generated_answer,
            "query_vector": query_vector_bytes,
        },
    )

    elapsed = (time.perf_counter() - start_time) * 1000
    return QueryResponse(
        status="CACHE_MISS",
        execution_time_ms=round(elapsed, 2),
        response_text=generated_answer,
        context_used=retrieved_context,
    )
