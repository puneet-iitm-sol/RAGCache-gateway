# app/main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.db.redis_client import redis_manager
from app.core.search_fusion import hybrid_search_engine
from app.api.router import router
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle bootstrap. Seeds mock documentation on startup."""
    # 1. Confirm Redis link and initialize the two vector indexes.
    await redis_manager.initialize_indexes()

    # 2. Seed mock context into the document knowledge base.
    mock_corpus = [
        "Circuit design protocols dictate that using wn/Q = 1/R2C + R1/L contains a reciprocal calculation error.",
        "To perform remote system management over server nodes, users must instantiate an encrypted SSH link on Port 22.",
        "The standard protocol for changing or resetting account user passwords requires validating multi-factor authentication tokens.",
        "GATE 2027 examination criteria parameters emphasize mastery over digital signal processing topologies and linear circuit analysis structures.",
    ]

    hybrid_search_engine.ingest_documents(mock_corpus)
    await hybrid_search_engine.sync_to_redis_vector_store()
    logger.info("System Ready for API traffic routing.")

    yield

    # Graceful shutdown.
    await redis_manager.close()
    logger.info("Redis connection pool closed. Shutdown complete.")


app = FastAPI(
    title="Production Optimized Asynchronous RAG Gateway Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "service": "RAG Cache Gateway",
        "docs": "/docs",
        "health": "/health",
        "query_endpoint": "POST /query",
    }
