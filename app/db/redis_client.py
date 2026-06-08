# app/db/redis_client.py
import redis.asyncio as aioredis
from redis.asyncio.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.field import TextField, VectorField
from app.config import settings
import logging

logger = logging.getLogger("uvicorn.error")


class RedisClientManager:
    """Manages an async connection pool and the two vector search indexes.

    document_idx -> parsed knowledge-base text chunks
    cache_idx    -> historic user questions and answers (semantic cache)
    """

    def __init__(self):
        self.pool = aioredis.ConnectionPool(
            host=settings.REDIS_HOST,
            port=settings.REDIS_PORT,
            # Must be False to cleanly parse raw binary floats/strings
            decode_responses=False,
            max_connections=100,
        )
        self.client = aioredis.Redis(connection_pool=self.pool)

    async def initialize_indexes(self):
        """Creates the necessary schema indexes within Redis Stack memory space."""

        # 1. Document Index (HNSW Vector Field + Text field)
        try:
            doc_definition = IndexDefinition(prefix=["doc:"], index_type=IndexType.HASH)
            await self.client.ft("document_idx").create_index(
                (
                    TextField("content"),
                    VectorField(
                        "vector",
                        "HNSW",
                        {
                            "TYPE": "FLOAT32",
                            "DIM": settings.VECTOR_DIMENSION,
                            "DISTANCE_METRIC": "COSINE",
                        },
                    ),
                ),
                definition=doc_definition,
            )
            logger.info("Created structural Redis Index: document_idx")
        except Exception:
            logger.info("Redis document_idx already initialized, skipping creation.")

        # 2. Cache Index (HNSW Vector Field for fast semantic lookup)
        try:
            cache_definition = IndexDefinition(
                prefix=["cache:"], index_type=IndexType.HASH
            )
            await self.client.ft("cache_idx").create_index(
                (
                    TextField("query_text"),
                    TextField("response_text"),
                    VectorField(
                        "query_vector",
                        "HNSW",
                        {
                            "TYPE": "FLOAT32",
                            "DIM": settings.VECTOR_DIMENSION,
                            "DISTANCE_METRIC": "COSINE",
                        },
                    ),
                ),
                definition=cache_definition,
            )
            logger.info("Created structural Redis Index: cache_idx")
        except Exception:
            logger.info("Redis cache_idx already initialized, skipping creation.")

    async def ping(self) -> bool:
        """Lightweight connectivity check used during startup."""
        return await self.client.ping()

    async def close(self):
        await self.client.aclose()


redis_manager = RedisClientManager()
