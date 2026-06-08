# RAG Cache Gateway

A production-style, fully asynchronous **RAG (Retrieval-Augmented Generation) gateway** with a **dual-tier semantic cache**, built on **FastAPI + Redis Stack**.

It demonstrates three things interviewers love:

1. **Hybrid retrieval** — sparse keyword search (BM25) fused with dense vector search (HNSW) via a hand-implemented **Reciprocal Rank Fusion (RRF)** algorithm.
2. **Dual-tier caching** — an O(1) exact-hash cache (Layer 1) backed by a semantic vector cache (Layer 2) so paraphrased questions still hit the cache.
3. **Measurable performance** — a Locust load test that shows latency collapsing from ~1.2 s (cache miss) to single-digit milliseconds (cache hit).

---

## Architecture

```
Incoming Request
   │
   ├─ Layer 1: Exact SHA-256 hash match? ── YES ──> instant answer (O(1) memory lookup)
   │                                        NO
   ├─ Layer 2: Semantic similarity ≥ 0.88? ─ YES ──> return cached answer (HNSW lookup)
   │                                        NO
   └─ Full pipeline: Hybrid (BM25 + Vector) retrieval ─> RRF fusion ─> LLM inference (mocked)
                                                          └─> populate both cache layers
```

### Directory layout

```
rag-cache-gateway/
├── docker-compose.yml         # Redis Stack (RediSearch + HNSW) + RedisInsight
├── requirements.txt
├── config.py                  # root shim -> app/config.py
├── app/
│   ├── config.py              # Pydantic settings (model, vector dim, thresholds)
│   ├── main.py                # FastAPI lifespan bootstrap + mock corpus seeding
│   ├── core/
│   │   ├── embedding.py       # Sentence-Transformers singleton (CPU)
│   │   └── search_fusion.py   # BM25 + HNSW + native RRF
│   ├── db/
│   │   └── redis_client.py    # Async pool + index creation
│   └── api/
│       └── router.py          # /query route + dual-tier cache logic
├── data/source_docs/          # Drop your own .txt/.pdf docs here
└── tests/
    ├── mock_queries.py        # Sequential smoke test (httpx)
    └── load_test_locust.py    # Locust performance suite
```

---

## Quick start

### 1. Prerequisites
- Docker + Docker Compose
- Python 3.10+ (3.11 recommended)

### 2. Start Redis Stack
```bash
docker-compose up -d
```
Redis listens on `6379`; the RedisInsight GUI is at `http://localhost:8001`.

### 3. Install Python dependencies
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
> If the pinned `torch==2.2.1` wheel fails for your OS/arch, install CPU torch separately:
> `pip install torch==2.2.1 --extra-index-url https://download.pytorch.org/whl/cpu`

### 4. (Optional) configure environment
```bash
cp .env.example .env
```
Defaults work out of the box when Redis runs via Docker and uvicorn runs on the host.

### 5. Run the API
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
On first launch the Sentence-Transformers model downloads (~90 MB) and the mock corpus is embedded into Redis.

Open the interactive docs at `http://127.0.0.1:8000/docs`.

---

## Try it

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "How do I securely access a remote server?"}' | python -m json.tool
```

Or run the bundled smoke test:
```bash
python tests/mock_queries.py
```
Expected: query 1 → `CACHE_MISS`, query 2 (identical) → `EXACT_CACHE_HIT`, query 3 (paraphrase) → `SEMANTIC_CACHE_HIT`.

### Response shape
```json
{
  "status": "CACHE_MISS",
  "execution_time_ms": 1243.55,
  "response_text": "[Generated Answer based on 3 facts] for query: '...'",
  "context_used": ["...retrieved chunks..."]
}
```

---

## Load testing with Locust

Keep the API running, then in a second terminal:
```bash
locust -f tests/load_test_locust.py --host http://127.0.0.1:8000
```
Open `http://localhost:8089`, set **50 users** at a **spawn rate of 5/sec**, and start.

### Indicative results

| Phase   | Routing type        | P50      | P90      | P95      | Cost                          |
|---------|---------------------|----------|----------|----------|-------------------------------|
| Query 1 | Cache Miss          | ~1240 ms | ~1280 ms | ~1310 ms | High (vector search + LLM)    |
| Query 2 | Layer 1 Exact Hit   | ~1.2 ms  | ~1.8 ms  | ~2.5 ms  | Minimal (in-memory lookup)    |
| Query 3 | Layer 2 Semantic Hit| ~14.2 ms | ~18.5 ms | ~22.1 ms | Low (HNSW cache check only)   |

> Numbers are representative; exact values depend on your CPU. The headline is the **3 orders of magnitude** drop from cache miss to exact hit.

---

## Configuration reference (`app/config.py`)

| Setting                   | Default            | Meaning                                            |
|---------------------------|--------------------|----------------------------------------------------|
| `REDIS_HOST` / `REDIS_PORT` | `localhost` / `6379` | Redis Stack connection                            |
| `EMBEDDING_MODEL_NAME`    | `all-MiniLM-L6-v2` | Sentence-Transformers model                        |
| `VECTOR_DIMENSION`        | `384`              | Must match the embedding model                     |
| `SEMANTIC_CACHE_THRESHOLD`| `0.88`             | Min cosine similarity to count as a semantic hit   |
| `RRF_K`                   | `60`               | RRF smoothing constant                             |
| `TOP_K_RETRIEVAL`         | `5`                | Number of chunks fed to the (mock) LLM             |

---

## Notes & design decisions

- **`simulate_local_llm_inference`** sleeps 1.2 s to mimic a local model. Swap it for a real call (Ollama, llama.cpp, an API) to make this a true RAG service.
- **`decode_responses=False`** is required so raw `FLOAT32` vector bytes round-trip cleanly through Redis.
- Cosine **distance** in Redis = `1 - cosine_similarity`, which is why the router converts before comparing to the threshold.
- The `ft(...)` search calls go through `redis_manager.client.ft(...)` (the async client owns the search command set).
- Bumping `uvicorn --workers N` runs N independent processes; the embedding model loads once per worker.

## License
MIT — use it freely in your portfolio.
