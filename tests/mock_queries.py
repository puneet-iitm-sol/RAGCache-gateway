# tests/mock_queries.py
"""Simple sequential smoke test for the gateway using httpx.

Run the server first:
    docker-compose up -d
    uvicorn app.main:app --host 127.0.0.1 --port 8000

Then run:
    python tests/mock_queries.py
"""
import asyncio
import httpx

BASE_URL = "http://127.0.0.1:8000"

QUERIES = [
    ("Unknown query (expect CACHE_MISS)",
     "What is the system policy for securing remote server access?"),
    ("Identical query (expect EXACT_CACHE_HIT)",
     "What is the system policy for securing remote server access?"),
    ("Paraphrase (expect SEMANTIC_CACHE_HIT)",
     "Can you tell me how to safely connect to servers remotely?"),
    ("Keyword query for GATE 2027 (tests BM25 exact-keyword path)",
     "What does GATE 2027 emphasize?"),
]


async def main():
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Health check
        try:
            h = await client.get(f"{BASE_URL}/health")
            print(f"[health] {h.status_code} {h.json()}\n")
        except Exception as e:
            print(f"[health] failed: {e}\n")

        for label, prompt in QUERIES:
            try:
                r = await client.post(f"{BASE_URL}/query", json={"prompt": prompt})
                data = r.json()
                print(f"=== {label} ===")
                print(f"  status         : {data.get('status')}")
                print(f"  execution_ms   : {data.get('execution_time_ms')}")
                print(f"  response_text  : {data.get('response_text')}")
                print(f"  context_used   : {data.get('context_used')}\n")
            except Exception as e:
                print(f"=== {label} === FAILED: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())
