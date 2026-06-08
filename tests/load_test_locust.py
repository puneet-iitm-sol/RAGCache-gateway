# tests/load_test_locust.py
from locust import HttpUser, task, between


class RAGGatewayLoadTester(HttpUser):
    wait_time = between(0.5, 2.0)  # Simulate real human click-delay variation

    @task(1)
    def execute_cache_evaluation_matrix(self):
        """Cycle through three query variants to exercise both cache layers:
        1) unknown query  -> CACHE_MISS (slow path)
        2) identical query -> Layer 1 exact hit (fast)
        3) paraphrase      -> Layer 2 semantic hit (fast)
        """
        query_sequence = [
            "What is the system policy for securing remote server access?",  # Miss
            "What is the system policy for securing remote server access?",  # Layer 1 hit
            "Can you tell me how to safely connect to servers remotely?",    # Layer 2 hit
        ]

        for query in query_sequence:
            payload = {"prompt": query}
            with self.client.post(
                "/query", json=payload, catch_response=True, name="/query"
            ) as response:
                if response.status_code == 200:
                    response.success()
                else:
                    response.failure(
                        f"Gateway Error: status code {response.status_code}"
                    )
