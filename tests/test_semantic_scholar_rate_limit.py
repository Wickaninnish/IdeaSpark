import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from ideaspark.tools import semantic_scholar as ss


class _DummyHttpxClient:
    def __init__(self, handler):
        self._handler = handler

    def request(self, method, endpoint, params=None, json=None):
        return self._handler(method, endpoint, params=params, json=json)

    def close(self):
        return None


def test_parse_retry_after_supports_seconds_and_http_date():
    seconds = ss.SemanticScholarClient._parse_retry_after("7")
    http_date = ss.SemanticScholarClient._parse_retry_after("Wed, 21 Oct 2030 07:28:00 GMT")

    assert seconds == 7.0
    assert http_date is not None
    assert http_date > 0


def test_handle_429_uses_retry_after_and_updates_shared_interval(monkeypatch):
    ss.SemanticScholarClient._rate_limiters.clear()
    monkeypatch.setattr(ss.httpx, "Client", lambda *args, **kwargs: _DummyHttpxClient(lambda *a, **k: None))

    client = ss.SemanticScholarClient(api_key="test-key")
    request = httpx.Request("GET", "https://api.semanticscholar.org/graph/v1/paper/search")
    response = httpx.Response(429, request=request, headers={"Retry-After": "2"})

    wait_time = client._handle_429_response(response, attempt=1)

    assert wait_time == 2.0
    assert client._rate_limiter.get_min_interval() >= 2.0
    client.close()


def test_shared_rate_limiter_serializes_concurrent_clients(monkeypatch):
    ss.SemanticScholarClient._rate_limiters.clear()
    monkeypatch.setattr(ss.SemanticScholarClient, "AUTHENTICATED_REQUEST_INTERVAL", 0.05)

    call_times = []
    lock = threading.Lock()

    def handler(method, endpoint, params=None, json=None):
        with lock:
            call_times.append(time.monotonic())
        request = httpx.Request(method, f"https://api.semanticscholar.org{endpoint}")
        return httpx.Response(200, request=request, json={"data": []})

    monkeypatch.setattr(ss.httpx, "Client", lambda *args, **kwargs: _DummyHttpxClient(handler))

    clients = [ss.SemanticScholarClient(api_key="shared-key") for _ in range(3)]
    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(client.search_papers, "graph neural network", limit=1, year="2024-2026")
                for client in clients
            ]
            for future in futures:
                assert future.result() == []
    finally:
        for client in clients:
            client.close()

    deltas = [later - earlier for earlier, later in zip(call_times, call_times[1:])]
    assert len(call_times) == 3
    assert deltas
    assert min(deltas) >= 0.045
