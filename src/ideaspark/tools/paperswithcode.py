"""Papers With Code API Client for IdeaSpark Agentic Search.

Provides access to state-of-the-art results, papers with code,
and method/model information so agents can find baselines, SOTA
leaderboards, and implementations during their reasoning.
"""

import json
import logging
import time
from typing import Optional

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)

# 熔断器：记录失效的 SOTA 端点，避免反复请求返回 HTML 的端点
_circuit_breaker: dict[str, dict] = {}  # endpoint -> {"fail_count": int, "last_fail_time": float, "open": bool}
_CIRCUIT_THRESHOLD = 2  # 连续2次非JSON响应后熔断
_CIRCUIT_RESET_SECONDS = 3600  # 1小时后重置熔断器


def _is_circuit_open(endpoint: str) -> bool:
    """检查端点是否被熔断。"""
    if endpoint not in _circuit_breaker:
        return False
    cb = _circuit_breaker[endpoint]
    if not cb["open"]:
        return False
    # 超过重置时间后自动关闭熔断器
    if time.time() - cb["last_fail_time"] > _CIRCUIT_RESET_SECONDS:
        _circuit_breaker.pop(endpoint, None)
        logger.info(f"Circuit breaker reset for PWC endpoint: {endpoint}")
        return False
    return True


def _record_circuit_failure(endpoint: str):
    """记录端点失败，达到阈值后开启熔断。"""
    if endpoint not in _circuit_breaker:
        _circuit_breaker[endpoint] = {"fail_count": 0, "last_fail_time": 0, "open": False}
    cb = _circuit_breaker[endpoint]
    cb["fail_count"] += 1
    cb["last_fail_time"] = time.time()
    if cb["fail_count"] >= _CIRCUIT_THRESHOLD:
        cb["open"] = True
        logger.warning(f"Circuit breaker OPEN for PWC endpoint: {endpoint}")


class PapersWithCodeClient:
    """Papers With Code API client.

    Provides access to:
    - Paper search (with code links)
    - SOTA leaderboards (task + dataset)
    - Method/model search
    """

    def __init__(self, base_url: Optional[str] = None):
        """Initialize Papers With Code client.

        Args:
            base_url: API base URL (defaults to settings)
        """
        settings = get_settings()
        self.base_url = base_url or settings.pwc_api_url

        self.client = httpx.Client(
            base_url=self.base_url,
            timeout=30.0,
            follow_redirects=True,
            headers={"Accept": "application/json"},
        )

    def _safe_json(self, response: httpx.Response, endpoint: str) -> dict | list:
        """Safely parse JSON response, handling 302 redirects and non-JSON responses.

        PapersWithCode API may return 302 redirects or HTML when endpoints change.
        This method checks Content-Type before attempting JSON parsing.
        """
        content_type = response.headers.get("content-type", "")
        if "application/json" not in content_type:
            logger.warning(
                f"PapersWithCode '{endpoint}' returned non-JSON response "
                f"(status={response.status_code}, content-type={content_type})"
            )
            return []
        return response.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    def search_papers(self, query: str, limit: int = 5) -> list[dict]:
        """Search for papers with code implementations.

        Args:
            query: Search query (e.g. "building extraction remote sensing")
            limit: Maximum results to return

        Returns:
            List of paper info dicts with code links
        """
        params = {"q": query, "page": 1, "items_per_page": min(limit, 50)}

        logger.info(f"PapersWithCode search: '{query}' (limit={limit})")

        # Skip the call entirely if this endpoint has already been circuit-broken
        # (PWC v2 API is frequently down and serves HTML — don't hammer it).
        if _is_circuit_open("/search/"):
            logger.info("PWC '/search/' circuit-open, skipping")
            return []

        try:
            response = self.client.get("/search/", params=params)
            response.raise_for_status()
            data = self._safe_json(response, "/search/")
            if not isinstance(data, dict):
                _record_circuit_failure("/search/")
                return []

            papers = []
            for item in data.get("results", [])[:limit]:
                paper_info = item.get("paper", {})
                papers.append({
                    "title": paper_info.get("title", ""),
                    "abstract": paper_info.get("abstract", "")[:500],
                    "url_abs": paper_info.get("url_abs", ""),
                    "url_pdf": paper_info.get("url_pdf", ""),
                    "proceeding": paper_info.get("proceeding", ""),
                    "authors": paper_info.get("authors", []),
                    "published": paper_info.get("published", ""),
                    "repository": item.get("repository", {}).get("url", ""),
                    "stars": item.get("repository", {}).get("stars", 0),
                    "framework": item.get("repository", {}).get("framework", ""),
                })

            logger.info(f"PapersWithCode found {len(papers)} papers")
            return papers

        except httpx.HTTPStatusError as e:
            logger.error(f"PapersWithCode search error (HTTP {e.response.status_code})")
            return []
        except Exception as e:
            logger.error(f"PapersWithCode search failed: {e}")
            return []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    def get_sota(self, task: str, dataset: str = "", limit: int = 10) -> list[dict]:
        """Get state-of-the-art results for a task/dataset.

        Args:
            task: Task name (e.g. "semantic-segmentation", "building-extraction")
            dataset: Dataset name (e.g. "inria-aerial", "whu-building")
            limit: Maximum results to return

        Returns:
            List of SOTA result dicts with method name, metrics, paper link
        """
        # First, search for the task to get its slug
        task_slug = task.lower().replace(" ", "-")

        logger.info(f"PapersWithCode SOTA: task='{task}', dataset='{dataset}'")

        try:
            # Try to get SOTA tables for this task
            if dataset:
                dataset_slug = dataset.lower().replace(" ", "-")
                endpoint = f"/task/{task_slug}/dataset/{dataset_slug}"
            else:
                endpoint = f"/task/{task_slug}"

            # 熔断器检查：跳过已知失效的端点
            if _is_circuit_open(endpoint):
                logger.info(f"PWC SOTA endpoint circuit-open, skipping: {endpoint}")
                return self._search_sota_fallback(task, dataset, limit)

            response = self.client.get(endpoint)

            if response.status_code == 404:
                # Try searching for tasks
                return self._search_sota_fallback(task, dataset, limit)

            response.raise_for_status()
            data = self._safe_json(response, endpoint)
            if not isinstance(data, dict):
                # 非 JSON 响应，记录熔断失败
                _record_circuit_failure(endpoint)
                return self._search_sota_fallback(task, dataset, limit)

            results = []
            for row in data.get("rows", [])[:limit]:
                results.append({
                    "method": row.get("model_name", ""),
                    "paper_title": row.get("paper_title", ""),
                    "paper_url": row.get("paper_url", ""),
                    "code_url": row.get("code_url", ""),
                    "metrics": row.get("metrics", {}),
                    "date": row.get("date", ""),
                })

            if not results:
                return self._search_sota_fallback(task, dataset, limit)

            logger.info(f"PapersWithCode found {len(results)} SOTA results")
            return results

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return self._search_sota_fallback(task, dataset, limit)
            logger.error(f"PapersWithCode SOTA error (HTTP {e.response.status_code})")
            return []
        except Exception as e:
            logger.error(f"PapersWithCode SOTA failed: {e}")
            return []

    def _search_sota_fallback(self, task: str, dataset: str, limit: int) -> list[dict]:
        """Fallback: search for SOTA by querying evaluation tables.

        If PWC evaluations endpoint also fails, falls back to
        OpenAlex + paper search to provide baseline information.
        """
        try:
            query = f"{task} {dataset}".strip()
            params = {"q": query, "page": 1, "items_per_page": limit}
            response = self.client.get("/evaluations/", params=params)

            if response.status_code != 200:
                return self._search_sota_openalex_fallback(task, dataset, limit)

            data = self._safe_json(response, "/evaluations/")
            if not isinstance(data, dict):
                return self._search_sota_openalex_fallback(task, dataset, limit)

            results = []
            for item in data.get("results", [])[:limit]:
                results.append({
                    "method": item.get("method", {}).get("name", ""),
                    "paper_title": item.get("paper", {}).get("title", ""),
                    "paper_url": item.get("paper", {}).get("url_abs", ""),
                    "code_url": item.get("code_url", ""),
                    "metrics": item.get("metrics", {}),
                    "dataset": item.get("dataset", {}).get("name", ""),
                    "task": item.get("task", {}).get("name", ""),
                })

            if not results:
                return self._search_sota_openalex_fallback(task, dataset, limit)

            logger.info(f"PapersWithCode SOTA fallback: {len(results)} results")
            return results

        except Exception as e:
            logger.debug(f"PapersWithCode SOTA fallback failed: {e}")
            return self._search_sota_openalex_fallback(task, dataset, limit)

    def _search_sota_openalex_fallback(self, task: str, dataset: str, limit: int) -> list[dict]:
        """Ultimate fallback: use OpenAlex paper search to find baseline papers.

        When PWC endpoints are completely unavailable, this provides
        a minimal baseline by searching for papers on the task/dataset.
        """
        try:
            from ideaspark.tools.openalex import OpenAlexClient

            query = f"{task} {dataset} state of the art benchmark".strip()
            client = OpenAlexClient()
            papers = client.search_papers(query=query, limit=limit)
            client.close()

            results = []
            for p in papers:
                results.append({
                    "method": "",
                    "paper_title": p.title,
                    "paper_url": p.url,
                    "code_url": "",
                    "metrics": {},
                    "dataset": dataset,
                    "task": task,
                    "citations": p.citation_count,
                    "source": "openalex_fallback",
                })

            logger.info(f"SOTA OpenAlex fallback: {len(results)} results")
            return results

        except Exception as e:
            logger.debug(f"SOTA OpenAlex fallback failed: {e}")
            return []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    def get_methods(self, query: str, limit: int = 5) -> list[dict]:
        """Search for methods/models.

        Args:
            query: Method search query (e.g. "U-Net", "Mamba", "SAM")
            limit: Maximum results to return

        Returns:
            List of method info dicts
        """
        params = {"q": query, "page": 1, "items_per_page": min(limit, 50)}

        logger.info(f"PapersWithCode methods search: '{query}'")

        # Skip if this endpoint is circuit-broken (PWC v2 /methods/ serves HTML
        # when the API is down — avoid repeated dead calls each ReAct round).
        if _is_circuit_open("/methods/"):
            logger.info("PWC '/methods/' circuit-open, skipping")
            return []

        try:
            response = self.client.get("/methods/", params=params)
            response.raise_for_status()
            data = self._safe_json(response, "/methods/")
            if not isinstance(data, dict):
                _record_circuit_failure("/methods/")
                return []

            methods = []
            for item in data.get("results", [])[:limit]:
                methods.append({
                    "name": item.get("name", ""),
                    "full_name": item.get("full_name", ""),
                    "description": (item.get("description", "") or "")[:300],
                    "paper": item.get("paper", {}).get("title", ""),
                    "paper_url": item.get("paper", {}).get("url_abs", ""),
                    "introduced_year": item.get("introduced_year", ""),
                    "num_papers": item.get("num_papers", 0),
                })

            logger.info(f"PapersWithCode found {len(methods)} methods")
            return methods

        except httpx.HTTPStatusError as e:
            logger.error(f"PapersWithCode methods error (HTTP {e.response.status_code})")
            return []
        except Exception as e:
            logger.error(f"PapersWithCode methods search failed: {e}")
            return []

    def close(self):
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
