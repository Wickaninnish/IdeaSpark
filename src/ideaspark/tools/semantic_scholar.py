"""Semantic Scholar API client for paper search."""

import logging
import random
import threading
import time
import uuid
from email.utils import parsedate_to_datetime
from typing import Optional

import httpx

from ideaspark.config.settings import get_settings
from ideaspark.models import Paper

logger = logging.getLogger(__name__)


def _is_retryable_error(exception):
    """只对429、5xx错误以及网络异常进行重试。

    对 405/404/400 等客户端错误直接判定为永久失败，不重试。
    """
    if isinstance(exception, (httpx.TimeoutException, httpx.ConnectError)):
        return True
    if isinstance(exception, httpx.HTTPStatusError):
        status = exception.response.status_code
        # 仅重试 429 和 5xx；405/404/400 等为永久失败
        return status == 429 or status >= 500
    return False


# 进程级失败缓存：记录废弃端点，避免短时间内重复命中
_endpoint_fail_cache: dict[str, dict] = {}  # endpoint -> {"status": int, "timestamp": float}
_ENDPOINT_CACHE_TTL = 3600  # 1小时缓存


class _ProcessRateLimiter:
    """Per-key process-wide request queue and rate limiter."""

    def __init__(self, min_interval: float):
        self._condition = threading.Condition()
        self._min_interval = max(min_interval, 0.0)
        self._next_allowed_at = 0.0
        self._queue_depth = 0

    def acquire(self) -> dict:
        queued_at = time.monotonic()
        with self._condition:
            self._queue_depth += 1
            try:
                while True:
                    now = time.monotonic()
                    wait_time = max(0.0, self._next_allowed_at - now)
                    if wait_time <= 0:
                        self._next_allowed_at = now + self._min_interval
                        return {
                            "waited": round(time.monotonic() - queued_at, 3),
                            "queue_depth": max(self._queue_depth - 1, 0),
                            "min_interval": self._min_interval,
                        }
                    self._condition.wait(timeout=wait_time)
            finally:
                self._queue_depth -= 1

    def defer(self, wait_time: float):
        if wait_time <= 0:
            return
        with self._condition:
            self._next_allowed_at = max(
                self._next_allowed_at,
                time.monotonic() + wait_time,
            )
            self._condition.notify_all()

    def set_min_interval(self, min_interval: float):
        with self._condition:
            self._min_interval = max(min_interval, 0.0)
            self._condition.notify_all()

    def get_min_interval(self) -> float:
        with self._condition:
            return self._min_interval


def _is_endpoint_cached_as_failed(endpoint: str) -> bool:
    """检查端点是否在失败缓存中（405/404等永久失败）。"""
    if endpoint not in _endpoint_fail_cache:
        return False
    entry = _endpoint_fail_cache[endpoint]
    if time.time() - entry["timestamp"] > _ENDPOINT_CACHE_TTL:
        _endpoint_fail_cache.pop(endpoint, None)
        return False
    return True


def _cache_endpoint_failure(endpoint: str, status_code: int):
    """将端点标记为永久失败（405/404等）。"""
    _endpoint_fail_cache[endpoint] = {"status": status_code, "timestamp": time.time()}
    logger.warning(f"Cached failed S2 endpoint: {endpoint} (HTTP {status_code})")


class SemanticScholarClient:
    """Client for Semantic Scholar API."""
    
    SEARCH_ENDPOINT = "/paper/search"
    PAPER_ENDPOINT = "/paper/{paper_id}"
    RECOMMENDATIONS_ENDPOINT = "/recommendations/v1/papers"

    # Semantic Scholar 官方概览页当前说明：API key 初始额度为 1 RPS。
    AUTHENTICATED_REQUEST_INTERVAL = 1.2
    PUBLIC_REQUEST_INTERVAL = 3.5
    MAX_RETRY_WAIT_SECONDS = 30.0  # 单次重试最长等待（从300s降到30s）
    MAX_RATE_INTERVAL = 30.0  # 速率限制间隔上限
    _rate_limiters: dict[str, _ProcessRateLimiter] = {}
    _rate_limiters_lock = threading.Lock()
    
    DEFAULT_FIELDS = [
        "paperId",
        "title",
        "abstract",
        "authors",
        "venue",
        "year",
        "citationCount",
        "url",
        "openAccessPdf",
        "tldr",
    ]
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """
        Initialize Semantic Scholar client.
        
        Args:
            api_key: API key (defaults to settings)
            base_url: API base URL (defaults to settings)
        """
        settings = get_settings()
        self.api_key = api_key or settings.semantic_scholar_api_key
        self.base_url = base_url or settings.semantic_scholar_base_url
        self._last_request_time = 0.0
        self._consecutive_429s = 0
        self._client_id = uuid.uuid4().hex[:8]
        self._base_request_interval = (
            self.AUTHENTICATED_REQUEST_INTERVAL if self.api_key else self.PUBLIC_REQUEST_INTERVAL
        )
        
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "IdeaSpark/1.0 (Academic Research Assistant; +https://github.com/ideaspark)",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
            self._max_retries = 3  # 有 Key 时最多重试3次（从5次降低）
            self._max_consecutive_429s = 3  # 连续3次429即放弃
        else:
            self._max_retries = 2  # 无 Key 时减少重试，避免长时间阻塞
            self._max_consecutive_429s = 2  # 连续 2 次 429 即放弃
        
        self.client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=30.0,
            http2=True,
            limits=httpx.Limits(
                max_keepalive_connections=2,
                max_connections=5,
                keepalive_expiry=30.0,
            ),
        )
        self._rate_limiter = self._get_rate_limiter(
            self.api_key or "__anonymous__",
            self._base_request_interval,
        )
        self._adaptive_interval = self._rate_limiter.get_min_interval()

    @classmethod
    def _get_rate_limiter(cls, limiter_key: str, min_interval: float) -> _ProcessRateLimiter:
        with cls._rate_limiters_lock:
            limiter = cls._rate_limiters.get(limiter_key)
            if limiter is None:
                limiter = _ProcessRateLimiter(min_interval=min_interval)
                cls._rate_limiters[limiter_key] = limiter
            else:
                limiter.set_min_interval(max(limiter.get_min_interval(), min_interval))
            return limiter

    def _wait_for_rate_limit(self):
        """Ensure all clients sharing the same API key obey one process-wide queue."""
        limiter_state = self._rate_limiter.acquire()
        self._adaptive_interval = limiter_state["min_interval"]
        self._last_request_time = time.monotonic()

    @staticmethod
    def _parse_retry_after(retry_after: Optional[str]) -> Optional[float]:
        if not retry_after:
            return None
        try:
            return max(float(retry_after), 0.0)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
            except (TypeError, ValueError, IndexError, OverflowError):
                return None
            return max(retry_at.timestamp() - time.time(), 0.0)

    def _compute_retry_wait(self, attempt: int) -> float:
        """简单指数退避，与速率限制间隔解耦，加 jitter 防惊群。
        
        修复前: base_wait = max(min_interval, 1.0)，
        而 min_interval 在每次429后翻倍，导致 O(4^n) 增长。
        修复后: 固定 base=2.0s，独立退避，上限 30s。
        """
        base = 2.0
        wait = min(base * (2 ** (attempt - 1)), self.MAX_RETRY_WAIT_SECONDS)
        jitter = random.uniform(0.75, 1.25)
        return wait * jitter

    def _handle_429_response(self, response: httpx.Response, attempt: int) -> float:
        """Handle 429 using Retry-After first, otherwise apply bounded exponential backoff.
        
        修复要点:
        1. 速率间隔采用线性增长(+2s)而非翻倍，避免与退避叠加放大
        2. 等待时间与速率间隔解耦，独立计算
        3. 添加上限保护
        """
        self._consecutive_429s += 1
        retry_after = response.headers.get("Retry-After")
        retry_after_wait = self._parse_retry_after(retry_after)

        # 等待时间: 优先 Retry-After，否则指数退避，上限 30s
        if retry_after_wait is not None:
            wait_time = min(retry_after_wait, self.MAX_RETRY_WAIT_SECONDS)
        else:
            wait_time = self._compute_retry_wait(attempt)

        # 速率间隔: 线性增长(+2s)，不再翻倍，上限 30s
        current_interval = self._rate_limiter.get_min_interval()
        new_interval = min(current_interval + 2.0, self.MAX_RATE_INTERVAL)
        new_interval = max(new_interval, self._base_request_interval)
        self._rate_limiter.set_min_interval(new_interval)
        self._rate_limiter.defer(wait_time)
        self._adaptive_interval = new_interval

        logger.warning(
            f"Rate limited (429). Consecutive: {self._consecutive_429s}, "
            f"attempt: {attempt}/{self._max_retries}, "
            f"waiting {wait_time:.1f}s, new interval: {self._adaptive_interval:.1f}s"
        )
        return wait_time

    def _reset_rate_limit(self):
        """请求成功后快速恢复正常速率。
        
        修复前: *0.9 需要30+次成功才能从30s恢复到1s。
        修复后: *0.75 每次降25%，约8次成功即可恢复。
        """
        if self._consecutive_429s > 0:
            self._consecutive_429s = 0
        current_interval = self._rate_limiter.get_min_interval()
        new_interval = max(current_interval * 0.75, self._base_request_interval)
        self._rate_limiter.set_min_interval(new_interval)
        self._adaptive_interval = new_interval
        logger.debug(f"Rate limit reset, interval: {self._adaptive_interval:.1f}s")

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: Optional[dict] = None,
        json_body: Optional[dict] = None,
        operation: str,
    ) -> httpx.Response:
        """Execute an HTTP request with global queueing and 429-aware retries.

        新增快速失败: 当速率间隔已退化到 >= 10s 时，直接抛出异常让
        调用方回退到 OpenAlex，避免在近乎确定会 429 的请求上浪费时间。
        """
        # Fast-fail: if we're heavily rate-limited, don't bother retrying
        if self._consecutive_429s > 0 and self._adaptive_interval >= 10.0:
            raise RuntimeError(
                f"Semantic Scholar rate limit severely degraded "
                f"(interval={self._adaptive_interval:.1f}s, "
                f"consecutive_429s={self._consecutive_429s}), "
                f"fast-failing to trigger OpenAlex fallback"
            )

        for attempt in range(1, self._max_retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self.client.request(
                    method,
                    endpoint,
                    params=params,
                    json=json_body,
                )
                response.raise_for_status()
                self._reset_rate_limit()
                return response
            except httpx.HTTPStatusError as e:
                if not _is_retryable_error(e):
                    raise
                if e.response.status_code == 429:
                    wait_time = self._handle_429_response(e.response, attempt)
                    if self._consecutive_429s >= self._max_consecutive_429s or attempt >= self._max_retries:
                        raise
                else:
                    if attempt >= self._max_retries:
                        raise
                    wait_time = self._compute_retry_wait(attempt)
                    logger.warning(
                        f"Semantic Scholar请求失败 (尝试 {attempt}/{self._max_retries}): "
                        f"{e}, {wait_time:.1f}s 后重试"
                    )
                time.sleep(wait_time)
            except (
                httpx.TimeoutException,
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                httpx.NetworkError,
            ) as e:
                if attempt >= self._max_retries:
                    raise
                wait_time = self._compute_retry_wait(attempt)
                logger.warning(
                    f"Semantic Scholar请求失败 (尝试 {attempt}/{self._max_retries}): "
                    f"{e}, {wait_time:.1f}s 后重试"
                )
                time.sleep(wait_time)
        raise RuntimeError("Semantic Scholar request exhausted retries")

    def _request_json(
        self,
        method: str,
        endpoint: str,
        *,
        params: Optional[dict] = None,
        json_body: Optional[dict] = None,
        operation: str,
    ) -> dict:
        response = self._request(
            method,
            endpoint,
            params=params,
            json_body=json_body,
            operation=operation,
        )
        return response.json()

    def _log_http_error(self, operation: str, error: httpx.HTTPStatusError):
        status = error.response.status_code
        if status == 429:
            logger.error(
                f"Semantic Scholar {operation} 被限流 (HTTP 429)，"
                f"已按服务端/客户端退避策略重试至上限"
            )
        elif status < 500:
            logger.error(f"Semantic Scholar客户端错误 (HTTP {status}), 不重试")
        else:
            logger.error(f"Semantic Scholar服务器错误 (HTTP {status})")

    def search_papers(
        self,
        query: str,
        fields: Optional[list[str]] = None,
        year: Optional[str] = None,
        venue: Optional[list[str]] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Paper]:
        """
        Search for papers matching a query.
        
        Args:
            query: Search query string
            fields: Fields to return (defaults to DEFAULT_FIELDS)
            year: Year filter (e.g., "2021-2026")
            venue: List of venue names to filter
            limit: Maximum number of results
            offset: Offset for pagination
            
        Returns:
            List of Paper objects
        """
        fields = fields or self.DEFAULT_FIELDS
        
        params = {
            "query": query,
            "fields": ",".join(fields),
            "limit": min(limit, 100),  # API max is 100
            "offset": offset,
        }
        
        if year:
            params["year"] = year
        
        logger.info(f"Searching papers: query='{query}', year={year}, limit={limit}")

        try:
            data = self._request_json(
                "GET",
                self.SEARCH_ENDPOINT,
                params=params,
                operation="search_papers",
            )
            
            papers = []
            for item in data.get("data", []):
                paper = self._parse_paper(item)
                
                # Filter by venue if specified
                if venue and paper.venue:
                    venue_match = any(
                        v.lower() in paper.venue.lower() for v in venue
                    )
                    if not venue_match:
                        continue
                
                papers.append(paper)
            
            logger.info(f"Found {len(papers)} papers")
            return papers
            
        except httpx.TimeoutException as e:
            logger.error(f"Semantic Scholar搜索超时（30秒）: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"Semantic Scholar连接失败，请检查网络: {e}")
            raise
        except httpx.HTTPStatusError as e:
            self._log_http_error("search", e)
            return []

    def get_paper(self, paper_id: str, fields: Optional[list[str]] = None) -> Paper:
        """
        Get details for a specific paper.
        
        Args:
            paper_id: Semantic Scholar paper ID
            fields: Fields to return
            
        Returns:
            Paper object
        """
        fields = fields or self.DEFAULT_FIELDS
        
        endpoint = self.PAPER_ENDPOINT.format(paper_id=paper_id)
        params = {"fields": ",".join(fields)}
        
        try:
            data = self._request_json(
                "GET",
                endpoint,
                params=params,
                operation="get_paper",
            )
            return self._parse_paper(data)
        except httpx.TimeoutException as e:
            logger.error(f"Semantic Scholar获取论文超时（30秒）: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"Semantic Scholar连接失败，请检查网络: {e}")
            raise
        except httpx.HTTPStatusError as e:
            self._log_http_error("get_paper", e)
            raise

    def find_similar_papers(
        self,
        paper_id: str,
        limit: int = 10,
    ) -> list[Paper]:
        """
        Find papers similar to a given paper.
        
        Args:
            paper_id: Semantic Scholar paper ID
            limit: Maximum number of similar papers
            
        Returns:
            List of similar Paper objects
        """
        # 检查推荐端点是否已被缓存为永久失败（405等）
        if _is_endpoint_cached_as_failed(self.RECOMMENDATIONS_ENDPOINT):
            logger.info(
                f"S2 recommendations endpoint cached as failed, "
                f"skipping for paper {paper_id}"
            )
            return []
        
        # Use recommendations endpoint
        payload = {
            "positivePaperIds": [paper_id],
            "fields": ",".join(self.DEFAULT_FIELDS),
        }

        try:
            data = self._request_json(
                "POST",
                self.RECOMMENDATIONS_ENDPOINT,
                params={"limit": limit},
                json_body=payload,
                operation="find_similar_papers",
            )
            
            papers = []
            for item in data.get("recommendedPapers", []):
                papers.append(self._parse_paper(item))
            
            return papers
        except httpx.TimeoutException as e:
            logger.error(f"Semantic Scholar推荐请求超时（30秒）: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"Semantic Scholar连接失败，请检查网络: {e}")
            raise
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (405, 404, 400):
                # 永久失败：缓存端点，不再重试
                _cache_endpoint_failure(self.RECOMMENDATIONS_ENDPOINT, e.response.status_code)
                logger.error(
                    f"S2 recommendations endpoint permanently failed "
                    f"(HTTP {e.response.status_code}), caching as failed"
                )
                return []
            self._log_http_error("find_similar_papers", e)
            return []

    def search_discipline_papers(
        self,
        discipline_id: Optional[str] = None,
        year_start: int = 2021,
        year_end: int = 2026,
        limit: int = 50,
    ) -> list[Paper]:
        """
        根据学科配置搜索论文。

        Args:
            discipline_id: 学科ID，为None时使用settings中的当前学科
            year_start: 起始年份
            year_end: 结束年份
            limit: 最大论文数量

        Returns:
            Paper对象列表
        """
        from ideaspark.config.disciplines import get_discipline

        settings = get_settings()

        # 获取学科配置
        if discipline_id is None:
            discipline_id = settings.discipline

        discipline = get_discipline(discipline_id)

        # 动态构建查询：使用学科的 search_keywords
        queries = []
        # 优先搜索综述文献
        for kw in discipline.search_keywords[:2]:
            queries.append(f"{kw} survey review")
        # 再搜索一般文献
        for kw in discipline.search_keywords:
            queries.append(f"{kw} deep learning")

        year_range = f"{year_start}-{year_end}"
        all_papers = []
        seen_ids = set()

        logger.info(
            f"Searching papers for discipline '{discipline.name}' "
            f"({discipline.name_en}), {len(queries)} queries"
        )

        for i, query in enumerate(queries):
            if len(all_papers) >= limit:
                break

            logger.info(f"Query {i+1}/{len(queries)}: {query}")

            try:
                papers = self.search_papers(
                    query=query,
                    year=year_range,
                    venue=discipline.target_venues,
                    limit=min(15, limit - len(all_papers)),  # 减少每次请求量
                )

                for paper in papers:
                    if paper.paper_id not in seen_ids:
                        seen_ids.add(paper.paper_id)
                        all_papers.append(paper)

                logger.info(f"Total papers collected: {len(all_papers)}")

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    logger.warning("Semantic Scholar 搜索已触发限流保护，停止后续查询")
                    continue
                raise

        # Sort by citation count
        all_papers.sort(key=lambda p: p.citation_count, reverse=True)

        return all_papers[:limit]

    def search_building_extraction_papers(
        self,
        year_start: int = 2021,
        year_end: int = 2026,
        limit: int = 50,
    ) -> list[Paper]:
        """
        兼容旧接口，默认使用当前配置的学科。

        Args:
            year_start: 起始年份
            year_end: 结束年份
            limit: 最大论文数量

        Returns:
            Paper对象列表
        """
        return self.search_discipline_papers(
            discipline_id=None,
            year_start=year_start,
            year_end=year_end,
            limit=limit,
        )

    def _parse_paper(self, data: dict) -> Paper:
        """Parse API response into Paper object."""
        authors = []
        for author in data.get("authors", []):
            if isinstance(author, dict):
                authors.append(author.get("name", "Unknown"))
            else:
                authors.append(str(author))

        pdf_url = None
        if data.get("openAccessPdf"):
            pdf_url = data["openAccessPdf"].get("url")

        tldr = None
        if data.get("tldr"):
            tldr = data["tldr"].get("text")

        return Paper(
            paper_id=data.get("paperId", ""),
            title=data.get("title", ""),
            authors=authors,
            abstract=data.get("abstract", "") or "",
            venue=data.get("venue", "") or "",
            year=data.get("year", 0) or 0,
            citation_count=data.get("citationCount", 0) or 0,
            url=data.get("url", ""),
            pdf_url=pdf_url,
            tldr=tldr,
        )

    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.client.close()
    
    def close(self):
        """Close the HTTP client."""
        self.client.close()
