"""Semantic Scholar API client for paper search."""

import logging
import time
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random_exponential,
)

from ideaspark.config.settings import get_settings
from ideaspark.models import Paper

logger = logging.getLogger(__name__)


def _is_retryable_error(exception):
    """只对429、5xx错误以及网络异常进行重试"""
    if isinstance(exception, (httpx.TimeoutException, httpx.ConnectError)):
        return True
    if isinstance(exception, httpx.HTTPStatusError):
        status = exception.response.status_code
        return status == 429 or status >= 500
    return False


class SemanticScholarClient:
    """Client for Semantic Scholar API."""
    
    SEARCH_ENDPOINT = "/paper/search"
    PAPER_ENDPOINT = "/paper/{paper_id}"
    RECOMMENDATIONS_ENDPOINT = "/recommendations/v1/papers"
    
    # 公共API速率限制: 约100请求/5分钟
    REQUEST_INTERVAL = 3.5  # 每次请求间隔秒数（保守值）
    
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
        self._adaptive_interval = self.REQUEST_INTERVAL
        
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
            self.REQUEST_INTERVAL = 0.5  # 有API Key时可以更快
            self._max_retries = 5  # 有 Key 时允许更多重试
            self._max_consecutive_429s = 5
        else:
            self._max_retries = 2  # 无 Key 时减少重试，避免长时间阻塞
            self._max_consecutive_429s = 2  # 连续 2 次 429 即放弃
        
        self.client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=30.0,
        )
    
    def _wait_for_rate_limit(self):
        """确保请求间隔符合速率限制"""
        elapsed = time.time() - self._last_request_time
        if elapsed < self._adaptive_interval:
            sleep_time = self._adaptive_interval - elapsed
            logger.debug(f"Rate limiting: sleeping {sleep_time:.1f}s")
            time.sleep(sleep_time)
        self._last_request_time = time.time()
    
    def _handle_429_response(self, response: httpx.Response):
        """处理429响应，读取Retry-After头并自适应调整。
        
        当无 API key 且连续 429 次数超过阈值时，直接放弃重试。
        """
        self._consecutive_429s += 1
        
        # 无 API Key 时，连续 429 达到阈值则快速放弃
        if self._consecutive_429s >= self._max_consecutive_429s:
            logger.warning(
                f"Semantic Scholar 连续 {self._consecutive_429s} 次被限流，"
                f"{'无API Key，' if not self.api_key else ''}"
                f"放弃重试并返回空结果。"
                f"{'建议配置 SEMANTIC_SCHOLAR_API_KEY 以提高速率限制。' if not self.api_key else ''}"
            )
            # 不再 sleep，直接让上层捕获并返回空结果
            return
        
        # 读取 Retry-After 头
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                wait_time = int(retry_after)
            except ValueError:
                wait_time = 30
        else:
            # 没有 Retry-After 头时，根据连续 429 次数指数退避
            wait_time = min(10 * (2 ** (self._consecutive_429s - 1)), 300)
        
        # 无 API Key 时限制最大等待时间为 10 秒
        if not self.api_key:
            wait_time = min(wait_time, 10)
        
        # 自适应增加请求间隔
        self._adaptive_interval = min(self._adaptive_interval * 1.5, 30.0)
        
        logger.warning(
            f"Rate limited (429). Consecutive: {self._consecutive_429s}, "
            f"waiting {wait_time}s, new interval: {self._adaptive_interval:.1f}s"
        )
        time.sleep(wait_time)
    
    def _reset_rate_limit(self):
        """请求成功后逐步恢复正常速率"""
        if self._consecutive_429s > 0:
            self._consecutive_429s = 0
            # 逐步恢复，不立即恢复到原始间隔
            self._adaptive_interval = max(
                self._adaptive_interval * 0.8,
                self.REQUEST_INTERVAL
            )
            logger.debug(f"Rate limit reset, interval: {self._adaptive_interval:.1f}s")
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=2, min=5, max=120),
        retry=retry_if_exception_type(
            (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError)
        ),
        before_sleep=lambda retry_state: logger.warning(
            f"Semantic Scholar请求失败 (尝试 {retry_state.attempt_number}/5): "
            f"{retry_state.outcome.exception()}, 等待重试..."
        ),
        reraise=True,
    )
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
        
        self._wait_for_rate_limit()
        
        try:
            response = self.client.get(self.SEARCH_ENDPOINT, params=params)
            response.raise_for_status()
            data = response.json()
            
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
            self._reset_rate_limit()
            return papers
            
        except httpx.TimeoutException as e:
            logger.error(f"Semantic Scholar搜索超时（30秒）: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"Semantic Scholar连接失败，请检查网络: {e}")
            raise
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                self._handle_429_response(e.response)
                # 如果连续 429 达到阈值，直接返回空结果而不是继续重试
                if self._consecutive_429s >= self._max_consecutive_429s:
                    return []
            elif e.response.status_code < 500:
                # 4xx 错误（非429）不应重试，直接记录并返回空列表
                logger.error(f"Semantic Scholar客户端错误 (HTTP {e.response.status_code}), 不重试")
                return []
            else:
                logger.error(f"Semantic Scholar服务器错误 (HTTP {e.response.status_code})")
            raise
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=2, min=5, max=120),
        retry=retry_if_exception_type(
            (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError)
        ),
        before_sleep=lambda retry_state: logger.warning(
            f"Semantic Scholar请求失败 (尝试 {retry_state.attempt_number}/5): "
            f"{retry_state.outcome.exception()}, 等待重试..."
        ),
        reraise=True,
    )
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
        
        self._wait_for_rate_limit()
        
        try:
            response = self.client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()
            
            self._reset_rate_limit()
            return self._parse_paper(data)
        except httpx.TimeoutException as e:
            logger.error(f"Semantic Scholar获取论文超时（30秒）: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"Semantic Scholar连接失败，请检查网络: {e}")
            raise
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                self._handle_429_response(e.response)
            elif e.response.status_code < 500:
                # 4xx 错误（非429）不应重试
                logger.error(f"Semantic Scholar客户端错误 (HTTP {e.response.status_code}), 不重试")
            else:
                logger.error(f"Semantic Scholar服务器错误 (HTTP {e.response.status_code})")
            raise
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_random_exponential(multiplier=2, min=5, max=120),
        retry=retry_if_exception_type(
            (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError)
        ),
        before_sleep=lambda retry_state: logger.warning(
            f"Semantic Scholar请求失败 (尝试 {retry_state.attempt_number}/5): "
            f"{retry_state.outcome.exception()}, 等待重试..."
        ),
        reraise=True,
    )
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
        # Use recommendations endpoint
        payload = {
            "positivePaperIds": [paper_id],
            "fields": ",".join(self.DEFAULT_FIELDS),
        }
        
        self._wait_for_rate_limit()
        
        try:
            response = self.client.post(
                self.RECOMMENDATIONS_ENDPOINT,
                json=payload,
                params={"limit": limit},
            )
            response.raise_for_status()
            data = response.json()
            
            papers = []
            for item in data.get("recommendedPapers", []):
                papers.append(self._parse_paper(item))
            
            self._reset_rate_limit()
            return papers
        except httpx.TimeoutException as e:
            logger.error(f"Semantic Scholar推荐请求超时（30秒）: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"Semantic Scholar连接失败，请检查网络: {e}")
            raise
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                self._handle_429_response(e.response)
                # 如果连续 429 达到阈值，直接返回空结果而不是继续重试
                if self._consecutive_429s >= self._max_consecutive_429s:
                    return []
            elif e.response.status_code < 500:
                # 4xx 错误（非429）不应重试
                logger.error(f"Semantic Scholar客户端错误 (HTTP {e.response.status_code}), 不重试")
            else:
                logger.error(f"Semantic Scholar服务器错误 (HTTP {e.response.status_code})")
            raise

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
                    self._handle_429_response(e.response)
                    # 连续限流达到阈值，停止后续查询
                    if self._consecutive_429s >= self._max_consecutive_429s:
                        logger.warning("连续限流达到阈值，停止后续查询")
                        break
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
