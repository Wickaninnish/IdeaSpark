"""Tavily API client for paper search."""

import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random_exponential,
    before_sleep_log,
)

from ideaspark.config.settings import get_settings
from ideaspark.models import Paper

logger = logging.getLogger(__name__)


class ApiUsageTracker:
    """API调用配额追踪器"""

    def __init__(self, usage_file: Path):
        self.usage_file = usage_file
        self._load()

    def _load(self):
        if self.usage_file.exists():
            with open(self.usage_file, "r") as f:
                self.data = json.load(f)
        else:
            self.data = {"tavily": {"calls": [], "monthly_count": 0, "month": ""}}

    def _save(self):
        self.usage_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.usage_file, "w") as f:
            json.dump(self.data, f, indent=2)

    def record_call(self, provider: str = "tavily"):
        current_month = datetime.now().strftime("%Y-%m")
        tavily_data = self.data.get("tavily", {})

        # 如果月份变了，重置计数
        if tavily_data.get("month") != current_month:
            tavily_data = {"calls": [], "monthly_count": 0, "month": current_month}

        tavily_data["monthly_count"] = tavily_data.get("monthly_count", 0) + 1
        self.data["tavily"] = tavily_data
        self._save()

    def get_remaining(self, quota: int) -> int:
        current_month = datetime.now().strftime("%Y-%m")
        tavily_data = self.data.get("tavily", {})
        if tavily_data.get("month") != current_month:
            return quota  # 新月份，满配额
        return max(0, quota - tavily_data.get("monthly_count", 0))

    def is_within_quota(self, quota: int) -> bool:
        return self.get_remaining(quota) > 0


class TavilyClient:
    """Client for Tavily Search API - alternative to Semantic Scholar."""

    BASE_URL = "https://api.tavily.com"

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Tavily client.

        Args:
            api_key: Tavily API key (defaults to settings)
        """
        settings = get_settings()
        self.api_key = api_key or settings.tavily_api_key
        self.quota = settings.tavily_monthly_quota

        if not self.api_key:
            raise ValueError("Tavily API key is required. Set TAVILY_API_KEY in .env")

        # 初始化配额追踪器
        usage_file = settings.data_dir / "api_usage.json"
        self.usage_tracker = ApiUsageTracker(usage_file)

        self.client = httpx.Client(
            base_url=self.BASE_URL,
            timeout=30.0,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=8),
        retry=retry_if_exception_type(
            (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError)
        ),
        before_sleep=lambda retry_state: logger.warning(
            f"Tavily请求失败 (尝试 {retry_state.attempt_number}/3): "
            f"{retry_state.outcome.exception()}, "
            f"{retry_state.next_action.sleep}秒后重试..."
        ),
        reraise=True,
    )
    def search_papers(
        self,
        query: str,
        max_results: int = 10,
        search_depth: str = "advanced",
        include_domains: Optional[list[str]] = None,
    ) -> list[Paper]:
        """
        Search for academic papers using Tavily.

        Args:
            query: Search query
            max_results: Maximum number of results
            search_depth: "basic" or "advanced"
            include_domains: List of domains to search (default: academic sites)

        Returns:
            List of Paper objects
        """
        # 检查配额
        remaining = self.usage_tracker.get_remaining(self.quota)
        used = self.quota - remaining

        # 配额低于20%时输出警告
        if remaining > 0 and remaining < self.quota * 0.2:
            logger.warning(
                f"Tavily quota running low: {remaining}/{self.quota} remaining"
            )

        # 配额不足时降级到 Semantic Scholar
        if not self.usage_tracker.is_within_quota(self.quota):
            logger.warning(
                f"Tavily monthly quota exceeded ({used}/{self.quota}), "
                f"falling back to Semantic Scholar"
            )
            return self._fallback_to_semantic_scholar(query, max_results)

        # Default to academic domains
        if include_domains is None:
            include_domains = [
                "arxiv.org",
                "semanticscholar.org",
                "scholar.google.com",
                "ieee.org",
                "acm.org",
                "springer.com",
                "sciencedirect.com",
                "mdpi.com",
                "researchgate.net",
            ]

        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": search_depth,
            "max_results": max_results,
            "include_domains": include_domains,
            "include_answer": False,
            "include_raw_content": False,
        }

        logger.info(f"Tavily search: query='{query}', max_results={max_results}")

        try:
            response = self.client.post("/search", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as e:
            logger.error(f"Tavily搜索超时（30秒）: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"Tavily连接失败，请检查网络: {e}")
            raise
        except httpx.HTTPStatusError as e:
            logger.error(
                f"Tavily API返回错误 (HTTP {e.response.status_code}): "
                f"{e.response.text[:200]}"
            )
            raise

        # 记录API调用
        self.usage_tracker.record_call("tavily")

        papers = []
        for i, result in enumerate(data.get("results", [])):
            paper = self._parse_result(result, i)
            if paper:
                papers.append(paper)

        logger.info(f"Tavily found {len(papers)} papers")
        return papers

    def _fallback_to_semantic_scholar(
        self, query: str, max_results: int = 10
    ) -> list[Paper]:
        """降级到 Semantic Scholar 搜索"""
        from ideaspark.tools.semantic_scholar import SemanticScholarClient

        logger.info(f"Falling back to Semantic Scholar for query: '{query}'")
        try:
            with SemanticScholarClient() as client:
                papers = client.search_papers(query=query, limit=max_results)
                logger.info(f"Semantic Scholar found {len(papers)} papers")
                return papers
        except Exception as e:
            logger.error(f"Semantic Scholar fallback failed: {e}")
            return []

    def search_discipline_papers(
        self,
        discipline_id: Optional[str] = None,
        year_start: int = 2021,
        limit: int = 50,
    ) -> list[Paper]:
        """
        根据学科配置搜索论文。

        Args:
            discipline_id: 学科ID，为None时使用settings中的当前学科
            year_start: 起始年份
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
            queries.append(f"{kw} survey review {year_start}-2026")
        # 再搜索一般文献
        for kw in discipline.search_keywords:
            queries.append(f"{kw} deep learning {year_start}")

        logger.info(
            f"Tavily searching papers for discipline '{discipline.name}' "
            f"({discipline.name_en}), {len(queries)} queries"
        )

        all_papers = []
        seen_urls = set()

        for query in queries:
            if len(all_papers) >= limit:
                break

            try:
                papers = self.search_papers(
                    query=query,
                    max_results=min(15, limit - len(all_papers)),
                )

                for paper in papers:
                    if paper.url not in seen_urls:
                        seen_urls.add(paper.url)
                        all_papers.append(paper)

            except Exception as e:
                logger.warning(f"Tavily search failed for '{query}': {e}")
                continue

        return all_papers[:limit]

    def search_building_extraction_papers(
        self,
        year_start: int = 2021,
        limit: int = 50,
    ) -> list[Paper]:
        """
        兼容旧接口，默认使用当前配置的学科。

        Args:
            year_start: 起始年份
            limit: 最大论文数量

        Returns:
            Paper对象列表
        """
        return self.search_discipline_papers(
            discipline_id=None,
            year_start=year_start,
            limit=limit,
        )

    def _parse_result(self, result: dict, index: int) -> Optional[Paper]:
        """Parse Tavily result into Paper object."""
        title = result.get("title", "")
        url = result.get("url", "")
        content = result.get("content", "")
        
        if not title or not url:
            return None
        
        # Try to extract year from URL or content
        year = self._extract_year(url, content)
        
        # Generate unique paper_id from URL hash
        paper_id = self._extract_arxiv_id(url) or self._generate_id(url)
        
        # Use content as abstract (Tavily provides snippets)
        abstract = content[:1000] if content else ""
        
        return Paper(
            paper_id=paper_id,
            title=title,
            authors=[],  # Tavily doesn't provide author info directly
            abstract=abstract,
            venue=self._extract_venue(url),
            year=year,
            citation_count=0,
            url=url,
            pdf_url=self._extract_pdf_url(url),
            tldr=content[:200] if content else None,
        )

    def _generate_id(self, url: str) -> str:
        """Generate unique ID from URL hash."""
        url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
        return f"tavily_{url_hash}"

    def _extract_year(self, url: str, content: str) -> int:
        """Extract publication year from URL or content."""
        # Try arXiv format: arxiv.org/abs/2301.xxxxx
        arxiv_match = re.search(r'arxiv\.org/(?:abs|pdf)/(\d{2})\d{2}\.', url)
        if arxiv_match:
            year_prefix = int(arxiv_match.group(1))
            return 2000 + year_prefix if year_prefix < 50 else 1900 + year_prefix

        # Try to find year in content
        year_match = re.search(r'\b(202[0-6]|201[0-9])\b', content)
        if year_match:
            return int(year_match.group(1))

        return 0

    def _extract_arxiv_id(self, url: str) -> Optional[str]:
        """Extract arXiv ID from URL."""
        match = re.search(r'arxiv\.org/(?:abs|pdf)/(\d+\.\d+)', url)
        if match:
            return f"arXiv:{match.group(1)}"
        return None

    def _extract_venue(self, url: str) -> str:
        """Extract venue/source from URL."""
        if "arxiv.org" in url:
            return "arXiv"
        elif "ieee.org" in url:
            return "IEEE"
        elif "acm.org" in url:
            return "ACM"
        elif "springer.com" in url:
            return "Springer"
        elif "sciencedirect.com" in url:
            return "ScienceDirect"
        elif "mdpi.com" in url:
            return "MDPI"
        elif "semanticscholar.org" in url:
            return "Semantic Scholar"
        return ""

    def _extract_pdf_url(self, url: str) -> Optional[str]:
        """Try to construct PDF URL for arXiv papers."""
        if "arxiv.org/abs/" in url:
            return url.replace("/abs/", "/pdf/") + ".pdf"
        elif "arxiv.org/pdf/" in url and not url.endswith(".pdf"):
            return url + ".pdf"
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.client.close()

    def close(self):
        """Close the HTTP client."""
        self.client.close()
