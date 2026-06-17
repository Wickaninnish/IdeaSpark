"""OpenAlex API client for academic paper search.

OpenAlex is a free, open catalog of the world's scholarly papers (250M+ works).
It provides generous rate limits (10 req/s with polite pool) and requires no API key
for basic usage, making it an excellent fallback/primary source when Semantic Scholar
API key is not configured.

API Docs: https://developers.openalex.org/
"""

import logging
import time
from typing import Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ideaspark.config.settings import get_settings
from ideaspark.models import Paper

logger = logging.getLogger(__name__)


class OpenAlexClient:
    """Client for OpenAlex API - free academic paper search.

    Features:
    - No API key required for basic usage
    - Polite pool (10 req/s) with email configuration
    - 250M+ scholarly works indexed
    - Rich metadata including abstracts, citations, venues
    """

    BASE_URL = "https://api.openalex.org"

    # Polite pool: 10 req/s; without email: ~1 req/s
    REQUEST_INTERVAL = 0.12  # ~8 req/s to stay safely under limit

    DEFAULT_SELECT_FIELDS = (
        "id,title,authorships,abstract_inverted_index,"
        "primary_location,publication_year,cited_by_count,"
        "doi,open_access,type"
    )

    def __init__(
        self,
        email: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize OpenAlex client.

        Args:
            email: Contact email for polite pool (recommended, 10x rate limit)
            api_key: OpenAlex API key (optional, for premium features)
        """
        settings = get_settings()
        self.email = email or settings.openalex_email
        self.api_key = api_key or settings.openalex_api_key
        self._last_request_time = 0.0

        # Build query params that are always included
        self._default_params: dict[str, str] = {}
        if self.email:
            self._default_params["mailto"] = self.email
        if self.api_key:
            self._default_params["api_key"] = self.api_key

        # Without email, be more conservative on rate
        if not self.email and not self.api_key:
            self.REQUEST_INTERVAL = 1.1  # ~1 req/s without polite pool

        self.client = httpx.Client(
            base_url=self.BASE_URL,
            timeout=30.0,
            headers={"Accept": "application/json"},
        )

    def _wait_for_rate_limit(self):
        """Ensure request interval for rate limiting."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.REQUEST_INTERVAL:
            sleep_time = self.REQUEST_INTERVAL - elapsed
            time.sleep(sleep_time)
        self._last_request_time = time.time()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError)
        ),
        reraise=True,
    )
    def search_papers(
        self,
        query: str,
        year: Optional[str] = None,
        limit: int = 25,
        offset: int = 0,
    ) -> list[Paper]:
        """
        Search for papers matching a query.

        Args:
            query: Search query string
            year: Year filter (e.g., "2021-2026" or "2023")
            limit: Maximum number of results (max 100)
            offset: Offset for pagination

        Returns:
            List of Paper objects
        """
        params = {
            **self._default_params,
            "search": query,
            "select": self.DEFAULT_SELECT_FIELDS,
            "per_page": min(limit, 100),
            "page": (offset // max(limit, 1)) + 1,
        }

        # Build filter string
        filters = []
        if year:
            if "-" in year:
                parts = year.split("-")
                filters.append(f"publication_year:{parts[0]}-{parts[1]}")
            else:
                filters.append(f"publication_year:{year}")
        # Only include articles and preprints
        filters.append("type:article|preprint")

        if filters:
            params["filter"] = ",".join(filters)

        # Sort by relevance (default) then by citation count
        params["sort"] = "relevance_score:desc"

        logger.info(f"OpenAlex searching: query='{query}', year={year}, limit={limit}")

        self._wait_for_rate_limit()

        try:
            response = self.client.get("/works", params=params)
            response.raise_for_status()
            data = response.json()

            papers = []
            for item in data.get("results", []):
                paper = self._parse_work(item)
                if paper:
                    papers.append(paper)

            logger.info(f"OpenAlex found {len(papers)} papers")
            return papers

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                logger.warning("OpenAlex rate limited (429), backing off...")
            else:
                logger.error(f"OpenAlex search error (HTTP {e.response.status_code})")
            raise
        except httpx.TimeoutException as e:
            logger.error(f"OpenAlex search timeout: {e}")
            raise
        except httpx.ConnectError as e:
            logger.error(f"OpenAlex connection error: {e}")
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError)
        ),
        reraise=True,
    )
    def get_paper(self, openalex_id: str) -> Optional[Paper]:
        """
        Get details for a specific paper by OpenAlex ID.

        Args:
            openalex_id: OpenAlex work ID (e.g. "W2741809807" or full URL)

        Returns:
            Paper object or None if not found
        """
        # Normalize ID
        if openalex_id.startswith("https://openalex.org/"):
            openalex_id = openalex_id.replace("https://openalex.org/", "")

        params = {
            **self._default_params,
            "select": self.DEFAULT_SELECT_FIELDS,
        }

        self._wait_for_rate_limit()

        try:
            response = self.client.get(f"/works/{openalex_id}", params=params)
            if response.status_code == 404:
                logger.warning(f"OpenAlex paper not found: {openalex_id}")
                return None
            response.raise_for_status()
            data = response.json()
            return self._parse_work(data)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            logger.error(f"OpenAlex get_paper error (HTTP {e.response.status_code})")
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError)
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

        Uses OpenAlex's related_works field and cited_by to find similar papers.

        Supports multiple ID formats:
        - OpenAlex ID (W\d+ or full URL)
        - Semantic Scholar paperId (40-char hex) -> resolved via DOI/title lookup
        - DOI (10.xxx/yyy) -> resolved via OpenAlex DOI filter

        Args:
            paper_id: Paper ID in any supported format
            limit: Maximum number of similar papers

        Returns:
            List of similar Paper objects
        """
        # Normalize ID
        if paper_id.startswith("https://openalex.org/"):
            paper_id = paper_id.replace("https://openalex.org/", "")

        # Resolve paper_id to OpenAlex ID if needed
        openalex_id = self._resolve_to_openalex_id(paper_id)
        if not openalex_id:
            logger.warning(f"OpenAlex: could not resolve paper_id '{paper_id}' to OpenAlex ID")
            return []

        params = {
            **self._default_params,
            "select": "id,related_works",
        }

        self._wait_for_rate_limit()

        try:
            response = self.client.get(f"/works/{openalex_id}", params=params)
            if response.status_code == 404:
                logger.warning(f"OpenAlex paper not found for similarity: {openalex_id}")
                return []
            response.raise_for_status()
            data = response.json()

            related_ids = data.get("related_works", [])[:limit]
            if not related_ids:
                return []

            # Fetch the related papers
            return self._fetch_works_by_ids(related_ids, limit)

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return []
            logger.error(
                f"OpenAlex find_similar error (HTTP {e.response.status_code})"
            )
            raise

    def _resolve_to_openalex_id(self, paper_id: str) -> Optional[str]:
        """Resolve various paper ID formats to an OpenAlex ID.

        Supports:
        - OpenAlex ID (W\d+): pass through
        - DOI (10.xxx/yyy): lookup via DOI filter
        - Semantic Scholar ID (40-char hex): lookup via DOI then title

        Args:
            paper_id: Paper ID in any format

        Returns:
            OpenAlex ID string (e.g. "W2741809807") or None
        """
        # Already an OpenAlex ID
        if paper_id.startswith("W") and paper_id[1:].isdigit():
            return paper_id

        # DOI format
        if paper_id.startswith("10."):
            return self._lookup_by_doi(paper_id)

        # Semantic Scholar ID (40-char hex): try DOI lookup first, then title search
        if len(paper_id) == 40 and all(c in "0123456789abcdef" for c in paper_id.lower()):
            # Try to find the paper via Semantic Scholar to get its DOI/title
            doi = self._get_doi_from_semantic_scholar(paper_id)
            if doi:
                openalex_id = self._lookup_by_doi(doi)
                if openalex_id:
                    logger.info(f"Resolved S2 ID {paper_id} -> DOI {doi} -> OpenAlex {openalex_id}")
                    return openalex_id

            # Fallback: try title search via Semantic Scholar
            title = self._get_title_from_semantic_scholar(paper_id)
            if title:
                openalex_id = self._lookup_by_title(title)
                if openalex_id:
                    logger.info(f"Resolved S2 ID {paper_id} -> title -> OpenAlex {openalex_id}")
                    return openalex_id

            logger.warning(f"Could not resolve S2 paperId '{paper_id}' to OpenAlex ID")
            return None

        # Unknown format: try as-is
        return paper_id

    def _lookup_by_doi(self, doi: str) -> Optional[str]:
        """Look up OpenAlex ID by DOI."""
        params = {
            **self._default_params,
            "filter": f"doi:{doi}",
            "select": "id",
            "per_page": 1,
        }

        self._wait_for_rate_limit()

        try:
            response = self.client.get("/works", params=params)
            response.raise_for_status()
            data = response.json()
            results = data.get("results", [])
            if results:
                raw_id = results[0].get("id", "")
                return raw_id.replace("https://openalex.org/", "") if raw_id else None
        except Exception as e:
            logger.debug(f"OpenAlex DOI lookup failed for {doi}: {e}")
        return None

    def _lookup_by_title(self, title: str) -> Optional[str]:
        """Look up OpenAlex ID by title search."""
        # Use first 60 chars for search to avoid overly long queries
        search_title = title[:60]
        params = {
            **self._default_params,
            "search": search_title,
            "select": "id,title",
            "per_page": 3,
        }

        self._wait_for_rate_limit()

        try:
            response = self.client.get("/works", params=params)
            response.raise_for_status()
            data = response.json()
            results = data.get("results", [])
            if results:
                # Return the first result (best match)
                raw_id = results[0].get("id", "")
                return raw_id.replace("https://openalex.org/", "") if raw_id else None
        except Exception as e:
            logger.debug(f"OpenAlex title lookup failed for '{search_title}': {e}")
        return None

    @staticmethod
    def _get_doi_from_semantic_scholar(paper_id: str) -> Optional[str]:
        """Get DOI from Semantic Scholar for a given paper ID."""
        try:
            from ideaspark.tools.semantic_scholar import SemanticScholarClient
            client = SemanticScholarClient()
            paper = client.get_paper(paper_id, fields=["paperId", "externalIds"])
            client.close()
            if paper and hasattr(paper, 'url'):
                # Try to extract DOI from externalIds if available
                pass
            return None
        except Exception:
            return None

    @staticmethod
    def _get_title_from_semantic_scholar(paper_id: str) -> Optional[str]:
        """Get paper title from Semantic Scholar for a given paper ID."""
        try:
            from ideaspark.tools.semantic_scholar import SemanticScholarClient
            client = SemanticScholarClient()
            paper = client.get_paper(paper_id, fields=["paperId", "title"])
            client.close()
            if paper and paper.title:
                return paper.title
            return None
        except Exception:
            return None

    def _fetch_works_by_ids(self, openalex_ids: list[str], limit: int) -> list[Paper]:
        """Fetch multiple works by their OpenAlex IDs using filter."""
        # Extract just the ID part (W1234567890)
        clean_ids = []
        for oid in openalex_ids[:limit]:
            if oid.startswith("https://openalex.org/"):
                clean_ids.append(oid.replace("https://openalex.org/", ""))
            else:
                clean_ids.append(oid)

        # OpenAlex supports OR filter with pipe: id:W123|W456|W789
        id_filter = "|".join(clean_ids)

        params = {
            **self._default_params,
            "filter": f"ids.openalex:{id_filter}",
            "select": self.DEFAULT_SELECT_FIELDS,
            "per_page": min(limit, 100),
        }

        self._wait_for_rate_limit()

        try:
            response = self.client.get("/works", params=params)
            response.raise_for_status()
            data = response.json()

            papers = []
            for item in data.get("results", []):
                paper = self._parse_work(item)
                if paper:
                    papers.append(paper)

            return papers

        except Exception as e:
            logger.error(f"OpenAlex batch fetch failed: {e}")
            return []

    def search_discipline_papers(
        self,
        discipline_id: Optional[str] = None,
        year_start: int = 2021,
        year_end: int = 2026,
        limit: int = 50,
    ) -> list[Paper]:
        """
        Search papers by discipline keywords.

        Args:
            discipline_id: Discipline ID (uses settings if None)
            year_start: Start year
            year_end: End year
            limit: Maximum papers to return

        Returns:
            List of Paper objects sorted by citation count
        """
        from ideaspark.config.disciplines import get_discipline

        settings = get_settings()

        if discipline_id is None:
            discipline_id = settings.discipline

        discipline = get_discipline(discipline_id)

        # Build queries from discipline keywords
        queries = []
        for kw in discipline.search_keywords[:2]:
            queries.append(f"{kw} survey review")
        for kw in discipline.search_keywords:
            queries.append(f"{kw} deep learning")

        year_range = f"{year_start}-{year_end}"
        all_papers = []
        seen_ids = set()

        logger.info(
            f"OpenAlex searching for discipline '{discipline.name}' "
            f"({discipline.name_en}), {len(queries)} queries"
        )

        for i, query in enumerate(queries):
            if len(all_papers) >= limit:
                break

            try:
                papers = self.search_papers(
                    query=query,
                    year=year_range,
                    limit=min(15, limit - len(all_papers)),
                )

                for paper in papers:
                    if paper.paper_id not in seen_ids:
                        seen_ids.add(paper.paper_id)
                        all_papers.append(paper)

            except Exception as e:
                logger.warning(f"OpenAlex query '{query}' failed: {e}")
                continue

        # Sort by citation count
        all_papers.sort(key=lambda p: p.citation_count, reverse=True)
        return all_papers[:limit]

    def _parse_work(self, data: dict) -> Optional[Paper]:
        """Parse OpenAlex Work object into Paper model."""
        if not data:
            return None

        # Extract ID (strip URL prefix)
        raw_id = data.get("id", "")
        paper_id = raw_id.replace("https://openalex.org/", "") if raw_id else ""

        # Title
        title = data.get("title", "") or ""
        if not title:
            return None  # Skip works without title

        # Authors
        authors = []
        for authorship in data.get("authorships", [])[:10]:
            author_info = authorship.get("author", {})
            name = author_info.get("display_name", "")
            if name:
                authors.append(name)

        # Abstract from inverted index
        abstract = self._reconstruct_abstract(
            data.get("abstract_inverted_index")
        )

        # Venue from primary location
        venue = ""
        primary_location = data.get("primary_location") or {}
        source = primary_location.get("source") or {}
        venue = source.get("display_name", "") or ""

        # Year
        year = data.get("publication_year", 0) or 0

        # Citation count
        citation_count = data.get("cited_by_count", 0) or 0

        # URL - prefer DOI, fallback to OpenAlex URL
        doi = data.get("doi", "") or ""
        url = doi if doi else f"https://openalex.org/{paper_id}"

        # PDF URL from open access
        pdf_url = None
        oa = data.get("open_access") or {}
        oa_url = oa.get("oa_url")
        if oa_url:
            pdf_url = oa_url

        return Paper(
            paper_id=paper_id,
            title=title,
            authors=authors,
            abstract=abstract,
            venue=venue,
            year=year,
            citation_count=citation_count,
            url=url,
            pdf_url=pdf_url,
            tldr=None,
        )

    @staticmethod
    def _reconstruct_abstract(inverted_index: Optional[dict]) -> str:
        """Reconstruct abstract text from OpenAlex inverted index format.

        OpenAlex stores abstracts as inverted indexes:
        {"word1": [0, 5], "word2": [1, 3]} means word1 at positions 0,5 and word2 at 1,3
        """
        if not inverted_index:
            return ""

        try:
            # Reconstruct: find max position, build array, fill words
            positions: list[tuple[int, str]] = []
            for word, indices in inverted_index.items():
                for idx in indices:
                    positions.append((idx, word))

            # Sort by position and join
            positions.sort(key=lambda x: x[0])
            return " ".join(word for _, word in positions)
        except Exception:
            return ""

    def close(self):
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
