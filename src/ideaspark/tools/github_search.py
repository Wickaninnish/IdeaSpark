"""GitHub Search Client for IdeaSpark Agentic Search.

Provides code and repository search capabilities so that agents can
autonomously find open-source implementations, relevant projects,
and code snippets during their reasoning process.
"""

import json
import logging
from typing import Optional

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ideaspark.config.settings import get_settings

logger = logging.getLogger(__name__)


class GitHubSearchClient:
    """GitHub Code/Repository search client.

    Uses GitHub REST API v3 for searching repositories and code.
    Supports both authenticated (higher rate limits) and unauthenticated access.
    """

    BASE_URL = "https://api.github.com"

    def __init__(self, token: Optional[str] = None):
        """Initialize GitHub search client.

        Args:
            token: GitHub personal access token (optional, increases rate limits)
        """
        settings = get_settings()
        self.token = token or settings.github_token

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        self.client = httpx.Client(
            base_url=self.BASE_URL,
            headers=headers,
            timeout=30.0,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    def search_repositories(
        self,
        query: str,
        language: str = "python",
        sort: str = "stars",
        limit: int = 5,
    ) -> list[dict]:
        """Search GitHub repositories.

        Args:
            query: Search query (e.g. "building extraction segmentation")
            language: Programming language filter
            sort: Sort by "stars", "forks", "updated"
            limit: Maximum results to return

        Returns:
            List of repository info dicts
        """
        search_query = f"{query} language:{language}"
        params = {
            "q": search_query,
            "sort": sort,
            "order": "desc",
            "per_page": min(limit, 30),
        }

        logger.info(f"GitHub repo search: '{query}' (lang={language}, sort={sort})")

        try:
            response = self.client.get("/search/repositories", params=params)

            if response.status_code == 403:
                logger.warning("GitHub API rate limited. Consider setting GITHUB_TOKEN.")
                return []

            response.raise_for_status()
            data = response.json()

            repos = []
            for item in data.get("items", [])[:limit]:
                repos.append({
                    "name": item.get("full_name", ""),
                    "description": item.get("description", "") or "",
                    "url": item.get("html_url", ""),
                    "stars": item.get("stargazers_count", 0),
                    "forks": item.get("forks_count", 0),
                    "language": item.get("language", ""),
                    "updated_at": item.get("updated_at", ""),
                    "topics": item.get("topics", []),
                })

            logger.info(f"GitHub found {len(repos)} repositories")
            return repos

        except httpx.HTTPStatusError as e:
            logger.error(f"GitHub search error (HTTP {e.response.status_code})")
            return []
        except Exception as e:
            logger.error(f"GitHub search failed: {e}")
            return []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    def search_code(
        self,
        query: str,
        language: str = "python",
        limit: int = 5,
    ) -> list[dict]:
        """Search code on GitHub.

        Args:
            query: Code search query (e.g. "class BuildingExtractor nn.Module")
            language: Programming language filter
            limit: Maximum results to return

        Returns:
            List of code result dicts
        """
        search_query = f"{query} language:{language}"
        params = {
            "q": search_query,
            "per_page": min(limit, 30),
        }

        logger.info(f"GitHub code search: '{query}' (lang={language})")

        try:
            response = self.client.get("/search/code", params=params)

            if response.status_code == 403:
                logger.warning("GitHub API rate limited for code search.")
                return []

            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("items", [])[:limit]:
                repo = item.get("repository", {})
                results.append({
                    "file_name": item.get("name", ""),
                    "file_path": item.get("path", ""),
                    "repo": repo.get("full_name", ""),
                    "repo_url": repo.get("html_url", ""),
                    "html_url": item.get("html_url", ""),
                    "repo_stars": repo.get("stargazers_count", 0),
                    "repo_description": repo.get("description", "") or "",
                })

            logger.info(f"GitHub found {len(results)} code results")
            return results

        except httpx.HTTPStatusError as e:
            logger.error(f"GitHub code search error (HTTP {e.response.status_code})")
            return []
        except Exception as e:
            logger.error(f"GitHub code search failed: {e}")
            return []

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    def get_repo_readme(self, owner: str, repo: str) -> str:
        """Get repository README content.

        Args:
            owner: Repository owner
            repo: Repository name

        Returns:
            README content as string (truncated if too long)
        """
        logger.info(f"Fetching README for {owner}/{repo}")

        try:
            response = self.client.get(
                f"/repos/{owner}/{repo}/readme",
                headers={"Accept": "application/vnd.github.raw+json"},
            )

            if response.status_code == 404:
                return "README not found"

            response.raise_for_status()
            content = response.text

            # Truncate if too long
            if len(content) > 3000:
                content = content[:3000] + "\n... [README truncated]"

            return content

        except Exception as e:
            logger.error(f"Failed to get README for {owner}/{repo}: {e}")
            return f"Error fetching README: {e}"

    def close(self):
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
