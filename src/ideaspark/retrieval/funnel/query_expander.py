"""Stage 1: Multi-Query Expansion for Funnel Retrieval Architecture.

Generates 3-10 diverse query views from a research idea to maximize
broad recall coverage across multiple dimensions:
  - task-centric, painpoint-centric, method-centric, cross-domain
  - claim-centric, transfer-centric, adversarial, failure-mode
"""

import json
import logging
import re
from typing import Optional

from ideaspark.models import IdeaProposal

logger = logging.getLogger(__name__)

# Default query view templates (used when LLM is unavailable)
_FALLBACK_VIEWS = [
    ("task_centric", "Task-focused search for related work"),
    ("painpoint_centric", "Painpoint-driven search"),
    ("method_centric", "Method-specific search"),
    ("adversarial", "Adversarial prior-art search"),
]


class QueryExpander:
    """Generate multi-view adversarial search queries from a research idea.

    Uses the fast LLM to expand a single idea into 5-8 query
    perspectives, each targeting a different angle of potential
    prior art. Falls back to simple keyword concatenation if the
    LLM call fails.
    """

    def __init__(self):
        """Initialize QueryExpander with lazy-loaded fast LLM."""
        self._llm = None

    @property
    def llm(self):
        """Lazy-load the fast LLM client."""
        if self._llm is None:
            from ideaspark.llm.deepseek import DeepSeekClient
            from ideaspark.config.settings import get_settings

            settings = get_settings()
            self._llm = DeepSeekClient(
                model=settings.fast_model or settings.deepseek_model,
            )
        return self._llm

    def expand(
        self,
        idea: IdeaProposal,
        painpoint_text: str,
        domain: str,
        count: int = 5,
    ) -> list[dict]:
        """Generate multi-view search queries for broad recall.

        Args:
            idea: The generated research idea.
            painpoint_text: Pain point description text.
            domain: Research domain name.
            count: Target number of query views (clamped to 3-10).

        Returns:
            List of dicts: [{"view_name": str, "query_text": str}, ...]

        If LLM fails, returns a single fallback query view.
        """
        count = max(3, min(count, 10))

        try:
            from ideaspark.llm.base import Message

            prompt_text = self._build_prompt(idea, painpoint_text, domain, count)
            response = self.llm.chat(
                messages=[Message(role="user", content=prompt_text)],
                temperature=0.3,
            )
            queries = self._parse_response(response.content)

            if queries and len(queries) >= 3:
                logger.info(
                    f"[QueryExpander] Generated {len(queries)} query views"
                )
                return queries[:count]

        except Exception as e:
            logger.warning(f"[QueryExpander] LLM expansion failed: {e}")

        # Fallback: single query combining painpoint + domain
        fallback_query = f"{painpoint_text} {domain}".strip()
        logger.info(
            f"[QueryExpander] Falling back to single query: {fallback_query[:80]}"
        )
        return [{"view_name": "original", "query_text": fallback_query}]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(
        idea: IdeaProposal,
        painpoint_text: str,
        domain: str,
        count: int,
    ) -> str:
        """Build the multi-view query expansion prompt."""
        return (
            "你是一位研究检索专家。给定一个研究想法，请生成多个不同视角的搜索查询词，"
            "用于在学术数据库中全面检索可能构成 prior art 威胁的论文。\n\n"
            f"## 研究领域\n{domain}\n\n"
            f"## 研究痛点\n{painpoint_text}\n\n"
            f"## 研究想法\n"
            f"标题: {idea.title}\n"
            f"假设: {idea.hypothesis}\n"
            f"迁移方法: {idea.transferred_method}\n"
            f"来源领域: {idea.source_domain}\n"
            f"关键组件: {', '.join(idea.key_components) if idea.key_components else 'N/A'}\n\n"
            f"## 要求\n"
            f"生成恰好 {count} 个不同视角的搜索查询词。每个查询词应该是 3-8 个英文关键词，"
            f"专门针对学术搜索引擎（如 Semantic Scholar、arXiv）优化。\n\n"
            "必须包含以下视角（每个一行）：\n"
            "1. task-centric: 聚焦任务本身的检索\n"
            "2. painpoint-centric: 聚焦痛点的检索\n"
            "3. method-centric: 聚焦方法的检索\n"
            "4. cross-domain: 跨领域检索\n"
            "5. claim-centric: 聚焦核心声明的检索\n"
            "6. transfer-centric: 聚焦技术迁移路径的检索\n"
            "7. adversarial: '证伪'视角 —— 什么论文会让这个想法不再新颖？\n"
            "8. failure-mode: 检索 limitations、failure cases、negative results\n\n"
            "请用 JSON 数组格式输出，每个元素包含 view_name 和 query_text：\n"
            '[\n'
            '  {"view_name": "task_centric", "query_text": "building extraction semantic segmentation"},\n'
            '  {"view_name": "method_centric", "query_text": "graph neural network boundary refinement"},\n'
            '  ...\n'
            ']\n\n'
            "只输出 JSON 数组，不要输出其他内容。"
        )

    @staticmethod
    def _parse_response(response: str) -> Optional[list[dict]]:
        """Parse LLM JSON response into query views list."""
        try:
            # Find JSON array in response
            json_match = re.search(r"\[[\s\S]*\]", response)
            if not json_match:
                return None

            json_str = json_match.group()
            # Clean trailing commas before ] or }
            json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
            data = json.loads(json_str)

            if not isinstance(data, list):
                return None

            queries = []
            for item in data:
                if isinstance(item, dict):
                    view_name = str(item.get("view_name", "unknown"))
                    query_text = str(item.get("query_text", ""))
                    if query_text:
                        queries.append({
                            "view_name": view_name,
                            "query_text": query_text,
                        })

            return queries if queries else None

        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"[QueryExpander] Parse failed: {e}")
            return None
