"""Research proposal generator for IdeaSpark."""

import logging
from datetime import datetime
from typing import Optional

from ideaspark.models import CodeFeasibility, IdeaProposal, Paper, ReviewResult

logger = logging.getLogger(__name__)


class ProposalGenerator:
    """Generator for research proposal documents in Markdown format."""

    def __init__(self):
        """Initialize proposal generator."""
        pass

    def generate(
        self,
        idea: IdeaProposal,
        review: Optional[ReviewResult] = None,
        feasibility: Optional[CodeFeasibility] = None,
        retrieved_papers: Optional[list[Paper]] = None,
        verification_result: Optional[dict] = None,
        claim_verdicts: Optional[list[dict]] = None,
    ) -> str:
        """
        Generate a research proposal document.

        Args:
            idea: The research idea proposal
            review: Optional review result
            feasibility: Optional code feasibility assessment
            retrieved_papers: Optional list of retrieved papers
            verification_result: Optional verification result dict from VerificationPlanner
            claim_verdicts: Optional list of claim verdict dicts with evidence bindings

        Returns:
            Markdown formatted research proposal string
        """
        # Build claim_id -> statement lookup so the binding table can show the
        # actual claim text (verdicts only carry claim_id).
        claim_lookup = {}
        if verification_result and isinstance(verification_result, dict):
            for c in verification_result.get("claims", []) or []:
                if isinstance(c, dict) and c.get("id"):
                    claim_lookup[c["id"]] = c.get("statement", "")

        sections = [
            self._generate_header(idea),
            self._generate_abstract(idea),
            self._generate_background(idea, retrieved_papers),
            self._generate_methodology(idea, retrieved_papers, feasibility),
            self._generate_expected_gain(idea),
            self._generate_key_components(idea),
            self._generate_claim_evidence_table(claim_verdicts, claim_lookup),
            self._generate_feasibility(feasibility),
            self._generate_review_summary(review),
            self._generate_verification_summary(verification_result),
            self._generate_references(retrieved_papers),
        ]

        # Filter out empty sections
        content = "\n\n".join(s for s in sections if s.strip())
        return content

    def _generate_header(self, idea: IdeaProposal) -> str:
        """Generate proposal header."""
        return (
            f"# 研究提案：{idea.title}\n\n"
            f"**提案编号：** {idea.id}  \n"
            f"**日期：** {datetime.now().strftime('%Y-%m-%d')}  \n"
            f"**类别：** {idea.painpoint_category.value}  \n"
            f"**迁移方法：** {idea.transferred_method}  \n"
            f"**源领域：** {idea.source_domain}"
        )

    @staticmethod
    def _decap_first(text: str) -> str:
        """Lowercase only the first character for sentence flow, preserving acronyms.

        e.g. "CNN-based U-Net improves IoU" -> "cNN-..." is WRONG, so we only
        decapitalize when the first word is not an all-caps / mixed-caps acronym.
        """
        text = text.strip()
        if not text:
            return text
        first_word = text.split()[0]
        # If the first word looks like an acronym or has internal caps (U-Net, IoU,
        # CNN), leave it untouched to avoid mangling.
        if any(c.isupper() for c in first_word[1:]) or first_word.isupper():
            return text
        return text[0].lower() + text[1:]

    def _generate_abstract(self, idea: IdeaProposal) -> str:
        """Generate abstract section."""
        return (
            f"## 摘要\n\n"
            f"本提案提出一种新颖方法，将 **{idea.transferred_method}** 从 "
            f"**{idea.source_domain}** 领域迁移至目标领域，以应对以下研究痛点："
            f"{idea.painpoint}。"
            f"核心假设为：{idea.hypothesis} "
            f"该方法有望实现：{idea.expected_gain}。"
        )

    @staticmethod
    def _cite_marker(papers: Optional[list], n: int = 3) -> str:
        """Build an inline citation marker like " [1], [2], [3]" for the top-n papers.

        Indices correspond to the order papers appear in _generate_references,
        which is the same list passed here. Returns "" if no papers.
        """
        if not papers:
            return ""
        count = min(n, len(papers))
        markers = ", ".join(f"[{i}]" for i in range(1, count + 1))
        return f" {markers}"

    def _generate_background(self, idea: IdeaProposal, papers: Optional[list] = None) -> str:
        """Generate research background section."""
        cite = self._cite_marker(papers)
        ref_line = ""
        if cite:
            ref_line = f"\n\n该领域的已有工作可参见关键参考文献{cite}。"
        return (
            f"## 研究背景\n\n"
            f"### 痛点\n\n"
            f"{idea.painpoint}\n\n"
            f"### 类别\n\n"
            f"该痛点属于 **{idea.painpoint_category.value}** 类别，"
            f"表明主要挑战在于{self._category_description(idea.painpoint_category.value)}。"
            f"{ref_line}"
        )

    def _category_description(self, category: str) -> str:
        """Return descriptive text for pain point category."""
        descriptions = {
            "data": "数据可获得性、质量或标注方面的挑战",
            "model": "模型架构、表征或学习能力方面的局限",
            "task": "任务定义、评估或应用场景方面的约束",
        }
        return descriptions.get(category, "特定领域的研究挑战")

    def _generate_methodology(
        self,
        idea: IdeaProposal,
        papers: Optional[list] = None,
        feasibility: Optional[CodeFeasibility] = None,
    ) -> str:
        """Generate methodology section.

        Prefers the idea's own ``technical_approach`` (produced by the Ideation
        agent) over a generic templated sentence, and folds in the feasibility
        implementation sketch when available so the section reflects this
        specific idea rather than boilerplate.
        """
        cite = self._cite_marker(papers)
        ref_line = ""
        if cite:
            ref_line = (
                f"\n\n该迁移策略借鉴并建立在检索到的最相关工作之上{cite}。"
            )

        # Use the rich, idea-specific approach when present; otherwise fall back
        # to the generic description so older ideas without the field still render.
        approach = (getattr(idea, "technical_approach", "") or "").strip()
        if approach:
            transfer_para = approach
        else:
            transfer_para = (
                f"我们将 **{idea.transferred_method}** 从 **{idea.source_domain}** "
                f"迁移至目标领域。其核心洞见在于：该方法的结构或功能特性"
                f"可被改造，以新颖且有效的方式应对所识别的痛点。"
            )

        section = (
            f"## 方法\n\n"
            f"### 核心假设\n\n"
            f"{idea.hypothesis}\n\n"
            f"### 跨领域迁移策略\n\n"
            f"我们将 **{idea.transferred_method}** 从 **{idea.source_domain}** "
            f"迁移至目标领域。{transfer_para}"
            f"{ref_line}"
        )

        # Fold in the implementation sketch from feasibility analysis if present,
        # giving the methodology a concrete realization path.
        sketch = (getattr(feasibility, "implementation_sketch", "") or "").strip() if feasibility else ""
        if sketch:
            section += f"\n\n### 实现路径\n\n{sketch}"

        return section

    def _generate_expected_gain(self, idea: IdeaProposal) -> str:
        """Generate expected gain section."""
        return f"## 预期收益\n\n{idea.expected_gain}"

    def _generate_key_components(self, idea: IdeaProposal) -> str:
        """Generate key components section."""
        if not idea.key_components:
            return ""

        items = "\n".join(f"- {c}" for c in idea.key_components)
        return f"## 关键组件\n\n{items}"

    def _generate_feasibility(self, feasibility: Optional[CodeFeasibility]) -> str:
        """Generate feasibility analysis section."""
        if feasibility is None:
            return ""

        section = "## 可行性分析\n\n"
        section += f"**是否可行：** {'是' if feasibility.is_feasible else '否'}  \n"
        section += f"**预估复杂度：** {feasibility.estimated_complexity}  \n"

        if feasibility.available_modules:
            section += "\n### 可用模块\n\n"
            section += "\n".join(f"- {m}" for m in feasibility.available_modules)
            section += "\n"

        if feasibility.dependencies:
            section += "\n### 依赖项\n\n"
            section += "\n".join(f"- {d}" for d in feasibility.dependencies)
            section += "\n"

        if feasibility.implementation_sketch:
            section += f"\n### 实现概要\n\n{feasibility.implementation_sketch}\n"

        if feasibility.notes:
            section += f"\n### 备注\n\n{feasibility.notes}\n"

        return section

    def _generate_review_summary(self, review: Optional[ReviewResult]) -> str:
        """Generate review summary section."""
        if review is None:
            return ""

        section = "## 评审小结\n\n"
        section += f"**综合得分：** {review.overall_score:.2f} / 5.0  \n"
        section += f"**决策：** {review.decision.value}  \n\n"
        section += "### 得分细项\n\n"
        section += f"| 评估维度 | 得分 |\n|---|---|\n"
        section += f"| 新颖性 | {review.novelty_score} / 5 |\n"
        section += f"| 可行性 | {review.feasibility_score} / 5 |\n"
        section += f"| 影响力 | {review.impact_score} / 5 |\n"
        section += f"| 实验设计 | {review.experiment_score} / 5 |\n"

        if review.strengths:
            section += "\n### 优势\n\n"
            section += "\n".join(f"- {s}" for s in review.strengths)
            section += "\n"

        if review.weaknesses:
            section += "\n### 不足\n\n"
            section += "\n".join(f"- {w}" for w in review.weaknesses)
            section += "\n"

        if review.suggestions:
            section += "\n### 建议\n\n"
            section += "\n".join(f"- {s}" for s in review.suggestions)
            section += "\n"

        if review.comments:
            section += f"\n### 评审意见\n\n{review.comments}\n"

        return section

    def _generate_claim_evidence_table(
        self,
        claim_verdicts: Optional[list[dict]],
        claim_lookup: Optional[dict] = None,
    ) -> str:
        """Generate claim-evidence binding table showing each claim with its evidence.

        Reads the real ``ClaimVerdict.to_dict()`` shape produced by the
        verification runtime:
            - claim_id: str
            - status: "verified"/"refuted"/"partial_overlap"/"insufficient_evidence"
            - confidence: float (0-1)
            - evidence: list of EvidenceItem dicts ({source, title, url, ...})

        ``claim_lookup`` maps claim_id -> statement text (built from the
        verification result's claims) so the table can show the actual claim
        rather than an opaque id. Falls back gracefully when absent.
        """
        if not claim_verdicts:
            return ""

        claim_lookup = claim_lookup or {}

        section = "## 断言-证据绑定\n\n"
        section += "| # | 断言 | 结论 | 置信度 | 证据来源 |\n"
        section += "|---|------|------|--------|----------|\n"

        # Map verification status -> human-readable Chinese verdict with indicator.
        status_display = {
            "verified": "✅ 已验证",
            "refuted": "❌ 被证伪",
            "partial_overlap": "🔶 部分重叠",
            "insufficient_evidence": "⚠ 证据不足",
        }

        for i, cv in enumerate(claim_verdicts, 1):
            # Resolve claim text: prefer an explicit statement, else look up by id.
            claim_text = (
                cv.get("statement")
                or cv.get("claim")
                or claim_lookup.get(cv.get("claim_id", ""), "")
                or cv.get("claim_id", "")
            )
            if len(claim_text) > 80:
                claim_text = claim_text[:77] + "..."

            status = cv.get("status", cv.get("verdict", "insufficient_evidence"))
            verdict_display = status_display.get(status, status)

            confidence = cv.get("confidence", 0) or 0
            conf_display = f"{confidence:.2f}"

            # Derive sources from the evidence items (title, else source label).
            evidence = cv.get("evidence", []) or []
            source_names = []
            for ev in evidence:
                if isinstance(ev, dict):
                    name = ev.get("title") or ev.get("source") or ""
                    if name:
                        source_names.append(str(name))
            if source_names:
                sources_display = "; ".join(s[:40] for s in source_names[:3])
                if len(source_names) > 3:
                    sources_display += f" 等 {len(source_names)} 项"
            elif evidence:
                sources_display = f"{len(evidence)} 条证据"
            else:
                sources_display = "未找到证据"

            section += f"| {i} | {claim_text} | {verdict_display} | {conf_display} | {sources_display} |\n"

        # Summary statistics
        total = len(claim_verdicts)

        def _status_of(cv: dict) -> str:
            return cv.get("status", cv.get("verdict", ""))

        verified = sum(1 for cv in claim_verdicts if _status_of(cv) == "verified")
        refuted = sum(1 for cv in claim_verdicts if _status_of(cv) == "refuted")
        partial = sum(1 for cv in claim_verdicts if _status_of(cv) == "partial_overlap")
        insufficient = sum(
            1 for cv in claim_verdicts if _status_of(cv) == "insufficient_evidence"
        )

        section += (
            f"\n**小结：** 共核查 {total} 条断言 —— "
            f"{verified} 条已验证，{refuted} 条被证伪，"
            f"{partial} 条部分重叠，{insufficient} 条证据不足\n"
        )

        return section

    def _generate_verification_summary(self, verification_result: Optional[dict]) -> str:
        """Generate verification summary section from VerificationPlanner result."""
        if not verification_result or not isinstance(verification_result, dict):
            return ""

        section = "## 验证小结\n\n"

        # Overall confidence
        overall_conf = verification_result.get("overall_confidence")
        if overall_conf is not None:
            section += f"**综合置信度：** {overall_conf:.2f}  \n"

        # Verification rounds
        rounds = verification_result.get("verification_rounds")
        if rounds is not None:
            section += f"**验证轮次：** {rounds}  \n"

        # Final decision
        decision = verification_result.get("final_decision", "")
        if decision:
            section += f"**决策：** {decision}  \n"

        # Key metrics table
        metric_labels = {
            "novelty_confidence": "新颖性置信度",
            "feasibility_confidence": "可行性置信度",
            "evidence_density": "证据密度",
            "contradiction_ratio": "矛盾比例",
        }
        metrics = {}
        for key in metric_labels:
            val = verification_result.get(key)
            if val is not None:
                metrics[key] = val

        if metrics:
            section += "\n### 验证指标\n\n"
            section += "| 指标 | 数值 |\n|---|---|\n"
            for k, v in metrics.items():
                section += f"| {metric_labels[k]} | {v:.2f} |\n"

        # Refinement targets (if any)
        targets = verification_result.get("refinement_targets", [])
        if targets:
            section += "\n### 优化目标\n\n"
            section += "\n".join(f"- {t}" for t in targets)
            section += "\n"

        return section

    @staticmethod
    def _normalize_paper_dict(paper: dict) -> dict:
        """Normalize paper dict to ensure top-level fields for display.

        Handles both formats:
        - API papers: {"title": ..., "authors": ..., ...} (top-level)
        - Vector store papers: {"metadata": {"title": ..., ...}, "document": ...} (nested)

        Authors may be a list (API) or a "; "-delimited string (vector store
        metadata, which cannot hold lists); both are normalized to a list.
        """
        metadata = paper.get("metadata", {})
        raw_authors = paper.get("authors") or metadata.get("authors", [])
        if isinstance(raw_authors, str):
            authors = [a.strip() for a in raw_authors.split(";") if a.strip()]
        else:
            authors = raw_authors or []
        return {
            "title": paper.get("title") or metadata.get("title", "未知标题"),
            "authors": authors,
            "year": paper.get("year") or metadata.get("year", 0),
            "venue": paper.get("venue") or metadata.get("venue", ""),
        }

    def _generate_references(self, papers: Optional[list]) -> str:
        """Generate references section.

        Supports both Paper objects and plain dicts (from vectorstore / novelty checker).
        """
        if not papers:
            return ""

        section = "## 参考文献\n\n"
        for idx, paper in enumerate(papers, 1):
            # 兼容 dict 和 Paper 对象
            if isinstance(paper, dict):
                normalized = self._normalize_paper_dict(paper)
                authors = normalized.get("authors", [])
                title = normalized.get("title", "未知标题")
                year = normalized.get("year", 0)
                venue = normalized.get("venue", "")
            else:
                authors = paper.authors
                title = paper.title
                year = paper.year
                venue = paper.venue

            # Build the citation, omitting empty parts instead of printing
            # "Unknown" / "(0)" placeholders that read as broken.
            parts = []
            if authors:
                authors_str = ", ".join(authors[:3])
                if len(authors) > 3:
                    authors_str += " et al."
                parts.append(authors_str)
            if year:
                parts.append(f"({year})")
            prefix = " ".join(parts)
            line = f"{idx}. "
            line += f"{prefix}. " if prefix else ""
            line += f"*{title}*."
            if venue:
                line += f" {venue}."
            section += line + "\n"

        return section
