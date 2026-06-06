"""Targeted Refinement module for Research Verification Runtime.

Generates specific refinement instructions based on verification failures.
Instead of rejecting an idea outright, directs the IdeationAgent to fix
only the problematic aspects.
"""

import logging
from typing import Any

from ideaspark.models import (
    ClaimVerdict,
    IdeaProposal,
    VerificationResult,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


# Refinement strategy templates keyed by failure dimension
_REFINEMENT_STRATEGIES = {
    "novelty": {
        "description": "创新性不足",
        "strategies": [
            "增加一个独特的技术组件（如新的注意力机制、损失函数、数据增强策略）",
            "将应用场景限定到更细分的子问题",
            "引入跨模态融合或多尺度处理作为差异化点",
            "结合领域特定先验知识作为技术区别点",
        ],
    },
    "feasibility": {
        "description": "实现可行性不足",
        "strategies": [
            "简化架构设计，移除不必要的复杂模块",
            "替换不存在的API/模块为已验证的替代方案",
            "降低计算资源需求（使用轻量级骨干网络）",
            "分阶段实现：先实现核心功能，再逐步扩展",
        ],
    },
    "contradiction": {
        "description": "存在矛盾证据",
        "strategies": [
            "修改核心假设，限定适用条件和范围",
            "增加消融实验设计以验证关键假设",
            "引用并讨论矛盾文献，解释差异原因",
            "调整技术路线以规避已知失败模式",
        ],
    },
    "evidence": {
        "description": "证据不足",
        "strategies": [
            "增加更具体的实验设计和评估方案",
            "引用更多相关工作作为技术基础",
            "设计预实验(pilot study)验证核心假设",
        ],
    },
    "benchmark": {
        "description": "实验设计不合理",
        "strategies": [
            "更换为领域标准的评估指标",
            "增加与公认SOTA方法的对比基线",
            "使用领域通用的benchmark数据集",
            "添加统计显著性检验设计",
        ],
    },
}


class TargetedRefiner:
    """Generate targeted refinement instructions based on verification failures.
    
    Maps verification failure types to specific, actionable improvement strategies
    that can be passed to IdeationAgent.refine().
    """

    def generate_refinement_feedback(
        self,
        verification_result: VerificationResult,
        idea: IdeaProposal,
    ) -> dict[str, Any]:
        """Generate structured refinement feedback for IdeationAgent.
        
        Args:
            verification_result: The verification result with failures identified
            idea: The current idea being refined
            
        Returns:
            Dict compatible with IdeationAgent.refine(review_feedback=...)
            containing:
                - weaknesses: list[str]
                - suggestions: list[str]
                - comments: str
                - scores: dict
                - refinement_targets: list[str]
        """
        weaknesses = []
        suggestions = []
        targets = verification_result.refinement_targets

        for target in targets:
            # Parse target format: "dimension:description"
            parts = target.split(":", 1)
            dimension = parts[0].strip() if parts else "evidence"
            
            strategy = _REFINEMENT_STRATEGIES.get(dimension, _REFINEMENT_STRATEGIES["evidence"])
            weaknesses.append(strategy["description"])
            suggestions.extend(strategy["strategies"][:2])  # Top 2 strategies per dimension

        # Add specific weaknesses from claim verdicts
        for verdict in verification_result.verdicts:
            if verdict.status == VerificationStatus.REFUTED:
                for w in verdict.weakness[:2]:
                    weaknesses.append(w)
            elif verdict.status == VerificationStatus.PARTIAL_OVERLAP:
                for w in verdict.weakness[:1]:
                    weaknesses.append(f"[部分重叠] {w}")

        # Build comments
        comments = self._build_refinement_comments(verification_result)

        # Build scores dict (mapped to old ReviewResult format for compatibility)
        scores = {
            "overall": f"{verification_result.overall_confidence:.2f}",
            "novelty": int(verification_result.novelty_confidence * 5),
            "feasibility": int(verification_result.feasibility_confidence * 5),
            "impact": 3,  # Not directly measured by verification
        }

        return {
            "weaknesses": weaknesses,
            "suggestions": suggestions,
            "comments": comments,
            "scores": scores,
            "refinement_targets": targets,
        }

    def get_priority_refinement_target(
        self,
        verification_result: VerificationResult,
    ) -> str:
        """Get the single highest-priority refinement target.
        
        Returns:
            The most critical refinement dimension
        """
        targets = verification_result.refinement_targets
        if not targets:
            return "evidence"

        # Priority order: contradiction > novelty > feasibility > evidence
        priority_order = ["contradiction", "novelty", "feasibility", "evidence", "benchmark"]
        for dim in priority_order:
            for target in targets:
                if target.startswith(dim):
                    return dim
        return "evidence"

    def _build_refinement_comments(self, result: VerificationResult) -> str:
        """Build a comprehensive refinement comment."""
        lines = ["基于证据驱动验证的定向修复建议：\n"]

        lines.append(f"- 创新性置信度: {result.novelty_confidence:.2f}")
        lines.append(f"- 可行性置信度: {result.feasibility_confidence:.2f}")
        lines.append(f"- 矛盾比例: {result.contradiction_ratio:.2f}")
        lines.append(f"- 证据密度: {result.evidence_density:.2f}")
        lines.append("")

        if result.refinement_targets:
            lines.append("需要修复的方面：")
            for t in result.refinement_targets:
                lines.append(f"  • {t}")

        # Add remaining novelty points to preserve
        remaining_novelty = []
        for v in result.verdicts:
            remaining_novelty.extend(v.remaining_novelty)
        if remaining_novelty:
            lines.append("\n请保留以下仍然新颖的部分：")
            for rn in remaining_novelty[:5]:
                lines.append(f"  ✓ {rn}")

        return "\n".join(lines)
