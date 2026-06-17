"""Core data models for IdeaSpark."""

import json
import logging
import uuid as _uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class MemoryType(str, Enum):
    """Type of research memory entry."""
    PAPER = "paper"
    IDEA = "idea"
    REVIEW = "review"
    EXPERIMENT_PLAN = "experiment_plan"
    FAILURE_CASE = "failure_case"
    CODE_INSIGHT = "code_insight"


@dataclass
class ResearchMemoryEntry:
    """A single entry in the self-growing research memory."""
    entry_id: str
    memory_type: MemoryType
    content: str              # Text used for embedding
    metadata: dict = field(default_factory=dict)  # Structured metadata
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = ""          # Source identifier
    confidence: float = 1.0   # Confidence score

    @staticmethod
    def generate_id(prefix: str = "mem") -> str:
        """Generate a unique entry ID."""
        return f"{prefix}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{str(_uuid.uuid4())[:8]}"

    def to_document_text(self) -> str:
        """Convert to text for embedding."""
        return self.content

    def to_metadata_dict(self) -> dict:
        """Convert metadata for ChromaDB storage."""
        meta = {
            "memory_type": self.memory_type.value,
            "source": self.source,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
        }
        # Flatten top-level string/int/float metadata fields
        for k, v in self.metadata.items():
            if isinstance(v, (str, int, float, bool)):
                meta[k] = v
        return meta


class PainPointCategory(str, Enum):
    """Category of research pain points."""
    DATA = "data"
    MODEL = "model"
    TASK = "task"


class ReviewDecision(str, Enum):
    """Review decision for an idea."""
    ACCEPT = "Accept"
    REVISE = "Revise"
    REJECT = "Reject"


@dataclass
class Paper:
    """Paper metadata from Semantic Scholar."""
    paper_id: str
    title: str
    authors: list[str]
    abstract: str
    venue: str
    year: int
    citation_count: int
    url: str
    pdf_url: Optional[str] = None
    tldr: Optional[str] = None
    full_text_sections: Optional[dict[str, str]] = None  # Parsed PDF sections: {section_name: text}
    
    def to_document_text(self) -> str:
        """Convert paper to text for embedding.
        
        Includes full text sections when available for richer context.
        """
        parts = [f"Title: {self.title}", f"\nAbstract: {self.abstract}", f"\nVenue: {self.venue} ({self.year})"]
        
        if self.full_text_sections:
            # Include key sections: method, experiment, conclusion
            for section_key in ("method", "methodology", "proposed method", "experiment", "experiments",
                                "experimental", "conclusion", "conclusions", "result", "results"):
                for key, text in self.full_text_sections.items():
                    if section_key in key.lower() and text:
                        parts.append(f"\n{key.title()}: {text[:2000]}")  # Cap section length
                        break
        
        return "".join(parts)
    
    def to_bibtex(self) -> str:
        """Generate BibTeX entry for this paper."""
        import re
        
        # Generate citation key: FirstAuthorLastName + Year + first word of title
        first_author = self.authors[0] if self.authors else "Unknown"
        last_name = first_author.split()[-1].lower() if first_author != "Unknown" else "unknown"
        title_word = self.title.split()[0].lower() if self.title else "untitled"
        # Remove non-alphanumeric chars
        last_name = re.sub(r'[^a-zA-Z]', '', last_name)
        title_word = re.sub(r'[^a-zA-Z]', '', title_word)
        cite_key = f"{last_name}{self.year}{title_word}"
        
        # Determine entry type
        venue_lower = self.venue.lower() if self.venue else ""
        if any(conf in venue_lower for conf in ["cvpr", "iccv", "eccv", "miccai", "acl", "emnlp", "neurips", "icml", "aaai"]):
            entry_type = "inproceedings"
            venue_field = f"  booktitle = {{{self.venue}}}"
        else:
            entry_type = "article"
            venue_field = f"  journal = {{{self.venue}}}"
        
        authors_str = " and ".join(self.authors) if self.authors else "Unknown"
        
        # Escape special characters in title
        title_escaped = self.title.replace("&", "\\&").replace("_", "\\_")
        
        bibtex = (
            f"@{entry_type}{{{cite_key},\n"
            f"  title = {{{title_escaped}}},\n"
            f"  author = {{{authors_str}}},\n"
            f"{venue_field},\n"
            f"  year = {{{self.year}}},\n"
            f"}}"
        )
        return bibtex
    
    @property
    def citation_key(self) -> str:
        """Generate citation key for this paper."""
        import re
        first_author = self.authors[0] if self.authors else "Unknown"
        last_name = first_author.split()[-1].lower() if first_author != "Unknown" else "unknown"
        title_word = self.title.split()[0].lower() if self.title else "untitled"
        last_name = re.sub(r'[^a-zA-Z]', '', last_name)
        title_word = re.sub(r'[^a-zA-Z]', '', title_word)
        return f"{last_name}{self.year}{title_word}"


@dataclass
class PainPoint:
    """Research pain point in the domain."""
    id: str
    category: PainPointCategory
    description: str
    severity: int  # 1-5
    frequency: int  # Number of papers mentioning this
    keywords: list[str] = field(default_factory=list)
    source_papers: list[str] = field(default_factory=list)  # Paper IDs
    
    def __str__(self) -> str:
        return f"[{self.category.value}] {self.description}"


@dataclass
class IdeaProposal:
    """A research idea proposal generated by Ideation Agent."""
    id: str
    title: str
    painpoint: str
    painpoint_category: PainPointCategory
    transferred_method: str
    source_domain: str
    hypothesis: str
    expected_gain: str
    key_components: list[str] = field(default_factory=list)
    technical_approach: str = ""   # Detailed 200-300 word approach from Ideation LLM
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "title": self.title,
            "painpoint": self.painpoint,
            "painpoint_category": self.painpoint_category.value,
            "transferred_method": self.transferred_method,
            "source_domain": self.source_domain,
            "hypothesis": self.hypothesis,
            "expected_gain": self.expected_gain,
            "key_components": self.key_components,
            "technical_approach": self.technical_approach,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class ReviewResult:
    """Review result from Reviewer Agent."""
    idea_id: str
    novelty_score: int  # 1-5
    feasibility_score: int  # 1-5
    impact_score: int  # 1-5
    experiment_score: int  # 1-5
    comments: str
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    
    @property
    def overall_score(self) -> float:
        """Calculate weighted overall score."""
        weights = {
            "novelty": 0.3,
            "feasibility": 0.25,
            "impact": 0.25,
            "experiment": 0.2,
        }
        return (
            self.novelty_score * weights["novelty"]
            + self.feasibility_score * weights["feasibility"]
            + self.impact_score * weights["impact"]
            + self.experiment_score * weights["experiment"]
        )
    
    @property
    def decision(self) -> ReviewDecision:
        """Determine review decision based on overall score."""
        score = self.overall_score
        if score >= 4.0:
            return ReviewDecision.ACCEPT
        elif score >= 3.0:
            return ReviewDecision.REVISE
        else:
            return ReviewDecision.REJECT
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "idea_id": self.idea_id,
            "novelty_score": self.novelty_score,
            "feasibility_score": self.feasibility_score,
            "impact_score": self.impact_score,
            "experiment_score": self.experiment_score,
            "overall_score": self.overall_score,
            "decision": self.decision.value,
            "comments": self.comments,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "suggestions": self.suggestions,
        }


@dataclass
class CodeFeasibility:
    """Code feasibility check result from Code Checker Agent."""
    idea_id: str
    is_feasible: bool
    available_modules: list[str] = field(default_factory=list)
    implementation_sketch: str = ""
    dependencies: list[str] = field(default_factory=list)
    estimated_complexity: str = "Medium"  # Low/Medium/High
    notes: str = ""
    resource_requirements: dict = field(default_factory=dict)
    # 预期格式: {"gpu_memory": "8GB", "training_time": "24h", "disk_space": "10GB"}
    data_availability: dict = field(default_factory=dict)
    # 预期格式: {"recommended_datasets": [...], "access_difficulty": "easy|medium|hard", "notes": "..."}

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "idea_id": self.idea_id,
            "is_feasible": self.is_feasible,
            "available_modules": self.available_modules,
            "implementation_sketch": self.implementation_sketch,
            "dependencies": self.dependencies,
            "estimated_complexity": self.estimated_complexity,
            "notes": self.notes,
            "resource_requirements": self.resource_requirements,
            "data_availability": self.data_availability,
        }


@dataclass
class ExperimentPlan:
    """Experiment plan generated by Planning Agent."""
    plan_id: str
    idea_id: str
    objective: str
    datasets: list[dict] = field(default_factory=list)          # [{name, resolution, download_url, train_size, val_size, test_size, reason}]
    proposed_method: str = ""
    baselines: list[str] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)            # [{name, formula, is_primary}]
    implementation_steps: list[str] = field(default_factory=list)
    expected_results: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    # Enhanced fields for detailed experiment blueprint
    training_config: dict = field(default_factory=dict)          # {optimizer, lr, scheduler, batch_size, epochs, loss, backbone, pretrained}
    augmentation_strategy: list[str] = field(default_factory=list)
    code_logic_steps: list[dict] = field(default_factory=list)   # [{step, title, description, key_points}]
    ablation_studies: list[dict] = field(default_factory=list)   # [{name, description, expected_impact}]
    markdown_plan: str = ""                                       # Full Markdown plan text
    # Enhanced fields for academic completeness (Task 6)
    statistical_tests: list[str] = field(default_factory=list)    # e.g. ["paired t-test", "Wilcoxon signed-rank"]
    resource_estimate: dict = field(default_factory=dict)          # {gpu_memory, training_hours, disk_space}
    timeline: list[dict] = field(default_factory=list)             # [{phase, description, estimated_days}]
    failure_contingency: str = ""                                  # Fallback plan if primary approach fails
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "plan_id": self.plan_id,
            "idea_id": self.idea_id,
            "objective": self.objective,
            "datasets": self.datasets,
            "proposed_method": self.proposed_method,
            "baselines": self.baselines,
            "metrics": self.metrics,
            "implementation_steps": self.implementation_steps,
            "expected_results": self.expected_results,
            "timestamp": self.timestamp.isoformat(),
            "training_config": self.training_config,
            "augmentation_strategy": self.augmentation_strategy,
            "code_logic_steps": self.code_logic_steps,
            "ablation_studies": self.ablation_studies,
            "markdown_plan": self.markdown_plan,
            "statistical_tests": self.statistical_tests,
            "resource_estimate": self.resource_estimate,
            "timeline": self.timeline,
            "failure_contingency": self.failure_contingency,
        }


@dataclass
class ExperimentResult:
    """Experiment result parsed from user-uploaded JSON."""
    result_id: str
    plan_id: str
    metrics: dict = field(default_factory=dict)                  # {method: {metric: value}}
    ablation_results: dict = field(default_factory=dict)         # {ablation_name: {metric: value}}
    best_epoch: int = 0
    is_successful: bool = True
    visualization_descriptions: dict = field(default_factory=dict)  # {fig_name: description}
    figures: dict = field(default_factory=dict)  # {fig_key: {filename, caption, label, position, width}}
    failure_analysis: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "result_id": self.result_id,
            "plan_id": self.plan_id,
            "metrics": self.metrics,
            "ablation_results": self.ablation_results,
            "best_epoch": self.best_epoch,
            "is_successful": self.is_successful,
            "visualization_descriptions": self.visualization_descriptions,
            "figures": self.figures,
            "failure_analysis": self.failure_analysis,
        }


@dataclass
class ExperimentConfig:
    """Experiment configuration (Task Config) for the final idea."""
    experiment_id: str
    idea: IdeaProposal
    review: Optional[ReviewResult] = None
    code_feasibility: Optional[CodeFeasibility] = None
    
    # Model configuration
    architecture: str = ""
    backbone: str = ""
    pretrained: str = ""
    
    # Dataset configuration
    train_dataset: str = ""
    val_dataset: str = ""
    augmentations: list[str] = field(default_factory=list)
    
    # Training configuration
    optimizer: str = "AdamW"
    learning_rate: float = 1e-4
    batch_size: int = 16
    epochs: int = 100
    loss_function: str = "BCEDiceLoss"
    
    # Evaluation configuration
    metrics: list[str] = field(default_factory=list)
    baselines: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "experiment_id": self.experiment_id,
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "idea_title": self.idea.title,
                "review_score": self.review.overall_score if self.review else None,
            },
            "model": {
                "architecture": self.architecture,
                "backbone": self.backbone,
                "pretrained": self.pretrained,
            },
            "dataset": {
                "train": self.train_dataset,
                "val": self.val_dataset,
                "augmentation": self.augmentations,
            },
            "training": {
                "optimizer": self.optimizer,
                "lr": self.learning_rate,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "loss": self.loss_function,
            },
            "evaluation": {
                "metrics": self.metrics,
                "baseline": self.baselines,
            },
        }


# ============================================================
# 综述驱动知识库动态维护 - 数据模型
# ============================================================

@dataclass
class UpdateStats:
    """Statistics for a knowledge base update operation."""
    added: int = 0
    updated: int = 0
    flagged: int = 0
    skipped: int = 0

    def to_dict(self) -> dict:
        return {
            "added": self.added,
            "updated": self.updated,
            "flagged": self.flagged,
            "skipped": self.skipped,
        }


@dataclass
class SurveyInsights:
    """Structured knowledge extracted from survey papers."""
    source_papers: list[str] = field(default_factory=list)
    extracted_at: str = ""
    pain_points: list[dict] = field(default_factory=list)
    baselines: list[dict] = field(default_factory=list)
    datasets: list[dict] = field(default_factory=list)
    tech_trends: list[dict] = field(default_factory=list)
    research_directions: list[str] = field(default_factory=list)
    confidence_scores: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source_papers": self.source_papers,
            "extracted_at": self.extracted_at,
            "pain_points": self.pain_points,
            "baselines": self.baselines,
            "datasets": self.datasets,
            "tech_trends": self.tech_trends,
            "research_directions": self.research_directions,
            "confidence_scores": self.confidence_scores,
        }

    def save(self, path: Path) -> None:
        """Save insights to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "SurveyInsights":
        """Load insights from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            source_papers=data.get("source_papers", []),
            extracted_at=data.get("extracted_at", ""),
            pain_points=data.get("pain_points", []),
            baselines=data.get("baselines", []),
            datasets=data.get("datasets", []),
            tech_trends=data.get("tech_trends", []),
            research_directions=data.get("research_directions", []),
            confidence_scores=data.get("confidence_scores", {}),
        )


@dataclass
class UpdateReport:
    """Report of a knowledge base update operation."""
    timestamp: str = ""
    source_papers: list[str] = field(default_factory=list)
    pain_points: UpdateStats = field(default_factory=UpdateStats)
    baselines: UpdateStats = field(default_factory=UpdateStats)
    datasets: UpdateStats = field(default_factory=UpdateStats)
    tech_patterns: UpdateStats = field(default_factory=UpdateStats)
    overall_confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "source_papers": self.source_papers,
            "pain_points": self.pain_points.to_dict(),
            "baselines": self.baselines.to_dict(),
            "datasets": self.datasets.to_dict(),
            "tech_patterns": self.tech_patterns.to_dict(),
            "overall_confidence": self.overall_confidence,
            "warnings": self.warnings,
        }

    def save(self, path: Path) -> None:
        """Save report to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        """Generate a human-readable Markdown report."""
        lines = [
            "# 知识库更新报告",
            f"\n**更新时间**: {self.timestamp}",
            f"**来源综述论文**: {len(self.source_papers)} 篇",
            f"**整体置信度**: {self.overall_confidence:.2f}",
            "",
            "## 更新统计",
            "",
            "| 知识类别 | 新增 | 更新 | 标记审核 | 跳过 |",
            "|----------|------|------|----------|------|",
            f"| 痛点 | {self.pain_points.added} | {self.pain_points.updated} | {self.pain_points.flagged} | {self.pain_points.skipped} |",
            f"| 基线方法 | {self.baselines.added} | {self.baselines.updated} | {self.baselines.flagged} | {self.baselines.skipped} |",
            f"| 数据集 | {self.datasets.added} | {self.datasets.updated} | {self.datasets.flagged} | {self.datasets.skipped} |",
            f"| 技术迁移模式 | {self.tech_patterns.added} | {self.tech_patterns.updated} | {self.tech_patterns.flagged} | {self.tech_patterns.skipped} |",
        ]
        if self.warnings:
            lines.append("\n## 警告")
            for w in self.warnings:
                lines.append(f"- {w}")
        return "\n".join(lines)


# ============================================================
# Research Verification Runtime - 数据模型
# ============================================================


class ClaimType(str, Enum):
    """断言类型。"""
    METHOD = "method"
    NOVELTY = "novelty"
    DATASET = "dataset"
    BENCHMARK = "benchmark"
    ARCHITECTURE = "architecture"
    FEASIBILITY = "feasibility"


class VerificationStatus(str, Enum):
    """断言验证状态。"""
    VERIFIED = "verified"
    REFUTED = "refuted"
    PARTIAL_OVERLAP = "partial_overlap"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class RelationType(str, Enum):
    """证据与断言的关系类型。"""
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    NEUTRAL = "neutral"
    PRIOR_ART = "prior_art"


class VerificationAction(str, Enum):
    """验证决策动作。"""
    ACCEPT = "accept"
    CONDITIONAL_ACCEPT = "conditional_accept"   # Accepted with caveats (evidence insufficient but not contradictory)
    TARGETED_REFINEMENT = "targeted_refinement"
    REJECT = "reject"
    CONTINUE_SEARCH = "continue_search"


@dataclass
class Claim:
    """可验证的研究断言。"""
    id: str
    claim_type: ClaimType
    statement: str
    source_context: str  # 断言来源的上下文
    verification_priority: int  # 1-5, 越高越优先验证

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "claim_type": self.claim_type.value,
            "statement": self.statement,
            "source_context": self.source_context,
            "verification_priority": self.verification_priority,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Claim":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            claim_type=ClaimType(data.get("claim_type", "method")),
            statement=data["statement"],
            source_context=data.get("source_context", ""),
            verification_priority=data.get("verification_priority", 3),
        )


@dataclass
class EvidenceItem:
    """单条证据。"""
    source: str  # "semantic_scholar", "arxiv", "github", "web", "paperswithcode"
    title: str
    content: str
    url: str
    relevance_score: float  # 0-1
    relation_type: RelationType
    # H3: whether this evidence was reconciled against a document the tools
    # actually retrieved. Defaults True for legacy/manually-built items; the
    # VerificationAgent reconciliation step explicitly sets it False for
    # evidence that cannot be matched to a retrieved doc (or was produced with
    # no tool call), so only that path can fail an item closed.
    grounded: bool = True

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "source": self.source,
            "title": self.title,
            "content": self.content,
            "url": self.url,
            "relevance_score": self.relevance_score,
            "relation_type": self.relation_type.value,
            "grounded": self.grounded,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvidenceItem":
        """Create from dictionary."""
        return cls(
            source=data.get("source", ""),
            title=data.get("title", ""),
            content=data.get("content", ""),
            url=data.get("url", ""),
            relevance_score=data.get("relevance_score", 0.0),
            relation_type=RelationType(data.get("relation_type", "neutral")),
            grounded=data.get("grounded", True),
        )


@dataclass
class ClaimVerdict:
    """单个断言的验证裁决。"""
    claim_id: str
    status: VerificationStatus
    evidence: list[EvidenceItem] = field(default_factory=list)
    overlap_level: float = 0.0  # 0-1
    confidence: float = 0.0  # 0-1
    weakness: list[str] = field(default_factory=list)
    remaining_novelty: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "claim_id": self.claim_id,
            "status": self.status.value,
            "evidence": [e.to_dict() for e in self.evidence],
            "overlap_level": self.overlap_level,
            "confidence": self.confidence,
            "weakness": self.weakness,
            "remaining_novelty": self.remaining_novelty,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ClaimVerdict":
        """Create from dictionary."""
        return cls(
            claim_id=data["claim_id"],
            status=VerificationStatus(data.get("status", "insufficient_evidence")),
            evidence=[EvidenceItem.from_dict(e) for e in data.get("evidence", [])],
            overlap_level=data.get("overlap_level", 0.0),
            confidence=data.get("confidence", 0.0),
            weakness=data.get("weakness", []),
            remaining_novelty=data.get("remaining_novelty", []),
        )


@dataclass
class VerificationResult:
    """完整验证结果（替代原 ReviewResult 的评估角色）。"""
    idea_id: str
    claims: list[Claim] = field(default_factory=list)
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    # 多维置信度
    novelty_confidence: float = 0.0
    feasibility_confidence: float = 0.0
    evidence_density: float = 0.0
    contradiction_ratio: float = 0.0
    implementation_support: float = 0.0
    experimental_grounding: float = 0.0
    # 决策
    recommended_action: VerificationAction = VerificationAction.CONTINUE_SEARCH
    refinement_targets: list[str] = field(default_factory=list)
    # 元数据
    verification_rounds: int = 0
    total_evidence_count: int = 0
    search_budget_used: int = 0

    @property
    def is_accepted(self) -> bool:
        """Whether the verification passed all gates."""
        return self.recommended_action == VerificationAction.ACCEPT

    @property
    def overall_confidence(self) -> float:
        """Weighted overall confidence score (0-1)."""
        return (
            self.novelty_confidence * 0.30
            + self.feasibility_confidence * 0.25
            + self.evidence_density * 0.15
            + (1 - self.contradiction_ratio) * 0.15
            + self.implementation_support * 0.10
            + self.experimental_grounding * 0.05
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "idea_id": self.idea_id,
            "claims": [c.to_dict() for c in self.claims],
            "verdicts": [v.to_dict() for v in self.verdicts],
            "novelty_confidence": self.novelty_confidence,
            "feasibility_confidence": self.feasibility_confidence,
            "evidence_density": self.evidence_density,
            "contradiction_ratio": self.contradiction_ratio,
            "implementation_support": self.implementation_support,
            "experimental_grounding": self.experimental_grounding,
            "recommended_action": self.recommended_action.value,
            "refinement_targets": self.refinement_targets,
            "verification_rounds": self.verification_rounds,
            "total_evidence_count": self.total_evidence_count,
            "search_budget_used": self.search_budget_used,
            "overall_confidence": self.overall_confidence,
            "is_accepted": self.is_accepted,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VerificationResult":
        """Create from dictionary."""
        return cls(
            idea_id=data.get("idea_id", ""),
            claims=[Claim.from_dict(c) for c in data.get("claims", [])],
            verdicts=[ClaimVerdict.from_dict(v) for v in data.get("verdicts", [])],
            novelty_confidence=data.get("novelty_confidence", 0.0),
            feasibility_confidence=data.get("feasibility_confidence", 0.0),
            evidence_density=data.get("evidence_density", 0.0),
            contradiction_ratio=data.get("contradiction_ratio", 0.0),
            implementation_support=data.get("implementation_support", 0.0),
            experimental_grounding=data.get("experimental_grounding", 0.0),
            recommended_action=VerificationAction(data.get("recommended_action", "continue_search")),
            refinement_targets=data.get("refinement_targets", []),
            verification_rounds=data.get("verification_rounds", 0),
            total_evidence_count=data.get("total_evidence_count", 0),
            search_budget_used=data.get("search_budget_used", 0),
        )
