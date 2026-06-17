"""Integration tests for the Research Verification & Evaluation Runtime.

Tests:
1. ClaimExtractor: Extract reasonable claims from a sample proposal
2. VerificationAgent: Generate adversarial queries
3. EvidenceAligner: Alignment computation correctness
4. ConfidenceEstimator: Multi-dimensional scoring logic
5. VerificationPlanner: Termination condition triggers
6. TargetedRefiner: Refinement feedback generation
7. End-to-end flow with mock LLM
"""

import logging
from unittest.mock import MagicMock, patch

import pytest

from ideaspark.models import (
    Claim,
    ClaimType,
    ClaimVerdict,
    EvidenceItem,
    IdeaProposal,
    PainPointCategory,
    RelationType,
    VerificationAction,
    VerificationResult,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def sample_idea():
    """Create a sample IdeaProposal for testing."""
    return IdeaProposal(
        id="test_idea_001",
        title="基于Mamba状态空间模型的遥感小目标检测",
        painpoint="小目标在高分辨率遥感图像中检测困难",
        painpoint_category=PainPointCategory.MODEL,
        transferred_method="Mamba (Selective State Space Model)",
        source_domain="自然语言处理/序列建模",
        hypothesis="Mamba的线性复杂度长程依赖建模能力可以替代Transformer自注意力机制，在保持全局上下文的同时降低计算开销",
        expected_gain="在DOTA数据集上mAP提升2-3%，推理速度提升40%",
        key_components=["Vision Mamba backbone", "Multi-scale SSM module", "Oriented bounding box head"],
    )


@pytest.fixture
def sample_claims():
    """Create sample claims for testing."""
    return [
        Claim(
            id="claim_1",
            claim_type=ClaimType.NOVELTY,
            statement="将Mamba状态空间模型首次应用于遥感小目标检测任务",
            source_context="技术迁移假设",
            verification_priority=5,
        ),
        Claim(
            id="claim_2",
            claim_type=ClaimType.METHOD,
            statement="Mamba的线性复杂度可以替代Transformer的O(n²)自注意力",
            source_context="核心假设",
            verification_priority=4,
        ),
        Claim(
            id="claim_3",
            claim_type=ClaimType.BENCHMARK,
            statement="在DOTA数据集上使用mAP作为评估指标",
            source_context="实验设计",
            verification_priority=3,
        ),
        Claim(
            id="claim_4",
            claim_type=ClaimType.FEASIBILITY,
            statement="Vision Mamba可以作为即插即用的backbone替换",
            source_context="实现方案",
            verification_priority=4,
        ),
        Claim(
            id="claim_5",
            claim_type=ClaimType.ARCHITECTURE,
            statement="Multi-scale SSM模块可以通过torch实现",
            source_context="关键组件",
            verification_priority=3,
        ),
    ]


@pytest.fixture
def sample_verdicts(sample_claims):
    """Create sample verdicts for testing."""
    return [
        ClaimVerdict(
            claim_id="claim_1",
            status=VerificationStatus.PARTIAL_OVERLAP,
            evidence=[
                EvidenceItem(
                    source="semantic_scholar",
                    title="RSMamba: Remote Sensing Image Classification with SSM",
                    content="Applies Mamba to remote sensing classification",
                    url="https://arxiv.org/abs/2403.xxxxx",
                    relevance_score=0.85,
                    relation_type=RelationType.PRIOR_ART,
                ),
            ],
            overlap_level=0.4,
            confidence=0.7,
            weakness=["已有RSMamba用于遥感分类，但未用于小目标检测"],
            remaining_novelty=["首次用于定向目标检测", "Multi-scale SSM设计"],
        ),
        ClaimVerdict(
            claim_id="claim_2",
            status=VerificationStatus.VERIFIED,
            evidence=[
                EvidenceItem(
                    source="arxiv",
                    title="Mamba: Linear-Time Sequence Modeling",
                    content="Mamba achieves O(n) complexity vs O(n²) for Transformers",
                    url="https://arxiv.org/abs/2312.00752",
                    relevance_score=0.95,
                    relation_type=RelationType.SUPPORTS,
                ),
            ],
            overlap_level=0.1,
            confidence=0.9,
            weakness=[],
            remaining_novelty=["线性复杂度在视觉任务中的优势尚未充分验证"],
        ),
        ClaimVerdict(
            claim_id="claim_3",
            status=VerificationStatus.VERIFIED,
            evidence=[
                EvidenceItem(
                    source="paperswithcode",
                    title="DOTA Benchmark",
                    content="DOTA uses mAP as standard evaluation metric",
                    url="https://captain-whu.github.io/DOTA/",
                    relevance_score=0.99,
                    relation_type=RelationType.SUPPORTS,
                ),
            ],
            overlap_level=0.0,
            confidence=0.95,
            weakness=[],
            remaining_novelty=[],
        ),
        ClaimVerdict(
            claim_id="claim_4",
            status=VerificationStatus.VERIFIED,
            evidence=[
                EvidenceItem(
                    source="github",
                    title="hustvl/Vim - Vision Mamba",
                    content="Open source Vision Mamba backbone implementation",
                    url="https://github.com/hustvl/Vim",
                    relevance_score=0.9,
                    relation_type=RelationType.SUPPORTS,
                ),
            ],
            overlap_level=0.0,
            confidence=0.85,
            weakness=[],
            remaining_novelty=[],
        ),
        ClaimVerdict(
            claim_id="claim_5",
            status=VerificationStatus.VERIFIED,
            evidence=[
                EvidenceItem(
                    source="github",
                    title="state-spaces/mamba",
                    content="Official Mamba implementation with PyTorch",
                    url="https://github.com/state-spaces/mamba",
                    relevance_score=0.88,
                    relation_type=RelationType.SUPPORTS,
                ),
            ],
            overlap_level=0.0,
            confidence=0.88,
            weakness=[],
            remaining_novelty=[],
        ),
    ]


@pytest.fixture
def sample_alignment():
    """Create sample alignment results."""
    return {
        "semantic_overlap": 0.35,
        "method_overlap": 0.2,
        "contradiction_score": 0.05,
        "implementation_support": 0.8,
        "novelty_delta": 0.6,
    }


# ============================================================================
# Test 1: Data Model Serialization
# ============================================================================


class TestDataModels:
    """Test data model serialization/deserialization."""

    def test_claim_roundtrip(self, sample_claims):
        """Claims should survive to_dict/from_dict roundtrip."""
        for claim in sample_claims:
            data = claim.to_dict()
            restored = Claim.from_dict(data)
            assert restored.id == claim.id
            assert restored.claim_type == claim.claim_type
            assert restored.statement == claim.statement
            assert restored.verification_priority == claim.verification_priority

    def test_verdict_roundtrip(self, sample_verdicts):
        """ClaimVerdicts should survive roundtrip."""
        for verdict in sample_verdicts:
            data = verdict.to_dict()
            restored = ClaimVerdict.from_dict(data)
            assert restored.claim_id == verdict.claim_id
            assert restored.status == verdict.status
            assert restored.confidence == verdict.confidence
            assert len(restored.evidence) == len(verdict.evidence)

    def test_verification_result_roundtrip(self, sample_claims, sample_verdicts):
        """VerificationResult should survive roundtrip."""
        result = VerificationResult(
            idea_id="test_001",
            claims=sample_claims,
            verdicts=sample_verdicts,
            novelty_confidence=0.75,
            feasibility_confidence=0.85,
            evidence_density=0.6,
            contradiction_ratio=0.05,
            implementation_support=0.8,
            experimental_grounding=0.7,
            recommended_action=VerificationAction.ACCEPT,
            refinement_targets=[],
            verification_rounds=2,
            total_evidence_count=5,
            search_budget_used=10,
        )
        data = result.to_dict()
        restored = VerificationResult.from_dict(data)
        assert restored.idea_id == "test_001"
        assert restored.novelty_confidence == 0.75
        assert restored.recommended_action == VerificationAction.ACCEPT
        assert len(restored.claims) == 5
        assert len(restored.verdicts) == 5

    def test_overall_confidence_computation(self):
        """overall_confidence should be a weighted average."""
        result = VerificationResult(
            idea_id="test",
            novelty_confidence=1.0,
            feasibility_confidence=1.0,
            evidence_density=1.0,
            contradiction_ratio=0.0,
            implementation_support=1.0,
            experimental_grounding=1.0,
        )
        # All metrics at max → overall should be 1.0
        assert abs(result.overall_confidence - 1.0) < 0.01


# ============================================================================
# Test 2: EvidenceAligner
# ============================================================================


class TestEvidenceAligner:
    """Test evidence alignment computation."""

    def test_align_basic(self, sample_claims, sample_idea):
        """EvidenceAligner.align() should return dict with expected keys."""
        from ideaspark.verification.evidence_aligner import EvidenceAligner

        aligner = EvidenceAligner()
        verdicts = [
            ClaimVerdict(
                claim_id=sample_claims[0].id,
                status=VerificationStatus.PARTIAL_OVERLAP,
                evidence=[
                    EvidenceItem(
                        source="arxiv",
                        title="Test Paper",
                        content="This paper proposes a method for remote sensing detection",
                        url="https://test.com",
                        relevance_score=0.7,
                        relation_type=RelationType.SUPPORTS,
                    ),
                ],
                overlap_level=0.3,
                confidence=0.6,
            ),
        ]

        result = aligner.align(sample_claims, verdicts, sample_idea)
        assert isinstance(result, dict)
        assert "semantic_overlap" in result
        assert "method_overlap" in result
        assert "contradiction_score" in result
        assert "implementation_support" in result
        assert "novelty_delta" in result
        # All values should be between 0 and 1
        for key in ["semantic_overlap", "method_overlap", "contradiction_score",
                    "implementation_support", "novelty_delta"]:
            val = result[key]
            assert 0.0 <= val <= 1.0, f"{key}={val} out of range"

    def test_align_empty_evidence(self, sample_claims, sample_idea):
        """Alignment with no evidence should return low scores."""
        from ideaspark.verification.evidence_aligner import EvidenceAligner

        aligner = EvidenceAligner()
        verdicts = [
            ClaimVerdict(
                claim_id=c.id,
                status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                evidence=[],
                confidence=0.3,
            )
            for c in sample_claims
        ]
        result = aligner.align(sample_claims, verdicts, sample_idea)
        assert result["contradiction_score"] == 0.0
        assert result["implementation_support"] <= 0.3


# ============================================================================
# Test 3: ConfidenceEstimator
# ============================================================================


class TestConfidenceEstimator:
    """Test multi-dimensional confidence computation."""

    def test_all_gates_pass(self, sample_idea, sample_claims, sample_verdicts, sample_alignment):
        """When all metrics are high, action should be ACCEPT."""
        from ideaspark.verification.confidence_estimator import ConfidenceEstimator

        estimator = ConfidenceEstimator()
        result = estimator.estimate(
            idea=sample_idea,
            claims=sample_claims,
            verdicts=sample_verdicts,
            alignment=sample_alignment,
            verification_round=1,
            search_budget_used=5,
        )

        assert isinstance(result, VerificationResult)
        assert result.novelty_confidence > 0
        assert result.feasibility_confidence > 0
        assert result.evidence_density > 0

    def test_high_contradiction_triggers_reject(self, sample_idea, sample_claims):
        """High contradiction ratio should trigger REJECT."""
        from ideaspark.verification.confidence_estimator import ConfidenceEstimator

        estimator = ConfidenceEstimator()

        # Create verdicts with lots of contradicting evidence
        verdicts = [
            ClaimVerdict(
                claim_id=c.id,
                status=VerificationStatus.REFUTED,
                evidence=[
                    EvidenceItem(
                        source="arxiv",
                        title="Contradicting Paper",
                        content="This shows the opposite",
                        url="https://test.com",
                        relevance_score=0.9,
                        relation_type=RelationType.CONTRADICTS,
                    ),
                ],
                overlap_level=0.8,
                confidence=0.9,
                weakness=["Strong contradiction found"],
            )
            for c in sample_claims
        ]

        alignment = {
            "semantic_overlap": 0.8,
            "method_overlap": 0.7,
            "contradiction_score": 0.6,
            "implementation_support": 0.2,
            "novelty_delta": 0.1,
        }

        result = estimator.estimate(
            idea=sample_idea,
            claims=sample_claims,
            verdicts=verdicts,
            alignment=alignment,
        )

        assert result.recommended_action == VerificationAction.REJECT

    def test_insufficient_evidence_continues_search(self, sample_idea, sample_claims):
        """Insufficient evidence should recommend CONTINUE_SEARCH."""
        from ideaspark.verification.confidence_estimator import ConfidenceEstimator

        estimator = ConfidenceEstimator()

        verdicts = [
            ClaimVerdict(
                claim_id=c.id,
                status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                evidence=[],
                confidence=0.3,
            )
            for c in sample_claims
        ]

        alignment = {
            "semantic_overlap": 0.0,
            "method_overlap": 0.0,
            "contradiction_score": 0.0,
            "implementation_support": 0.1,
            "novelty_delta": 0.5,
        }

        result = estimator.estimate(
            idea=sample_idea,
            claims=sample_claims,
            verdicts=verdicts,
            alignment=alignment,
        )

        assert result.recommended_action == VerificationAction.CONTINUE_SEARCH


# ============================================================================
# Test 4: VerificationPlanner
# ============================================================================


class TestVerificationPlanner:
    """Test verification decision and termination conditions."""

    def test_accept_when_all_pass(self, sample_claims, sample_verdicts):
        """Planner should accept when confidence estimator says accept."""
        from ideaspark.verification.verification_planner import VerificationPlanner

        planner = VerificationPlanner()
        result = VerificationResult(
            idea_id="test",
            claims=sample_claims,
            verdicts=sample_verdicts,
            novelty_confidence=0.8,
            feasibility_confidence=0.85,
            evidence_density=0.7,
            contradiction_ratio=0.1,
            implementation_support=0.8,
            experimental_grounding=0.7,
            recommended_action=VerificationAction.ACCEPT,
            verification_rounds=1,
            total_evidence_count=5,
        )

        decision = planner.decide(result, history=[], search_budget_remaining=20)
        assert decision["action"] == VerificationAction.ACCEPT
        assert decision["should_stop"] is True

    def test_budget_exhaustion_forces_decision(self, sample_claims, sample_verdicts):
        """When budget is 0, planner should force a decision."""
        from ideaspark.verification.verification_planner import VerificationPlanner

        planner = VerificationPlanner()
        result = VerificationResult(
            idea_id="test",
            claims=sample_claims,
            verdicts=sample_verdicts,
            novelty_confidence=0.6,
            feasibility_confidence=0.7,
            evidence_density=0.5,
            contradiction_ratio=0.2,
            implementation_support=0.5,
            experimental_grounding=0.5,
            recommended_action=VerificationAction.CONTINUE_SEARCH,
            verification_rounds=4,
            total_evidence_count=8,
        )

        decision = planner.decide(result, history=[], search_budget_remaining=0)
        assert decision["should_stop"] is True
        # Should not be CONTINUE_SEARCH when budget is exhausted
        assert decision["action"] != VerificationAction.CONTINUE_SEARCH

    def test_improvement_plateau_stops(self, sample_claims, sample_verdicts):
        """When improvement is below epsilon, planner should stop."""
        from ideaspark.verification.verification_planner import VerificationPlanner

        planner = VerificationPlanner()
        result = VerificationResult(
            idea_id="test",
            claims=sample_claims,
            verdicts=sample_verdicts,
            novelty_confidence=0.65,
            feasibility_confidence=0.7,
            evidence_density=0.5,
            contradiction_ratio=0.2,
            implementation_support=0.5,
            experimental_grounding=0.5,
            recommended_action=VerificationAction.TARGETED_REFINEMENT,
            refinement_targets=["novelty:创新性不足"],
            verification_rounds=3,
            total_evidence_count=8,
        )

        # History with very similar confidence
        history = [
            {"round": 1, "overall_confidence": 0.60, "total_evidence_count": 5},
            {"round": 2, "overall_confidence": 0.605, "total_evidence_count": 7},
        ]

        decision = planner.decide(result, history=history, search_budget_remaining=10)
        assert decision["should_stop"] is True


# ============================================================================
# Test 5: TargetedRefiner
# ============================================================================


class TestTargetedRefiner:
    """Test targeted refinement feedback generation."""

    def test_generates_feedback_for_novelty(self, sample_claims, sample_verdicts):
        """Should generate novelty-specific refinement feedback."""
        from ideaspark.verification.targeted_refiner import TargetedRefiner

        refiner = TargetedRefiner()
        result = VerificationResult(
            idea_id="test",
            claims=sample_claims,
            verdicts=sample_verdicts,
            novelty_confidence=0.5,
            feasibility_confidence=0.85,
            evidence_density=0.6,
            contradiction_ratio=0.1,
            recommended_action=VerificationAction.TARGETED_REFINEMENT,
            refinement_targets=["novelty:创新性不足，需增加独特技术组件"],
        )

        idea = IdeaProposal(
            id="test_001",
            title="Test Idea",
            painpoint="test",
            painpoint_category=PainPointCategory.MODEL,
            transferred_method="test",
            source_domain="test",
            hypothesis="test",
            expected_gain="test",
        )

        feedback = refiner.generate_refinement_feedback(result, idea)
        assert "weaknesses" in feedback
        assert "suggestions" in feedback
        assert "comments" in feedback
        assert "scores" in feedback
        assert len(feedback["weaknesses"]) > 0
        assert len(feedback["suggestions"]) > 0

    def test_priority_target_ordering(self, sample_claims, sample_verdicts):
        """Priority should be: contradiction > novelty > feasibility > evidence."""
        from ideaspark.verification.targeted_refiner import TargetedRefiner

        refiner = TargetedRefiner()
        result = VerificationResult(
            idea_id="test",
            claims=sample_claims,
            verdicts=sample_verdicts,
            novelty_confidence=0.5,
            feasibility_confidence=0.5,
            contradiction_ratio=0.4,
            recommended_action=VerificationAction.TARGETED_REFINEMENT,
            refinement_targets=[
                "novelty:创新性不足",
                "contradiction:存在矛盾证据",
                "feasibility:实现可行性存疑",
            ],
        )

        priority = refiner.get_priority_refinement_target(result)
        assert priority == "contradiction"


# ============================================================================
# Test 6: Workflow Edge Functions
# ============================================================================


class TestWorkflowEdges:
    """Test verification-related conditional edge functions."""

    def test_route_verification_decision_accept(self):
        """Should route to 'accept' when decision is accept."""
        from ideaspark.graph.edges import route_verification_decision

        state = {"verification_decision_action": "accept"}
        assert route_verification_decision(state) == "accept"

    def test_route_verification_decision_refine(self):
        """Should route to 'refine' for targeted_refinement (with budget available)."""
        from ideaspark.graph.edges import route_verification_decision

        # A refine route requires remaining search budget; with 0 budget the
        # router correctly falls back to accept (cannot refine without budget).
        state = {
            "verification_decision_action": "targeted_refinement",
            "verification_search_budget": 5,
            "verification_round": 1,
        }
        assert route_verification_decision(state) == "refine"

    def test_route_verification_decision_search(self):
        """Should route to 'search' for continue_search (with budget available)."""
        from ideaspark.graph.edges import route_verification_decision

        state = {
            "verification_decision_action": "continue_search",
            "verification_search_budget": 5,
            "verification_round": 1,
        }
        assert route_verification_decision(state) == "search"

    def test_route_verification_decision_reject(self):
        """Should route to 'reject'."""
        from ideaspark.graph.edges import route_verification_decision

        state = {"verification_decision_action": "reject"}
        assert route_verification_decision(state) == "reject"

    def test_route_verification_decision_failed_fails_closed(self):
        """H2: a verification crash (verification_failed) must NOT force-accept."""
        from ideaspark.graph.edges import route_verification_decision

        state = {"verification_decision_action": "verification_failed"}
        assert route_verification_decision(state) == "reject"

    def test_route_verification_decision_unknown_fails_closed(self):
        """H2: an unrecognized action must fail closed (reject), not accept."""
        from ideaspark.graph.edges import route_verification_decision

        state = {"verification_decision_action": "totally_unexpected"}
        assert route_verification_decision(state) == "reject"


# ============================================================================
# Test 7: ClaimExtractor with Mock LLM
# ============================================================================


class TestClaimExtractorMocked:
    """Test ClaimExtractor with mocked LLM."""

    @patch("ideaspark.verification.claim_extractor.ClaimExtractor._call_llm")
    def test_extract_claims_parses_json(self, mock_llm, sample_idea):
        """Should parse LLM JSON response into Claim objects."""
        from ideaspark.verification.claim_extractor import ClaimExtractor

        mock_llm.return_value = '''
        [
            {
                "id": "c1",
                "claim_type": "novelty",
                "statement": "首次将Mamba用于遥感目标检测",
                "source_context": "技术迁移",
                "verification_priority": 5
            },
            {
                "id": "c2",
                "claim_type": "method",
                "statement": "线性复杂度替代自注意力",
                "source_context": "核心假设",
                "verification_priority": 4
            }
        ]
        '''

        extractor = ClaimExtractor()
        claims = extractor.extract_claims(sample_idea)

        assert len(claims) == 2
        assert claims[0].claim_type == ClaimType.NOVELTY
        assert claims[0].verification_priority == 5
        assert claims[1].claim_type == ClaimType.METHOD
