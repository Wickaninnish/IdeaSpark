"""Research Verification Runtime for IdeaSpark.

This package implements evidence-driven verification that replaces
traditional LLM scoring with structured claim verification.

Core modules:
- claim_extractor: Extract verifiable claims from research proposals
- verification_agent: Adversarial search for refutation evidence
- evidence_aligner: Align evidence against claims
- confidence_estimator: Compute multi-dimensional confidence metrics
- verification_planner: Decide next verification action
- targeted_refiner: Generate targeted refinement instructions
- screening: Level 0 cheap idea screening (embedding overlap)
- fast_verifier: Level 1 quick verification (v4-flash)
- runtime_governor: Global runtime control (time, budget, plateau)
- final_auditor: Level 3 final audit (v4-pro R1 cross-validation)
"""

from ideaspark.verification.claim_extractor import ClaimExtractor
from ideaspark.verification.confidence_estimator import ConfidenceEstimator
from ideaspark.verification.evidence_aligner import EvidenceAligner
from ideaspark.verification.fast_verifier import FastVerifier, FastVerifyResult
from ideaspark.verification.final_auditor import FinalAuditor, AuditResult
from ideaspark.verification.runtime_governor import RuntimeGovernor, GovernorDecision
from ideaspark.verification.screening import IdeaScreener, ScreeningResult
from ideaspark.verification.targeted_refiner import TargetedRefiner
from ideaspark.verification.verification_agent import VerificationAgent
from ideaspark.verification.verification_planner import VerificationPlanner

__all__ = [
    "ClaimExtractor",
    "VerificationAgent",
    "EvidenceAligner",
    "ConfidenceEstimator",
    "VerificationPlanner",
    "TargetedRefiner",
    "IdeaScreener",
    "ScreeningResult",
    "FastVerifier",
    "FastVerifyResult",
    "RuntimeGovernor",
    "GovernorDecision",
    "FinalAuditor",
    "AuditResult",
]
