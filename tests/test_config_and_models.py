"""Tests for Config module (Task 2) and Data Models (Task 3).

This file has two faces:

- Under pytest, ``test_data_models`` runs the pure, environment-independent
  data-model round-trips so the file contributes real collected tests.
- Run directly (``python tests/test_config_and_models.py``) it executes the
  original full diagnostic script, including the environment-dependent config
  checks, and exits with the number of failures.

The procedural script must stay under ``if __name__ == "__main__"`` — at import
time it used to call ``sys.exit()``, which aborted pytest collection for the
whole suite.
"""
import sys
import json
import os
import traceback


def test_data_models():
    """Pure data-model round-trips (no environment/config dependency)."""
    from ideaspark.models import (
        IdeaProposal, ReviewResult, PainPointCategory,
        Claim, ClaimType, ClaimVerdict, VerificationStatus, VerificationResult,
        VerificationAction, EvidenceItem, RelationType, MemoryType, ResearchMemoryEntry,
        CodeFeasibility,
    )

    # PainPointCategory
    assert PainPointCategory.DATA.value == 'data'
    assert PainPointCategory.MODEL.value == 'model'
    assert PainPointCategory.TASK.value == 'task'

    # IdeaProposal
    idea = IdeaProposal(
        id='test_001', title='Test Idea', painpoint='test',
        painpoint_category=PainPointCategory.MODEL,
        transferred_method='TestMethod', source_domain='NLP',
        hypothesis='Test hypothesis', expected_gain='+3% mAP',
        key_components=['comp1', 'comp2'],
    )
    idea_dict = idea.to_dict()
    assert idea_dict['id'] == 'test_001'
    assert idea_dict['title'] == 'Test Idea'

    # ReviewResult
    review = ReviewResult(
        idea_id='test_001', novelty_score=4,
        feasibility_score=4, impact_score=3, experiment_score=4,
        comments='Good idea', strengths=['Innovative'], weaknesses=['Limited data'],
        suggestions=['Add ablation'],
    )
    assert review.overall_score > 0, 'overall_score property should work'
    assert review.to_dict()['novelty_score'] == 4

    # Claim roundtrip
    claim = Claim(id='claim_1', claim_type=ClaimType.NOVELTY,
                  statement='First to apply X to Y',
                  source_context='Hypothesis', verification_priority=5)
    assert Claim.from_dict(claim.to_dict()).claim_type == ClaimType.NOVELTY

    # EvidenceItem
    evidence = EvidenceItem(source='semantic_scholar', title='Related Paper',
                            content='Found similar...', url='https://x.com',
                            relevance_score=0.85, relation_type=RelationType.PRIOR_ART)
    assert evidence.to_dict()['relation_type'] == 'prior_art'

    # ClaimVerdict roundtrip
    verdict = ClaimVerdict(claim_id='claim_1', status=VerificationStatus.PARTIAL_OVERLAP,
                           evidence=[evidence], overlap_level=0.4, confidence=0.7,
                           weakness=['Exists similar'], remaining_novelty=['Unique part'])
    restored_v = ClaimVerdict.from_dict(verdict.to_dict())
    assert restored_v.status == VerificationStatus.PARTIAL_OVERLAP
    assert len(restored_v.evidence) == 1

    # VerificationResult roundtrip
    v_result = VerificationResult(
        idea_id='test_001', claims=[claim], verdicts=[verdict],
        novelty_confidence=0.75, feasibility_confidence=0.85,
        evidence_density=0.6, contradiction_ratio=0.1,
        implementation_support=0.8, experimental_grounding=0.7,
        recommended_action=VerificationAction.ACCEPT,
        refinement_targets=[], verification_rounds=2,
        total_evidence_count=5, search_budget_used=10,
    )
    assert VerificationResult.from_dict(v_result.to_dict()).idea_id == 'test_001'
    assert v_result.overall_confidence >= 0

    # Enum values
    assert RelationType.SUPPORTS.value == 'supports'
    assert RelationType.CONTRADICTS.value == 'contradicts'
    assert MemoryType.PAPER.value == 'paper'
    assert MemoryType.IDEA.value == 'idea'
    assert MemoryType.REVIEW.value == 'review'

    # ResearchMemoryEntry
    entry = ResearchMemoryEntry(
        entry_id=ResearchMemoryEntry.generate_id('test_mem'),
        memory_type=MemoryType.IDEA, content='Test content',
        metadata={'title': 'Test'}, source='test',
    )
    assert entry.entry_id.startswith('test_mem_')
    assert entry.to_metadata_dict()['memory_type'] == 'idea'

    # CodeFeasibility
    cf = CodeFeasibility(idea_id='test', is_feasible=True, notes='Good',
                         implementation_sketch='import torch',
                         dependencies=['torch', 'numpy'])
    assert cf.is_feasible is True


def _run_config_checks(results):
    """Environment-dependent config checks (requires a configured .env)."""
    print('=== TASK 2: CONFIG MODULE TESTS ===')
    try:
        from ideaspark.config.settings import get_settings, Settings
        settings = get_settings()
        print('  [OK] get_settings() works')
        results['passed'].append('Config: get_settings')

        assert settings.deepseek_api_key, 'DEEPSEEK_API_KEY not set'
        print('  [OK] DEEPSEEK_API_KEY is configured')
        results['passed'].append('Config: API Key configured')

        assert settings.deepseek_model == 'deepseek-v4-pro'
        print(f'  [OK] deepseek_model = {settings.deepseek_model}')
        results['passed'].append('Config: deepseek_model')

        print(f'  [OK] Verification enabled: {settings.verification_enabled}')
        print(f'  [OK] Agent search enabled: {settings.agent_search_enabled}')
        print(f'  [OK] Max iterations: {settings.max_iterations}')
        print(f'  [OK] Score threshold: {settings.score_threshold}')
        print(f'  [OK] Funnel enabled: {settings.funnel_enabled}')
        print(f'  [OK] Agent max tool rounds: {settings.agent_max_tool_rounds}')
        results['passed'].append('Config: feature flags')

        assert settings.data_dir.exists(), f'data_dir not found: {settings.data_dir}'
        print(f'  [OK] data_dir = {settings.data_dir}')
        assert settings.experiments_dir.exists()
        print(f'  [OK] experiments_dir = {settings.experiments_dir}')
        assert settings.log_dir.exists()
        print(f'  [OK] log_dir = {settings.log_dir}')
        assert settings.chroma_persist_dir.exists()
        print(f'  [OK] chroma_persist_dir = {settings.chroma_persist_dir}')
        results['passed'].append('Config: path resolution')

        settings.ensure_directories()
        print('  [OK] ensure_directories() works')
        results['passed'].append('Config: ensure_directories')

        from ideaspark.config.disciplines import get_discipline
        disc = get_discipline('remote_sensing')
        print(f'  [OK] Discipline: {disc.name} ({disc.id})')
        results['passed'].append('Config: disciplines')
    except Exception as e:
        traceback.print_exc()
        results['failed'].append(f'Config: {e}')
        results['errors'].append({'module': 'Config', 'error': str(e), 'trace': traceback.format_exc()})


def _run_diagnostic_script():
    """Original full diagnostic — env-dependent, run only as a script."""
    os.chdir(r'd:\pythonproject\IdeaSpark')
    sys.path.insert(0, 'src')

    results = {'passed': [], 'failed': [], 'errors': []}

    _run_config_checks(results)

    print()
    print('=== TASK 3: DATA MODEL TESTS ===')
    try:
        test_data_models()
        print('  [OK] All data-model round-trips passed')
        results['passed'].append('Models: all')
    except Exception as e:
        traceback.print_exc()
        results['failed'].append(f'Models: {e}')
        results['errors'].append({'module': 'Models', 'error': str(e), 'trace': traceback.format_exc()})

    print()
    print('=== SUMMARY ===')
    print(f'Passed: {len(results["passed"])}')
    for p in results['passed']:
        print(f'  [PASS] {p}')
    print(f'Failed: {len(results["failed"])}')
    for f in results['failed']:
        print(f'  [FAIL] {f}')

    with open('tests/config_models_test_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    return len(results['failed'])


if __name__ == '__main__':
    sys.exit(_run_diagnostic_script())
