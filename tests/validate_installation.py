"""Simple validation script for IdeaSpark installation."""

import sys


def check_imports():
    """Check if all required imports work."""
    errors = []
    
    # Core modules
    try:
        from ideaspark.config.settings import get_settings
        print("[OK] Config module")
    except Exception as e:
        errors.append(f"Config: {e}")
    
    try:
        from ideaspark.models import IdeaProposal, ReviewResult
        print("[OK] Models module")
    except Exception as e:
        errors.append(f"Models: {e}")
    
    try:
        from ideaspark.llm.base import BaseLLM, Message
        print("[OK] LLM base module")
    except Exception as e:
        errors.append(f"LLM base: {e}")
    
    try:
        from ideaspark.knowledge.painpoint_dict import PainPointDict
        print("[OK] Pain point dict module")
    except Exception as e:
        errors.append(f"Pain point dict: {e}")
    
    try:
        from ideaspark.tools.tech_transfer import TechTransferLibrary
        print("[OK] Tech transfer module")
    except Exception as e:
        errors.append(f"Tech transfer: {e}")
    
    try:
        from ideaspark.agents.base_agent import BaseAgent
        print("[OK] Base agent module")
    except Exception as e:
        errors.append(f"Base agent: {e}")
    
    try:
        from ideaspark.graph.state import ResearchState, create_initial_state
        print("[OK] Graph state module")
    except Exception as e:
        errors.append(f"Graph state: {e}")
    
    try:
        from ideaspark.output.proposal_gen import ProposalGenerator
        print("[OK] Proposal generator module")
    except Exception as e:
        errors.append(f"Proposal generator: {e}")
    
    return errors


def check_painpoint_dict():
    """Check pain point dictionary initialization."""
    from ideaspark.knowledge.painpoint_dict import PainPointDict
    
    ppd = PainPointDict()
    stats = ppd.get_stats()
    
    print(f"\nPain Point Dictionary:")
    print(f"  Total entries: {stats['total']}")
    print(f"  By category: {stats['by_category']}")
    
    return stats['total'] > 0


def check_tech_transfer():
    """Check tech transfer library."""
    from ideaspark.tools.tech_transfer import TechTransferLibrary
    
    lib = TechTransferLibrary()
    patterns = lib.get_all_patterns()
    domains = lib.get_domains()
    
    print(f"\nTech Transfer Library:")
    print(f"  Total patterns: {len(patterns)}")
    print(f"  Domains: {', '.join(domains)}")
    
    return len(patterns) > 0


def check_initial_state():
    """Check state initialization."""
    from ideaspark.graph.state import create_initial_state
    
    state = create_initial_state(
        research_domain="Test Domain",
        max_iterations=5,
        score_threshold=3.5,
    )
    
    print(f"\nInitial State:")
    print(f"  Domain: {state['research_domain']}")
    print(f"  Max iterations: {state['max_iterations']}")
    print(f"  Score threshold: {state['score_threshold']}")
    
    return state['research_domain'] == "Test Domain"


def main():
    """Run all validation checks."""
    print("=" * 50)
    print("IdeaSpark Installation Validation")
    print("=" * 50)
    print()
    
    # Check imports
    print("Checking imports...")
    errors = check_imports()
    
    if errors:
        print(f"\n[ERROR] Import errors:")
        for err in errors:
            print(f"  - {err}")
        return 1
    
    print("\n[OK] All imports successful!")
    
    # Check components
    print("\n" + "-" * 50)
    print("Checking components...")
    
    try:
        assert check_painpoint_dict(), "Pain point dict check failed"
        print("[OK] Pain point dictionary")
    except Exception as e:
        print(f"[ERROR] Pain point dictionary: {e}")
        return 1
    
    try:
        assert check_tech_transfer(), "Tech transfer check failed"
        print("[OK] Tech transfer library")
    except Exception as e:
        print(f"[ERROR] Tech transfer library: {e}")
        return 1
    
    try:
        assert check_initial_state(), "Initial state check failed"
        print("[OK] Initial state creation")
    except Exception as e:
        print(f"[ERROR] Initial state creation: {e}")
        return 1
    
    print("\n" + "=" * 50)
    print("[SUCCESS] All validation checks passed!")
    print("=" * 50)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
