"""Unified ApplicationService for IdeaSpark.

Provides a single entry point for CLI and GUI to:
- Run / stream the research workflow
- Save outputs to disk
- Build human-readable summaries

This replaces direct calls to ResearchOrchestrator from CLI
and direct calls to private _save_outputs() from GUI.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from ideaspark.application.dto import RunResult, WorkflowSummary
from ideaspark.application.state_codec import serialize_state
from ideaspark.config.settings import get_settings
from ideaspark.graph.state import ResearchState

logger = logging.getLogger(__name__)


class ApplicationService:
    """Unified application service — single entry for CLI and GUI."""

    def __init__(self):
        self.settings = get_settings()
        self._workflow = None
        self._code_generator = None

        # Initialize agentic search tools
        if self.settings.agent_search_enabled:
            try:
                from ideaspark.tools.search_toolkit import initialize_search_tools
                initialize_search_tools()
                logger.info("Agentic search tools initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize search tools: {e}")

    @property
    def workflow(self):
        """Lazily construct the compiled workflow to avoid cold-start import spikes."""
        if self._workflow is None:
            from ideaspark.graph.workflow import ResearchWorkflow

            self._workflow = ResearchWorkflow()
        return self._workflow

    @property
    def code_generator(self):
        """Lazily construct code generator only when scaffold output is saved."""
        if self._code_generator is None:
            from ideaspark.output.code_scaffold import CodeScaffoldGenerator

            self._code_generator = CodeScaffoldGenerator()
        return self._code_generator

    # ------------------------------------------------------------------
    # Workflow execution
    # ------------------------------------------------------------------

    def run_workflow(
        self,
        domain: str,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
        retrieve_top_k: int = 0,
        output_dir: Optional[Path] = None,
        output_mode: str = "validated_idea",
    ) -> RunResult:
        """Run the complete research workflow synchronously.

        Args:
            domain: Research domain
            max_iterations: Maximum iterations
            score_threshold: Minimum score threshold
            retrieve_top_k: Number of papers to retrieve (0 = use settings default)
            output_dir: Optional output directory
            output_mode: Run depth — "fast_preview" | "validated_idea" | "proposal" | "full"

        Returns:
            RunResult with output paths and summary fields
        """
        final_state = self.workflow.run(
            research_domain=domain,
            max_iterations=max_iterations,
            score_threshold=score_threshold,
            retrieve_top_k=retrieve_top_k,
            output_mode=output_mode,
        )

        # Save outputs
        output_dir = output_dir or self.create_output_dir(final_state)
        save_result = self.save_outputs(final_state, output_dir)

        # Build RunResult
        return self._build_run_result(final_state, save_result)

    def stream_workflow(
        self,
        domain: str,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
        retrieve_top_k: int = 0,
        output_mode: str = "validated_idea",
    ):
        """Stream the workflow execution.

        Yields:
            State updates from each node (same format as ResearchWorkflow.stream)
        """
        yield from self.workflow.stream(
            research_domain=domain,
            max_iterations=max_iterations,
            score_threshold=score_threshold,
            retrieve_top_k=retrieve_top_k,
            output_mode=output_mode,
        )

    def stream_output_workflow(self, seed_state: dict, output_mode: str = "full"):
        """Stream a follow-up, output-only run seeded with an approved idea.

        Re-enters the graph at finalize_idea and generates proposal / experiment
        plan / code scaffold without repeating ideation or verification.

        Args:
            seed_state: Fields carried over from the validated run (final_idea,
                verification_result, retrieved_papers, claim_verdicts,
                code_feasibility, domain_constraints, research_domain, ...).
            output_mode: Run depth (defaults to "full").

        Yields:
            State updates from each output node (same format as stream_workflow).
        """
        yield from self.workflow.stream_output_only(
            seed_state=seed_state,
            output_mode=output_mode,
        )

    # ------------------------------------------------------------------
    # Output saving
    # ------------------------------------------------------------------

    def save_outputs(self, state: ResearchState, output_dir: Path) -> dict:
        """Save all outputs to disk.

        This is the ONLY public method for saving outputs — GUI must use
        this instead of calling orchestrator._save_outputs().

        Args:
            state: Final workflow state
            output_dir: Target directory

        Returns:
            Dict with output_dir and files paths
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        result: dict = {
            "output_dir": str(output_dir),
            "files": {},
        }

        # Save proposal
        proposal = state.get("proposal_markdown", "")
        if proposal:
            path = output_dir / "proposal.md"
            path.write_text(proposal, encoding="utf-8")
            result["files"]["proposal"] = str(path)

        # Save code scaffold
        scaffold = state.get("code_scaffold", "")
        if scaffold:
            path = self.code_generator.save(scaffold, output_dir, "model_scaffold.py")
            result["files"]["scaffold"] = str(path)

        # Save ALL scaffold artifacts (train/eval/requirements/readme) to disk.
        # The graph node packs these into state["experiment_scaffold"]; without
        # this block they would live only in memory and never reach the user.
        self._save_scaffold_artifacts(state, output_dir, result)

        # Save experiment config
        config = state.get("experiment_config", {})
        if config:
            path = output_dir / "config.json"
            path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            result["files"]["config"] = str(path)

        # Save experiment plan (JSON)
        plan = state.get("experiment_plan")
        if plan:
            path = output_dir / "experiment_plan.json"
            plan_data = plan if isinstance(plan, dict) else plan
            path.write_text(json.dumps(plan_data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            result["files"]["experiment_plan"] = str(path)

        # Save experiment plan (Markdown)
        plan_md = state.get("experiment_plan_markdown", "")
        if plan_md:
            path = output_dir / "experiment_plan.md"
            path.write_text(plan_md, encoding="utf-8")
            result["files"]["experiment_plan_md"] = str(path)

        # Save result template
        result_template = state.get("experiment_result_template")
        if result_template:
            path = output_dir / "results_template.json"
            path.write_text(json.dumps(result_template, ensure_ascii=False, indent=2), encoding="utf-8")
            result["files"]["result_template"] = str(path)

        # Save workflow logs
        logs = state.get("logs", [])
        if logs:
            path = output_dir / "workflow_logs.txt"
            path.write_text("\n".join(logs), encoding="utf-8")
            result["files"]["logs"] = str(path)

        # Save full state (for debugging)
        state_path = output_dir / "final_state.json"
        serializable = serialize_state(state)
        state_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
        result["files"]["state"] = str(state_path)

        return result

    def _save_scaffold_artifacts(self, state: ResearchState, output_dir: Path, result: dict) -> None:
        """Write all scaffold artifacts produced by generate_scaffold to disk.

        The graph node stores them under state["experiment_scaffold"] (preferred)
        or state["scaffold_info"]. Each artifact is optional; only present keys
        are written. The model code itself is already saved separately as
        model_scaffold.py, so here we add train.py / eval.py / requirements.txt
        / README. We write into a `scaffold/` subdirectory to keep them grouped.
        """
        scaffold_info = state.get("experiment_scaffold") or state.get("scaffold_info")
        if not isinstance(scaffold_info, dict):
            return

        scaffold_dir = output_dir / "scaffold"
        scaffold_dir.mkdir(parents=True, exist_ok=True)

        # Map state keys -> output filenames. Accept a few key aliases gracefully.
        artifacts = [
            (("code", "model_code"), "model_scaffold.py"),
            (("train_script", "train"), "train.py"),
            (("eval_script", "eval"), "eval.py"),
            (("requirements_txt", "requirements"), "requirements.txt"),
            (("readme", "README", "readme_md"), "README.md"),
        ]

        written = {}
        for keys, filename in artifacts:
            content = None
            for k in keys:
                val = scaffold_info.get(k)
                if isinstance(val, str) and val.strip():
                    content = val
                    break
            if content is None:
                continue
            path = scaffold_dir / filename
            path.write_text(content, encoding="utf-8")
            written[filename] = str(path)

        if written:
            result["files"]["scaffold_artifacts"] = written


    def build_summary(self, state: ResearchState, result: dict) -> WorkflowSummary:
        """Build a human-readable summary from final state.

        Args:
            state: Final workflow state
            result: Result dict from save_outputs()

        Returns:
            WorkflowSummary with key information
        """
        idea = state.get("final_idea")
        verification = state.get("verification_result")

        # Extract idea info
        if idea is None:
            idea_title, idea_id = "N/A", "unknown"
        elif isinstance(idea, dict):
            idea_title = idea.get("title", "N/A")
            idea_id = idea.get("id", "unknown")
        else:
            idea_title = idea.title
            idea_id = idea.id

        summary = WorkflowSummary(
            idea_title=idea_title,
            iterations=state.get("iteration", 0) or state.get("verification_round", 0),
            output_dir=result.get("output_dir", ""),
        )

        # Use verification result for summary
        if verification and isinstance(verification, dict):
            summary.verification_confidence = verification.get("overall_confidence")
            summary.verification_rounds = state.get("verification_round", 0)
            summary.decision = verification.get("final_decision", "")

        return summary

    # ------------------------------------------------------------------
    # Knowledge base management (delegated to existing capabilities)
    # ------------------------------------------------------------------

    def initialize_knowledge_base(self, limit: int = 50, discipline_id: Optional[str] = None) -> int:
        """Initialize the knowledge base with papers."""
        from ideaspark.knowledge.crawler import PaperCrawler

        actual_discipline_id = discipline_id or self.settings.discipline

        crawler = PaperCrawler()
        try:
            return crawler.crawl_and_index(limit=limit, discipline_id=actual_discipline_id)
        finally:
            crawler.close()

    def update_knowledge_from_surveys(self, limit: int = 10) -> dict:
        """Update knowledge base from high-impact survey papers."""
        from ideaspark.knowledge.survey_extractor import SurveyInsightExtractor
        from ideaspark.knowledge.knowledge_updater import KnowledgeUpdater
        from ideaspark.knowledge.insight_validator import InsightValidator
        from ideaspark.llm.base import TaskType, LLMRouter
        from ideaspark.knowledge.crawler import PaperCrawler

        # Step 1: Crawl survey papers
        crawler = PaperCrawler()
        try:
            survey_papers = crawler.crawl_survey_papers(limit=limit)
        finally:
            crawler.close()

        if not survey_papers:
            return {"status": "no_surveys_found", "papers_processed": 0}

        # Filter already-processed
        updater = KnowledgeUpdater()
        processed_ids = updater.get_processed_survey_ids()
        new_surveys = [p for p in survey_papers if p.paper_id not in processed_ids]

        if not new_surveys:
            return {"status": "all_processed", "papers_processed": 0}

        # Step 2-4: Extract, validate, update
        llm = LLMRouter.get_llm(TaskType.REASONING)
        extractor = SurveyInsightExtractor(llm=llm)
        insights = extractor.extract_insights(new_surveys)

        validator = InsightValidator(llm=llm)
        insights = validator.validate_insights(insights)

        report = updater.update_from_insights(insights)
        return report.to_dict()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def create_output_dir(self, state: ResearchState) -> Path:
        """Create output directory for experiment."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        idea = state.get("final_idea")
        if idea is None:
            idea_id = "unknown"
        elif isinstance(idea, dict):
            idea_id = idea.get("id", "unknown")
        else:
            idea_id = idea.id

        output_dir = self.settings.experiments_dir / f"{timestamp}_{idea_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _build_run_result(self, state: ResearchState, save_result: dict) -> RunResult:
        """Build RunResult from state and save result."""
        idea = state.get("final_idea")
        verification = state.get("verification_result")

        if idea is None:
            idea_title, idea_id = "N/A", "unknown"
        elif isinstance(idea, dict):
            idea_title = idea.get("title", "N/A")
            idea_id = idea.get("id", "unknown")
        else:
            idea_title = idea.title
            idea_id = idea.id

        score = None
        decision = ""
        if verification and isinstance(verification, dict):
            score = verification.get("overall_confidence")
            decision = verification.get("final_decision", "")

        return RunResult(
            output_dir=save_result.get("output_dir", ""),
            files=save_result.get("files", {}),
            idea_title=idea_title,
            idea_id=idea_id,
            score=score,
            decision=decision,
            iterations=state.get("iteration", 0) or state.get("verification_round", 0),
        )
