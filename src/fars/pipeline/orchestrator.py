"""Pipeline orchestrator for FARS."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from fars.config.settings import get_settings
from fars.graph.state import ResearchState
from fars.graph.workflow import ResearchWorkflow
from fars.knowledge.crawler import PaperCrawler
from fars.output.code_scaffold import CodeScaffoldGenerator
from fars.output.proposal_gen import ProposalGenerator

logger = logging.getLogger(__name__)
console = Console()


class ResearchOrchestrator:
    """Orchestrator for the complete research pipeline."""
    
    def __init__(self):
        """Initialize the orchestrator."""
        self.settings = get_settings()
        self.workflow = ResearchWorkflow()
        self.proposal_generator = ProposalGenerator()
        self.code_generator = CodeScaffoldGenerator()
    
    def initialize_knowledge_base(self, limit: int = 50) -> int:
        """
        Initialize the knowledge base with papers.
        
        Args:
            limit: Maximum number of papers to fetch
            
        Returns:
            Number of papers indexed
        """
        console.print("[bold blue]Initializing knowledge base...[/bold blue]")
        
        crawler = PaperCrawler()
        
        try:
            indexed = crawler.crawl_and_index(limit=limit)
            console.print(f"[green]Indexed {indexed} papers[/green]")
            return indexed
        finally:
            crawler.close()
    
    def run(
        self,
        domain: str = "遥感建筑物提�?,
        max_iterations: int = 10,
        score_threshold: float = 4.0,
        output_dir: Optional[Path] = None,
    ) -> dict:
        """
        Run the complete research pipeline.
        
        Args:
            domain: Research domain
            max_iterations: Maximum iterations
            score_threshold: Minimum score threshold
            output_dir: Output directory for results
            
        Returns:
            Dict with results and output paths
        """
        console.print(Panel.fit(
            f"[bold]FARS Ideation Agent[/bold]\n"
            f"Domain: {domain}\n"
            f"Max Iterations: {max_iterations}\n"
            f"Score Threshold: {score_threshold}",
            title="Starting Research",
        ))
        
        # Run workflow
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Running ideation workflow...", total=None)
            
            final_state = self.workflow.run(
                research_domain=domain,
                max_iterations=max_iterations,
                score_threshold=score_threshold,
            )
            
            progress.update(task, description="Workflow completed!")
        
        # Save outputs
        output_dir = output_dir or self._create_output_dir(final_state)
        result = self._save_outputs(final_state, output_dir)
        
        # Print summary
        self._print_summary(final_state, result)
        
        return result
    
    def _get_idea_id(self, state: ResearchState) -> str:
        """Extract idea_id from state, handling both object and dict forms."""
        idea = state.get("final_idea")
        if idea is None:
            return "unknown"
        elif isinstance(idea, dict):
            return idea.get("id", "unknown")
        else:
            return idea.id
    
    def _find_existing_output_dir(self, idea_id: str) -> Optional[Path]:
        """Find an existing output directory for the given idea_id."""
        if not self.settings.experiments_dir.exists():
            return None
        # Search for directories ending with the idea_id, return the most recent one
        matches = [
            d for d in self.settings.experiments_dir.iterdir()
            if d.is_dir() and d.name.endswith(f"_{idea_id}")
        ]
        if not matches:
            return None
        # Sort by name (which starts with timestamp) to get the latest
        matches.sort(key=lambda d: d.name, reverse=True)
        return matches[0]
    
    def _create_output_dir(self, state: ResearchState) -> Path:
        """Create output directory for experiment."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        idea_id = self._get_idea_id(state)
        
        output_dir = self.settings.experiments_dir / f"{timestamp}_{idea_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        return output_dir
    
    def _save_outputs(self, state: ResearchState, output_dir: Path) -> dict:
        """Save all outputs to disk."""
        result = {
            "output_dir": str(output_dir),
            "files": {},
        }
        
        # Save proposal
        proposal = state.get("proposal_markdown", "")
        if proposal:
            proposal_path = self.proposal_generator.save(
                proposal, output_dir, "proposal.md"
            )
            result["files"]["proposal"] = str(proposal_path)
        
        # Save code scaffold
        scaffold = state.get("code_scaffold", "")
        if scaffold:
            scaffold_path = self.code_generator.save(
                scaffold, output_dir, "model_scaffold.py"
            )
            result["files"]["scaffold"] = str(scaffold_path)
        
        # Save experiment config
        config = state.get("experiment_config", {})
        if config:
            config_path = output_dir / "config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
            result["files"]["config"] = str(config_path)
        
        # Save experiment plan (JSON)
        plan = state.get("experiment_plan")
        if plan:
            plan_path = output_dir / "experiment_plan.json"
            plan_data = plan if isinstance(plan, dict) else plan
            with open(plan_path, "w", encoding="utf-8") as f:
                json.dump(plan_data, f, ensure_ascii=False, indent=2, default=str)
            result["files"]["experiment_plan"] = str(plan_path)
        
        # Save experiment plan (Markdown) - detailed blueprint for experimenters
        plan_markdown = state.get("experiment_plan_markdown", "")
        if plan_markdown:
            plan_md_path = output_dir / "experiment_plan.md"
            with open(plan_md_path, "w", encoding="utf-8") as f:
                f.write(plan_markdown)
            result["files"]["experiment_plan_md"] = str(plan_md_path)
        
        # Save result template (dynamic template based on experiment plan)
        result_template = state.get("experiment_result_template")
        if result_template:
            template_path = output_dir / "results_template.json"
            with open(template_path, "w", encoding="utf-8") as f:
                json.dump(result_template, f, ensure_ascii=False, indent=2)
            result["files"]["result_template"] = str(template_path)
        
        # Save final paper
        paper_final = state.get("paper_final", "")
        if paper_final:
            paper_path = output_dir / "paper.tex"
            with open(paper_path, "w", encoding="utf-8") as f:
                f.write(paper_final)
            result["files"]["paper"] = str(paper_path)
        
        # Save paper draft (if no final yet)
        paper_draft = state.get("paper_draft", "")
        if paper_draft and not paper_final:
            draft_path = output_dir / "paper_draft.tex"
            with open(draft_path, "w", encoding="utf-8") as f:
                f.write(paper_draft)
            result["files"]["paper_draft"] = str(draft_path)
        
        # Save Chinese paper
        paper_cn = state.get("paper_cn", "")
        if paper_cn:
            cn_path = output_dir / "paper_cn.tex"
            with open(cn_path, "w", encoding="utf-8") as f:
                f.write(paper_cn)
            result["files"]["paper_cn"] = str(cn_path)
        
        # Save workflow logs
        logs = state.get("logs", [])
        if logs:
            logs_path = output_dir / "workflow_logs.txt"
            with open(logs_path, "w", encoding="utf-8") as f:
                f.write("\n".join(logs))
            result["files"]["logs"] = str(logs_path)
        
        # Save full state (for debugging)
        state_path = output_dir / "final_state.json"
        serializable_state = self._serialize_state(state)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(serializable_state, f, ensure_ascii=False, indent=2)
        result["files"]["state"] = str(state_path)
        
        return result
    
    def _serialize_state(self, state: ResearchState) -> dict:
        """Convert state to JSON-serializable dict."""
        result = {}
        
        for key, value in state.items():
            if hasattr(value, "to_dict"):
                result[key] = value.to_dict()
            elif isinstance(value, list):
                result[key] = [
                    item.to_dict() if hasattr(item, "to_dict") else str(item)
                    for item in value
                ]
            elif value is None or isinstance(value, (str, int, float, bool, dict)):
                result[key] = value
            else:
                result[key] = str(value)
        
        return result
    
    def _print_summary(self, state: ResearchState, result: dict) -> None:
        """Print execution summary."""
        idea = state.get("final_idea")
        review = state.get("final_review")
        
        # Handle both object and dict forms
        if idea is None:
            idea_title = "N/A"
        elif isinstance(idea, dict):
            idea_title = idea.get("title", "N/A")
        else:
            idea_title = idea.title
        
        # Build summary parts
        summary_parts = ["[bold green]Research Complete![/bold green]\n"]
        summary_parts.append(f"[bold]Final Idea:[/bold] {idea_title}")
        
        if review:
            if isinstance(review, dict):
                overall = review.get("overall_score", "N/A")
                decision = review.get("decision", "N/A")
                summary_parts.append(f"[bold]Review Score:[/bold] {overall}/5")
                summary_parts.append(f"[bold]Decision:[/bold] {decision}")
            else:
                summary_parts.append(f"[bold]Review Score:[/bold] {review.overall_score:.2f}/5")
                summary_parts.append(f"[bold]Decision:[/bold] {review.decision.value}")
        else:
            summary_parts.append("[bold]Review Score:[/bold] N/A")
        
        summary_parts.append(f"[bold]Iterations:[/bold] {state.get('iteration', 0)}")
        
        # Paper info
        if state.get("paper_final"):
            summary_parts.append(f"[bold]Paper:[/bold] Generated ({len(state['paper_final'])} chars)")
        elif state.get("paper_draft"):
            summary_parts.append(f"[bold]Paper Draft:[/bold] Generated ({len(state['paper_draft'])} chars)")
        
        summary_parts.append(f"\n[bold]Output Directory:[/bold]\n{result['output_dir']}")
        
        console.print("\n")
        console.print(Panel.fit("\n".join(summary_parts), title="Summary"))
    
    def resume_from_state(self, state: dict, output_dir: Optional[Path] = None) -> Optional[dict]:
        """
        Resume workflow from a saved checkpoint state.
        
        This is used after users upload experiment results and want to
        continue the workflow (parsing results -> writing paper).
        
        Args:
            state: Saved state dict from checkpoint
            output_dir: Explicit output directory to use. If None, auto-detect
                        or create a new one.
            
        Returns:
            Dict with results and output paths, or None
        """
        console.print(Panel.fit(
            "[bold]FARS Workflow Resume[/bold]\n"
            f"Results path: {state.get('user_results_path', 'N/A')}\n"
            f"Visualization: {state.get('user_visualization_desc', 'N/A')}",
            title="Resuming",
        ))
        
        # Import needed modules
        from fars.graph.nodes import parse_results, generate_sections, polish_paper, translate_paper
        from fars.graph.state import ResearchState
        
        # Run remaining pipeline steps manually since we're resuming
        # Step 1: Parse results
        console.print("[bold blue]Step 1: Parsing experiment results...[/bold blue]")
        update = parse_results(state)
        state.update(update)
        
        if state.get("error_message"):
            console.print(f"[bold red]Error: {state['error_message']}[/bold red]")
            return None
        
        # Step 2: Generate paper sections (with iteration)
        max_writing_iterations = 2
        for i in range(max_writing_iterations):
            console.print(f"[bold blue]Step 2.{i+1}: Generating paper sections (iteration {i+1})...[/bold blue]")
            update = generate_sections(state)
            state.update(update)
            
            console.print(f"[bold blue]Step 2.{i+1}: Polishing paper...[/bold blue]")
            update = polish_paper(state)
            state.update(update)
            
            if state.get("paper_final"):
                break
        
        # Step 3: Translate paper to Chinese
        if state.get("paper_final") or state.get("paper_draft"):
            console.print("[bold blue]Step 3: Translating paper to Chinese...[/bold blue]")
            update = translate_paper(state)
            state.update(update)
        
        # Save outputs - use explicit output_dir, or find existing, or create new
        if output_dir is None:
            idea_id = self._get_idea_id(state)
            existing_dir = self._find_existing_output_dir(idea_id)
            if existing_dir:
                output_dir = existing_dir
                console.print(f"[bold green]Reusing existing output directory: {existing_dir.name}[/bold green]")
            else:
                output_dir = self._create_output_dir(state)
        result = self._save_outputs(state, output_dir)
        
        self._print_summary(state, result)
        
        return result
