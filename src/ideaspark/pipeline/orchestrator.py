"""Pipeline orchestrator for IdeaSpark."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from ideaspark.application.state_codec import serialize_state
from ideaspark.config.settings import get_settings
from ideaspark.graph.state import ResearchState
from ideaspark.graph.workflow import ResearchWorkflow
from ideaspark.knowledge.crawler import PaperCrawler
from ideaspark.output.code_scaffold import CodeScaffoldGenerator

logger = logging.getLogger(__name__)
console = Console()


class ResearchOrchestrator:
    """Orchestrator for the complete research pipeline."""
    
    def __init__(self):
        """Initialize the orchestrator."""
        self.settings = get_settings()
        self.workflow = ResearchWorkflow()
        self.code_generator = CodeScaffoldGenerator()
        
        # Initialize agentic search tools (registers tools in ToolRegistry)
        if self.settings.agent_search_enabled:
            try:
                from ideaspark.tools.search_toolkit import initialize_search_tools
                initialize_search_tools()
                logger.info("Agentic search tools initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize search tools: {e}")
    
    def initialize_knowledge_base(self, limit: int = 50, discipline_id: Optional[str] = None) -> int:
        """
        Initialize the knowledge base with papers.
    
        Args:
            limit: Maximum number of papers to fetch
            discipline_id: Discipline ID (defaults to remote_sensing)
                
        Returns:
            Number of papers indexed
        """
        # 获取学科信息用于日志显示
        from ideaspark.config.disciplines import get_discipline
        actual_discipline_id = discipline_id or self.settings.discipline
        discipline = get_discipline(actual_discipline_id)
            
        console.print(f"[bold blue]Initializing knowledge base for '{discipline.name}'...[/bold blue]")
    
        crawler = PaperCrawler()
    
        try:
            indexed = crawler.crawl_and_index(limit=limit, discipline_id=actual_discipline_id)
            console.print(f"[green]Indexed {indexed} papers[/green]")
            return indexed
        finally:
            crawler.close()
    
    def update_knowledge_from_surveys(self, limit: int = 10) -> dict:
        """
        Update knowledge base from high-impact survey papers.
        
        This is the main entry point for survey-driven knowledge base maintenance.
        It crawls survey papers, extracts structured insights via LLM, validates
        them, and incrementally updates the hardcoded knowledge bases.
        
        Args:
            limit: Maximum number of survey papers to process
            
        Returns:
            Update report dict with statistics
        """
        from ideaspark.knowledge.survey_extractor import SurveyInsightExtractor
        from ideaspark.knowledge.knowledge_updater import KnowledgeUpdater
        from ideaspark.knowledge.insight_validator import InsightValidator
        from ideaspark.llm.base import TaskType, LLMRouter
        
        console.print(Panel.fit(
            f"[bold]综述驱动知识库更新[/bold]\n"
            f"最大综述论文数: {limit}",
            title="Knowledge Update",
        ))
        
        # Step 1: Crawl survey papers
        console.print("[bold blue]Step 1: 搜索高引用综述论文...[/bold blue]")
        crawler = PaperCrawler()
        try:
            survey_papers = crawler.crawl_survey_papers(limit=limit)
        finally:
            crawler.close()
        
        if not survey_papers:
            console.print("[yellow]未找到符合条件的综述论文[/yellow]")
            return {"status": "no_surveys_found", "papers_processed": 0}
        
        # Filter out already-processed surveys
        updater = KnowledgeUpdater()
        processed_ids = updater.get_processed_survey_ids()
        new_surveys = [p for p in survey_papers if p.paper_id not in processed_ids]
        
        if not new_surveys:
            console.print("[yellow]所有找到的综述论文均已处理过[/yellow]")
            return {"status": "all_processed", "papers_processed": 0}
        
        console.print(f"[green]找到 {len(new_surveys)} 篇新综述论文[/green]")
        
        # Step 2: Extract structured insights
        console.print("[bold blue]Step 2: 提取结构化领域知识...[/bold blue]")
        llm = LLMRouter.get_llm(TaskType.REASONING)
        extractor = SurveyInsightExtractor(llm=llm)
        insights = extractor.extract_insights(new_surveys)
        
        # Step 3: Validate insights
        console.print("[bold blue]Step 3: 验证提取结果...[/bold blue]")
        validator = InsightValidator(llm=llm)
        insights = validator.validate_insights(insights)
        
        # Step 4: Incremental update
        console.print("[bold blue]Step 4: 增量更新知识库...[/bold blue]")
        report = updater.update_from_insights(insights)
        
        # Print summary
        console.print("\n")
        console.print(Panel.fit(
            f"[bold green]知识库更新完成！[/bold green]\n"
            f"处理综述: {len(new_surveys)} 篇\n"
            f"新增痛点: {report.pain_points.added} | 更新: {report.pain_points.updated}\n"
            f"新增基线: {report.baselines.added} | 更新: {report.baselines.updated}\n"
            f"新增数据集: {report.datasets.added}\n"
            f"新增迁移模式: {report.tech_patterns.added}\n"
            f"整体置信度: {report.overall_confidence:.2f}",
            title="Update Summary",
        ))
        
        return report.to_dict()
    
    def run(
        self,
        domain: str,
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
            f"[bold]IdeaSpark Ideation Agent[/bold]\n"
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
            proposal_path = output_dir / "proposal.md"
            with open(proposal_path, "w", encoding="utf-8") as f:
                f.write(proposal)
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
        
        # Save experiment plan (Markdown)
        plan_markdown = state.get("experiment_plan_markdown", "")
        if plan_markdown:
            plan_md_path = output_dir / "experiment_plan.md"
            with open(plan_md_path, "w", encoding="utf-8") as f:
                f.write(plan_markdown)
            result["files"]["experiment_plan_md"] = str(plan_md_path)
        
        # Save result template
        result_template = state.get("experiment_result_template")
        if result_template:
            template_path = output_dir / "results_template.json"
            with open(template_path, "w", encoding="utf-8") as f:
                json.dump(result_template, f, ensure_ascii=False, indent=2)
            result["files"]["result_template"] = str(template_path)
        
        # Save workflow logs
        logs = state.get("logs", [])
        if logs:
            logs_path = output_dir / "workflow_logs.txt"
            with open(logs_path, "w", encoding="utf-8") as f:
                f.write("\n".join(logs))
            result["files"]["logs"] = str(logs_path)
        
        # Save full state (for debugging)
        state_path = output_dir / "final_state.json"
        serializable_state = serialize_state(state)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(serializable_state, f, ensure_ascii=False, indent=2)
        result["files"]["state"] = str(state_path)
        
        return result
    
    def _print_summary(self, state: ResearchState, result: dict) -> None:
        """Print execution summary."""
        idea = state.get("final_idea")
        verification = state.get("verification_result")
        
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
        
        if verification:
            if isinstance(verification, dict):
                confidence = verification.get("overall_confidence", "N/A")
                decision = verification.get("final_decision", "N/A")
                summary_parts.append(f"[bold]Verification Confidence:[/bold] {confidence}")
                summary_parts.append(f"[bold]Decision:[/bold] {decision}")
            else:
                summary_parts.append(f"[bold]Verification:[/bold] {verification}")
        else:
            summary_parts.append("[bold]Verification:[/bold] N/A")
        
        # Iterations: 优先用 iteration，fallback 到 verification_round
        iteration = state.get("iteration", 0) or state.get("verification_round", 0)
        summary_parts.append(f"[bold]Iterations:[/bold] {iteration}")
        
        summary_parts.append(f"\n[bold]Output Directory:[/bold]\n{result['output_dir']}")
        
        console.print("\n")
        console.print(Panel.fit("\n".join(summary_parts), title="Summary"))
    

