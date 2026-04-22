"""CLI entry point for IdeaSpark."""

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler

app = typer.Typer(
    name="ideaspark",
    help="IdeaSpark - AI-assisted Remote Sensing Deep Learning Research Assistant",
    add_completion=False,
)
console = Console()


def setup_logging(level: str = "INFO") -> None:
    """Setup logging with rich handler."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


@app.command()
def run(
    domain: str = typer.Option(
        "",
        "--domain", "-d",
        help="Research domain to focus on (required)",
    ),
    max_iterations: int = typer.Option(
        10,
        "--max-iterations", "-n",
        help="Maximum iterations before stopping",
    ),
    score_threshold: float = typer.Option(
        4.0,
        "--score-threshold", "-s",
        help="Minimum score to accept an idea (1-5)",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output directory for results",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level", "-l",
        help="Logging level",
    ),
) -> None:
    """Run the ideation workflow."""
    setup_logging(log_level)
    
    from ideaspark.pipeline.orchestrator import ResearchOrchestrator
    
    orchestrator = ResearchOrchestrator()
    result = orchestrator.run(
        domain=domain,
        max_iterations=max_iterations,
        score_threshold=score_threshold,
        output_dir=output_dir,
    )
    
    console.print(f"\n[bold green]Results saved to: {result['output_dir']}[/bold green]")


@app.command()
def init(
    limit: int = typer.Option(
        50,
        "--limit", "-n",
        help="Maximum number of papers to fetch",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level", "-l",
        help="Logging level",
    ),
) -> None:
    """Initialize knowledge base with papers."""
    setup_logging(log_level)
    
    from ideaspark.pipeline.orchestrator import ResearchOrchestrator
    
    orchestrator = ResearchOrchestrator()
    indexed = orchestrator.initialize_knowledge_base(limit=limit)
    
    console.print(f"\n[bold green]Knowledge base initialized with {indexed} papers[/bold green]")


@app.command(name="update-knowledge")
def update_knowledge(
    limit: int = typer.Option(
        10,
        "--limit", "-n",
        help="Maximum number of survey papers to process",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level", "-l",
        help="Logging level",
    ),
) -> None:
    """Update knowledge base from latest survey papers.
    
    Crawls high-impact survey/review papers, extracts structured knowledge
    (pain points, baselines, datasets, tech trends) via LLM, and incrementally
    updates the hardcoded knowledge bases.
    """
    setup_logging(log_level)
    
    from ideaspark.pipeline.orchestrator import ResearchOrchestrator
    
    orchestrator = ResearchOrchestrator()
    report = orchestrator.update_knowledge_from_surveys(limit=limit)
    
    console.print(f"\n[bold green]Knowledge update complete[/bold green]")
    if report.get("warnings"):
        for w in report["warnings"]:
            console.print(f"[yellow]Warning: {w}[/yellow]")


@app.command()
def status() -> None:
    """Show system status and statistics."""
    from ideaspark.config.settings import get_settings
    from ideaspark.knowledge.painpoint_dict import PainPointDict
    from ideaspark.knowledge.vectorstore import VectorStore
    
    settings = get_settings()
    
    console.print("[bold]IRIS System Status[/bold]\n")
    
    # Settings
    console.print("[bold cyan]Configuration:[/bold cyan]")
    console.print(f"  Research Domain: {settings.research_domain}")
    console.print(f"  DeepSeek Model: {settings.deepseek_model}")
    console.print(f"  Embedding Model: {settings.embedding_model}")
    console.print()
    
    # Vector store stats
    try:
        vector_store = VectorStore()
        stats = vector_store.get_stats()
        console.print("[bold cyan]Vector Store:[/bold cyan]")
        console.print(f"  Collection: {stats['collection_name']}")
        console.print(f"  Documents: {stats['total_documents']}")
    except Exception as e:
        console.print(f"[yellow]Vector store not initialized: {e}[/yellow]")
    console.print()
    
    # Pain point stats
    try:
        painpoint_dict = PainPointDict()
        pp_stats = painpoint_dict.get_stats()
        console.print("[bold cyan]Pain Points:[/bold cyan]")
        console.print(f"  Total: {pp_stats['total']}")
        for cat, count in pp_stats['by_category'].items():
            console.print(f"  - {cat}: {count}")
    except Exception as e:
        console.print(f"[yellow]Pain point dict error: {e}[/yellow]")
    
    # Checkpoint info
    console.print()
    try:
        from ideaspark.pipeline.checkpoint_manager import CheckpointManager
        
        checkpoint_mgr = CheckpointManager()
        checkpoints = checkpoint_mgr.list_checkpoints()
        console.print("[bold cyan]Checkpoints:[/bold cyan]")
        if checkpoints:
            console.print(f"  Total: {len(checkpoints)}")
            latest = checkpoints[0]
            console.print(f"  Latest: {latest['checkpoint_id']} ({latest['timestamp']})")
        else:
            console.print("  No checkpoints found")
    except Exception as e:
        console.print(f"[yellow]Checkpoint info unavailable: {e}[/yellow]")


@app.command()
def list_painpoints() -> None:
    """List all pain points in the dictionary."""
    from ideaspark.knowledge.painpoint_dict import PainPointDict
    
    painpoint_dict = PainPointDict()
    
    console.print("[bold]Pain Points Dictionary[/bold]\n")
    
    for pp in painpoint_dict.get_all():
        console.print(f"[bold cyan]{pp.id}[/bold cyan] [{pp.category.value}] (severity: {pp.severity})")
        console.print(f"  {pp.description}")
        console.print()


@app.command()
def list_patterns() -> None:
    """List all technology transfer patterns."""
    from ideaspark.tools.tech_transfer import TechTransferLibrary
    
    library = TechTransferLibrary()
    
    console.print("[bold]Technology Transfer Patterns[/bold]\n")
    
    for pattern in library.get_all_patterns():
        console.print(f"[bold cyan]{pattern.method_name}[/bold cyan]")
        console.print(f"  Source: {pattern.source_domain}")
        console.print(f"  Description: {pattern.description}")
        console.print(f"  Applicable: {', '.join(pattern.applicable_painpoints)}")
        console.print()


@app.command(name="upload-results")
def upload_results(
    results_path: Path = typer.Argument(
        ...,
        help="Path to the experiment results JSON file",
    ),
    desc: str = typer.Option(
        "",
        "--desc",
        help="Description of visualizations (e.g., 'Fig.1 shows qualitative comparison')",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level", "-l",
        help="Logging level",
    ),
) -> None:
    """Upload experiment results for paper generation."""
    setup_logging(log_level)
    
    from ideaspark.tools.result_parser import ResultParser
    from ideaspark.pipeline.checkpoint_manager import CheckpointManager
    
    # Validate results file
    if not results_path.exists():
        console.print(f"[bold red]Error: File not found: {results_path}[/bold red]")
        raise typer.Exit(1)
    
    parser = ResultParser()
    
    try:
        result = parser.parse_json(results_path)
    except Exception as e:
        console.print(f"[bold red]Error parsing results: {e}[/bold red]")
        raise typer.Exit(1)
    
    console.print("[bold green]Results parsed successfully![/bold green]")
    console.print(f"  Plan ID: {result.plan_id}")
    console.print(f"  Methods: {list(result.metrics.keys())}")
    console.print(f"  Successful: {result.is_successful}")
    console.print(f"  Best Epoch: {result.best_epoch}")
    
    if result.metrics:
        console.print("\n[bold cyan]Comparison Experiments:[/bold cyan]")
        for method, metrics in result.metrics.items():
            metric_str = ", ".join(f"{k}={v}" for k, v in metrics.items())
            console.print(f"  {method}: {metric_str}")
    
    if result.ablation_results:
        console.print("\n[bold cyan]Ablation Experiments:[/bold cyan]")
        for ablation_name, metrics in result.ablation_results.items():
            metric_str = ", ".join(f"{k}={v}" for k, v in metrics.items())
            console.print(f"  {ablation_name}: {metric_str}")
    
    # Update checkpoint with results info
    checkpoint_mgr = CheckpointManager()
    latest_state = checkpoint_mgr.get_latest()
    
    if latest_state:
        latest_state["user_results_path"] = str(results_path.resolve())
        latest_state["user_visualization_desc"] = desc
        latest_state["user_experiment_completed"] = True
        
        checkpoint_id = f"results_{result.result_id}"
        checkpoint_mgr.save(latest_state, checkpoint_id)
        console.print(f"\n[bold green]Checkpoint updated: {checkpoint_id}[/bold green]")
    else:
        console.print("\n[yellow]Warning: No existing checkpoint found. Results saved but no state updated.[/yellow]")
    
    console.print("\n[bold]Run 'iris resume' to continue the workflow.[/bold]")


@app.command()
def resume(
    workdir: Optional[str] = typer.Argument(
        None,
        help="Experiment directory name to resume (e.g. 20260226_161547_idea_56b331e2). "
             "If omitted, uses the latest checkpoint.",
    ),
    checkpoint_id: Optional[str] = typer.Option(
        None,
        "--checkpoint", "-c",
        help="Specific checkpoint ID to resume from (default: auto-detect)",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level", "-l",
        help="Logging level",
    ),
) -> None:
    """Resume workflow from a checkpoint after uploading experiment results.
    
    Optionally specify an experiment directory name to resume a specific project,
    e.g.: ideaspark resume 20260226_161547_idea_56b331e2
    """
    setup_logging(log_level)
    
    from ideaspark.config.settings import get_settings
    from ideaspark.pipeline.checkpoint_manager import CheckpointManager
    from ideaspark.pipeline.orchestrator import ResearchOrchestrator
    
    settings = get_settings()
    checkpoint_mgr = CheckpointManager()
    output_dir = None
    
    if workdir:
        # Resolve the experiment output directory
        candidate = settings.experiments_dir / workdir
        if not candidate.is_dir():
            console.print(f"[bold red]Experiment directory not found: {candidate}[/bold red]")
            console.print(f"\nAvailable directories in {settings.experiments_dir}:")
            if settings.experiments_dir.exists():
                for d in sorted(settings.experiments_dir.iterdir()):
                    if d.is_dir():
                        console.print(f"  {d.name}")
            raise typer.Exit(1)
        output_dir = candidate
        
        # Extract idea_id from directory name (format: YYYYMMDD_HHMMSS_<idea_id>)
        parts = workdir.split("_", 2)  # split into [date, time, idea_id]
        idea_id = parts[2] if len(parts) >= 3 else None
        
        if not checkpoint_id and idea_id:
            # Auto-find a checkpoint whose final_idea.id matches the idea_id
            state = _find_checkpoint_by_idea(checkpoint_mgr, idea_id)
            if not state:
                console.print(f"[bold red]No checkpoint found matching idea '{idea_id}'.[/bold red]")
                console.print("Try specifying a checkpoint ID with --checkpoint.")
                raise typer.Exit(1)
        elif checkpoint_id:
            try:
                state = checkpoint_mgr.load(checkpoint_id)
            except FileNotFoundError:
                console.print(f"[bold red]Checkpoint not found: {checkpoint_id}[/bold red]")
                raise typer.Exit(1)
        else:
            state = checkpoint_mgr.get_latest()
            if not state:
                console.print("[bold red]No checkpoints found. Run 'ideaspark run' first.[/bold red]")
                raise typer.Exit(1)
    elif checkpoint_id:
        try:
            state = checkpoint_mgr.load(checkpoint_id)
        except FileNotFoundError:
            console.print(f"[bold red]Checkpoint not found: {checkpoint_id}[/bold red]")
            raise typer.Exit(1)
    else:
        state = checkpoint_mgr.get_latest()
        if not state:
            console.print("[bold red]No checkpoints found. Run 'ideaspark run' first.[/bold red]")
            raise typer.Exit(1)
    
    # Check if user has uploaded results
    if not state.get("user_experiment_completed"):
        console.print("[bold yellow]Warning: No experiment results uploaded yet.[/bold yellow]")
        console.print("Run 'ideaspark upload-results <path>' first.")
        raise typer.Exit(1)
    
    console.print("[bold blue]Resuming workflow from checkpoint...[/bold blue]")
    if output_dir:
        console.print(f"  Output directory: {output_dir.name}")
    console.print(f"  Results path: {state.get('user_results_path', 'N/A')}")
    
    # Resume the orchestrator
    orchestrator = ResearchOrchestrator()
    result = orchestrator.resume_from_state(state, output_dir=output_dir)
    
    if result:
        console.print(f"\n[bold green]Workflow completed! Results saved to: {result.get('output_dir', 'N/A')}[/bold green]")
    else:
        console.print("\n[bold green]Workflow resumed.[/bold green]")


def _find_checkpoint_by_idea(checkpoint_mgr, idea_id: str) -> Optional[dict]:
    """Find the best checkpoint whose final_idea.id matches the given idea_id.
    
    Checkpoints are already sorted by mtime (newest first), and we prefer
    one that has user_experiment_completed=True.
    """
    checkpoints = checkpoint_mgr.list_checkpoints()
    fallback = None
    for cp in checkpoints:
        try:
            state = checkpoint_mgr.load(cp["checkpoint_id"])
            final_idea = state.get("final_idea")
            if final_idea is None:
                continue
            cp_idea_id = final_idea.get("id") if isinstance(final_idea, dict) else getattr(final_idea, "id", None)
            if cp_idea_id == idea_id:
                if state.get("user_experiment_completed"):
                    return state
                if fallback is None:
                    fallback = state
        except Exception:
            continue
    return fallback


@app.command(name="generate-template")
def generate_template(
    output: Path = typer.Option(
        Path("./results_template.json"),
        "--output", "-o",
        help="Output path for the results template",
    ),
) -> None:
    """Generate a template JSON file for experiment results.
    
    If an experiment plan exists (from a previous 'ideaspark run'), the template
    will be dynamically generated based on the plan's baselines and metrics.
    Otherwise, a default static template is generated.
    """
    from ideaspark.tools.result_parser import ResultParser
    from ideaspark.pipeline.checkpoint_manager import CheckpointManager
    from ideaspark.models import ExperimentPlan
    
    parser = ResultParser()
    plan = None
    
    # Try to load experiment plan from latest checkpoint
    try:
        checkpoint_mgr = CheckpointManager()
        state = checkpoint_mgr.get_latest()
        
        if state and state.get("experiment_plan"):
            plan_dict = state["experiment_plan"]
            # Reconstruct ExperimentPlan from dict
            plan = ExperimentPlan(
                plan_id=plan_dict.get("plan_id", "unknown"),
                idea_id=plan_dict.get("idea_id", "unknown"),
                objective=plan_dict.get("objective", ""),
                datasets=plan_dict.get("datasets", []),
                proposed_method=plan_dict.get("proposed_method", ""),
                baselines=plan_dict.get("baselines", []),
                metrics=plan_dict.get("metrics", []),
                implementation_steps=plan_dict.get("implementation_steps", []),
                expected_results=plan_dict.get("expected_results", ""),
                training_config=plan_dict.get("training_config", {}),
                augmentation_strategy=plan_dict.get("augmentation_strategy", []),
                code_logic_steps=plan_dict.get("code_logic_steps", []),
                ablation_studies=plan_dict.get("ablation_studies", []),
                markdown_plan=plan_dict.get("markdown_plan", ""),
            )
            console.print(f"[cyan]Found experiment plan: {plan.plan_id}[/cyan]")
            console.print(f"[cyan]  Baselines: {plan.baselines}[/cyan]")
            metrics_names = [m.get('name') if isinstance(m, dict) else m for m in plan.metrics]
            console.print(f"[cyan]  Metrics: {metrics_names}[/cyan]")
            if plan.ablation_studies:
                ablation_names = [a.get('name') if isinstance(a, dict) else a for a in plan.ablation_studies]
                console.print(f"[cyan]  Ablation studies: {ablation_names}[/cyan]")
    except Exception as e:
        console.print(f"[yellow]Note: Could not load experiment plan ({e}). Using default template.[/yellow]")
    
    template_path = parser.generate_template(output, plan=plan)
    
    console.print(f"\n[bold green]Template generated: {template_path}[/bold green]")
    if plan:
        console.print("Template customized based on your experiment plan.")
    else:
        console.print("Using default template. Run 'ideaspark run' first for a customized template.")
    console.print("Fill in your experiment results and run 'ideaspark upload-results <path>'")


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
