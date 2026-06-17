"""CLI entry point for IdeaSpark."""

import logging
from pathlib import Path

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
    output_dir: Path | None = typer.Option(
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
    
    from ideaspark.application.service import ApplicationService

    service = ApplicationService()
    result = service.run_workflow(
        domain=domain,
        max_iterations=max_iterations,
        score_threshold=score_threshold,
        output_dir=output_dir,
    )

    console.print(f"\n[bold green]Results saved to: {result.output_dir}[/bold green]")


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
    
    from ideaspark.application.service import ApplicationService

    service = ApplicationService()
    indexed = service.initialize_knowledge_base(limit=limit)
    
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
    
    from ideaspark.application.service import ApplicationService

    service = ApplicationService()
    report = service.update_knowledge_from_surveys(limit=limit)
    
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
    
    # Task model mapping
    console.print("[bold cyan]Task Model Mapping:[/bold cyan]")
    task_map = {
        "creative": settings.creative_model or settings.deepseek_model,
        "reasoning": settings.reasoning_model or settings.deepseek_model,
        "coding": settings.coding_model or settings.deepseek_model,
        "general": settings.general_model or settings.deepseek_model,
        "fast": settings.fast_model or settings.deepseek_model,
    }
    for task, model in task_map.items():
        fallback = " (fallback to main)" if task != "fast" and not getattr(settings, f"{task}_model", "") else ""
        console.print(f"  {task} -> {model}{fallback}")
    if not settings.fast_model:
        console.print("[bold orange1]  WARNING: fast_model not configured! Claim extraction and fast verification are using the main model, which significantly increases latency.[/bold orange1]")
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



def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
