"""Settings configuration for IdeaSpark using Pydantic."""

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_app_root() -> Path:
    """
    Get the application root directory.
    
    For packaged exe: returns the directory containing the exe
    For development: returns the project root (containing src/)
    """
    if getattr(sys, 'frozen', False):
        # Running as compiled exe (PyInstaller)
        return Path(sys.executable).parent
    else:
        # Running in development
        # Go up from src/ideaspark/config/ to project root
        config_dir = Path(__file__).parent
        src_dir = config_dir.parent.parent  # src/
        project_root = src_dir.parent  # project root
        return project_root


def get_default_data_dir() -> Path:
    """Get the default data directory based on environment."""
    return get_app_root() / "data"


def get_default_experiments_dir() -> Path:
    """Get the default experiments directory based on environment."""
    return get_app_root() / "experiments"


def get_default_log_dir() -> Path:
    """Get the default log directory based on environment."""
    return get_app_root() / "logs"


def _get_env_file() -> Path:
    """Resolve the .env file path relative to the project root."""
    return get_app_root() / ".env"


class Settings(BaseSettings):
    """Global settings for IdeaSpark application."""
    
    model_config = SettingsConfigDict(
        env_file=str(_get_env_file()),
        env_file_encoding="utf-8",
        extra="ignore",
    )
    
    # DeepSeek API Configuration
    deepseek_api_key: str = Field(default="", description="DeepSeek API Key")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="DeepSeek API Base URL"
    )
    deepseek_model: str = Field(
        default="deepseek-v4-pro",
        description="DeepSeek model name"
    )

    # Multi-LLM Configuration
    # Task-specific model assignments
    reasoning_model: str = Field(
        default="",
        description="Model for reasoning tasks (review, decision, evaluation). Falls back to deepseek_model if empty."
    )
    creative_model: str = Field(
        default="",
        description="Model for creative tasks (ideation, writing). Falls back to deepseek_model if empty."
    )
    coding_model: str = Field(
        default="",
        description="Model for coding tasks (code check, scaffold). Falls back to deepseek_model if empty."
    )
    general_model: str = Field(
        default="",
        description="Model for general tasks (translation, formatting). Falls back to deepseek_model if empty."
    )
    fast_model: str = Field(
        default="deepseek-v4-flash",
        description="Fast model for claim extraction, fast verification, creative tasks. Falls back to deepseek_model if empty."
    )

    # Semantic Scholar API Configuration
    semantic_scholar_api_key: str = Field(
        default="",
        description="Semantic Scholar API Key"
    )
    semantic_scholar_base_url: str = Field(
        default="https://api.semanticscholar.org/graph/v1",
        description="Semantic Scholar API Base URL"
    )
    
    # Tavily API Configuration
    tavily_api_key: str = Field(
        default="",
        description="Tavily API Key for paper search"
    )
    tavily_monthly_quota: int = Field(
        default=1000,
        description="Tavily API monthly call quota"
    )
    
    # GitHub API Configuration
    github_token: str = Field(
        default="",
        description="GitHub API Token (optional, increases rate limit)"
    )
    
    # OpenAlex API Configuration
    openalex_api_key: str = Field(
        default="",
        description="OpenAlex API Key (free at openalex.org/settings/api)"
    )
    openalex_email: str = Field(
        default="",
        description="Email for OpenAlex polite pool (recommended, improves rate limit to 10 req/s)"
    )

    # Papers With Code API Configuration
    pwc_api_url: str = Field(
        default="https://paperswithcode.com/api/v2",
        description="Papers With Code API base URL (v2)"
    )
    
    # arXiv Configuration
    arxiv_max_results: int = Field(
        default=20,
        description="arXiv maximum results per query"
    )
    arxiv_categories: list[str] = Field(
        default=["cs.CV", "cs.AI", "cs.LG"],
        description="arXiv categories to search"
    )
    
    # DuckDuckGo Configuration
    duckduckgo_enabled: bool = Field(
        default=True,
        description="Enable DuckDuckGo free web search"
    )
    duckduckgo_max_results: int = Field(
        default=10,
        description="DuckDuckGo maximum results per query"
    )
    
    # Research Memory Configuration
    memory_auto_ingest: bool = Field(
        default=True,
        description="Enable automatic ingestion of search results, ideas, reviews into memory"
    )
    memory_max_entries: int = Field(
        default=10000,
        description="Maximum memory entries in vector store"
    )
    
    # Retriever Configuration
    retriever_cache_enabled: bool = Field(
        default=True,
        description="Enable retriever-level caching"
    )
    retriever_confidence_threshold: float = Field(
        default=0.5,
        description="Minimum confidence threshold for retriever results"
    )
    
    # Agentic Search Configuration
    agent_search_enabled: bool = Field(
        default=True,
        description="Whether to enable Agent autonomous search (tool calling)"
    )
    agent_max_tool_rounds: int = Field(
        default=5,
        description="Maximum tool call rounds per Agent invocation"
    )
    search_cache_ttl_hours: int = Field(
        default=24,
        description="Search cache TTL in hours"
    )
    
    # Paper Search Provider: "semantic_scholar", "tavily", or "auto"
    paper_search_provider: str = Field(
        default="auto",
        description="Paper search provider (semantic_scholar, tavily, auto)"
    )
    
    # ChromaDB Configuration
    chroma_persist_dir: Optional[Path] = Field(
        default=None,
        description="ChromaDB persistence directory"
    )
    
    @property
    def chroma_collection_name(self) -> str:
        """ChromaDB collection name based on discipline."""
        return f"{self.discipline}_papers"
    
    # Embedding Configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence Transformers model for embeddings"
    )
    
    # Research Configuration
    discipline: str = Field(
        default="remote_sensing",
        description="Research discipline (remote_sensing)"
    )
    research_domain: str = Field(
        default="",
        description="Research domain focus"
    )
    candidate_count: int = Field(
        default=2,
        description="每次痛点迭代生成的候选想法数量 (原默认3，优化为2以减少串行LLM调用)"
    )
    max_iterations: int = Field(
        default=10,
        description="Maximum painpoint iterations; forces accept when reached"
    )
    score_threshold: float = Field(
        default=4.0,
        description="Minimum score (1-5) for accepting ideas; maps to confidence 0.2-1.0"
    )
    
    # Paper Search Configuration
    top_venues: list[str] = Field(
        default=[
            "CVPR",
            "ICCV",
            "ECCV",
            "NeurIPS",
            "ICML",
            "AAAI",
            "IJCAI",
        ],
        description="Top venues to search for papers"
    )
    paper_year_start: int = Field(default=2021, description="Start year for paper search")
    paper_year_end: int = Field(default=0, description="End year for paper search (0 = auto-detect current year)")
    paper_count: int = Field(default=100, description="Number of papers to fetch")
    retrieve_top_k: int = Field(default=40, description="Number of papers to retrieve per painpoint (reranked by composite score, passed to proposal references)")
    retrieve_min_citations: int = Field(
        default=0,
        description="Minimum citation count for retrieved papers (0 = no filter). Set to e.g. 5 to exclude arXiv preprints with zero citations."
    )
    # P1-1: 将魔法数字提升为 settings 字段
    online_candidate_cap: int = Field(
        default=50,
        description="在线检索候选数上限（top_k*3 与此值取较小值）"
    )
    funnel_threat_top_n: int = Field(
        default=10,
        description="funnel_recall 威胁论文 Top-N"
    )
    pdf_enrich_count: int = Field(
        default=5,
        description="PDF 全文增强覆盖的论文数量"
    )
    retrieval_citation_weight: float = Field(
        default=0.4,
        description="Weight of citation count in composite ranking (0-1). 0 = pure similarity, 1 = pure citation. Default 0.4."
    )
    
    # CRAG Retrieval Evaluation Configuration
    crag_enabled: bool = Field(
        default=True,
        description="Whether to enable CRAG retrieval quality evaluation"
    )
    crag_upper_threshold: float = Field(
        default=0.5,
        description="CRAG upper threshold: above this score, retrieval is deemed CORRECT"
    )
    crag_lower_threshold: float = Field(
        default=-0.5,
        description="CRAG lower threshold: below this score, triggers Web search fallback"
    )
    
    # Retry Configuration
    max_retries: int = Field(default=3, description="Maximum retries for API calls")
    retry_delay: float = Field(default=1.0, description="Initial retry delay in seconds")
    
    # Survey-driven Knowledge Update Configuration
    survey_min_citations: int = Field(
        default=50,
        description="Minimum citation count for a paper to be considered a survey"
    )
    survey_max_papers: int = Field(
        default=10,
        description="Maximum number of survey papers to process per update"
    )
    survey_confidence_threshold_painpoint: float = Field(
        default=0.7,
        description="Minimum confidence for auto-merging extracted pain points"
    )
    survey_confidence_threshold_baseline: float = Field(
        default=0.8,
        description="Minimum confidence for auto-merging extracted baselines"
    )
    survey_confidence_threshold_dataset: float = Field(
        default=0.85,
        description="Minimum confidence for auto-merging extracted datasets"
    )
    
    # === Research Verification Runtime Configuration ===
    verification_enabled: bool = Field(
        default=True,
        description="启用验证系统(始终启用，保留配置以兼容旧配置文件)"
    )
    verification_l0_enabled: bool = Field(
        default=True,
        description="启用 Level 0 廉价筛查（embedding overlap, 无 LLM 调用）"
    )
    verification_l0_kill_threshold: float = Field(
        default=0.85,
        description="L0 筛查: overlap > 此值 → reject (想法与已有论文过于相似)"
    )
    verification_l1_enabled: bool = Field(
        default=True,
        description="启用 Level 1 快速验证（v4-flash, top-3 claims）"
    )
    verification_max_rounds: int = Field(
        default=2,
        description="最大验证轮次 (原默认5，优化为2以减少低收益refinement循环)"
    )
    verification_novelty_threshold: float = Field(
        default=0.75,
        description="novelty_confidence 通过阈值"
    )
    verification_contradiction_max: float = Field(
        default=0.3,
        description="contradiction_ratio 最大容忍值"
    )
    verification_feasibility_threshold: float = Field(
        default=0.8,
        description="feasibility_confidence 通过阈值"
    )
    verification_evidence_min: float = Field(
        default=0.5,
        description="evidence_density 最低要求"
    )
    verification_improvement_epsilon: float = Field(
        default=0.02,
        description="Improvement Plateau 阈值"
    )
    verification_search_budget: int = Field(
        default=30,
        description="验证阶段搜索预算"
    )
    ideation_search_budget: int = Field(
        default=20,
        description="构思阶段每个痛点的检索预算（API 调用次数），每次选择新痛点时重置"
    )

    # === Funnel Retrieval Architecture ===
    funnel_enabled: bool = Field(
        default=True,
        description="启用漏斗检索架构（broad recall + multi-view + threat scoring）。"
                    "默认开启：这是最佳检索路径（多视角评分 + embedding 去重）。"
                    "FunnelCoordinator 每个 stage 均 fail-open（try/except 返回部分结果），"
                    "启用不会导致整体 run 崩溃。"
    )
    funnel_query_count: int = Field(
        default=5,
        description="Stage1: 查询视角数量 (3-10)"
    )
    funnel_broad_per_query: int = Field(
        default=20,
        description="Stage2: 每视角最大论文数"
    )
    funnel_broad_max_total: int = Field(
        default=150,
        description="Stage2: 广谱召回总数上限"
    )
    funnel_multi_view_top_n: int = Field(
        default=100,
        description="Stage4: 多视角评分论文数"
    )
    funnel_threat_llm_top_n: int = Field(
        default=20,
        description="Stage5: LLM威胁评分论文数"
    )
    funnel_final_threat_n: int = Field(
        default=5,
        description="Stage6: 最终威胁论文数（送入 R1 深度审计）"
    )
    funnel_stage1_enabled: bool = Field(
        default=True,
        description="Stage1: 多查询扩展"
    )
    funnel_stage2_enabled: bool = Field(
        default=True,
        description="Stage2: 广谱召回"
    )
    funnel_stage5_enabled: bool = Field(
        default=True,
        description="Stage5: LLM威胁评分"
    )

    # === Runtime Governor Configuration ===
    governor_time_budget_minutes: int = Field(
        default=30,
        description="总运行时间预算（分钟），超时则 Governor 强制停止"
    )
    governor_pivot_threshold: float = Field(
        default=0.45,
        description="Governor pivot 阈值：连续 refinement 后置信度低于此值则建议 pivot (原0.3，提高到0.45以更早pivot)"
    )
    governor_plateau_window: int = Field(
        default=1,
        description="Governor plateau 检测窗口：连续 N 轮改善 < epsilon 则停止 (原2，收紧为1)"
    )

    # Timing & Observability Configuration
    timing_trace_enabled: bool = Field(
        default=True,
        description="启用节点级与 agent 级耗时埋点，输出 timing_trace.jsonl"
    )

    # P1-5: 并行验证 worker 数
    verification_parallel_workers: int = Field(
        default=3,
        description="L2 验证并行 worker 数（受 API 供应商 RPM/TPM 限制约束，建议 3-4）"
    )

    # Logging Configuration
    log_level: str = Field(default="INFO", description="Logging level")
    log_dir: Optional[Path] = Field(default=None, description="Log directory")
    
    # Output Configuration
    experiments_dir: Optional[Path] = Field(
        default=None,
        description="Directory for experiment outputs"
    )
    data_dir: Optional[Path] = Field(
        default=None,
        description="Directory for data storage"
    )
    
    def model_post_init(self, __context) -> None:
        """Initialize path defaults after model creation."""
        app_root = get_app_root()

        def _resolve(path: Optional[Path], default: Path) -> Path:
            """Resolve a path: None -> default; relative -> app_root-relative; absolute -> unchanged."""
            if path is None:
                return default
            p = Path(path)
            if not p.is_absolute():
                p = (app_root / p).resolve()
            return p

        # Set default paths based on app root if not specified;
        # resolve any relative path (e.g. from .env like "./data/vectordb") against app_root,
        # so results are independent of the current working directory.
        object.__setattr__(self, 'data_dir', _resolve(self.data_dir, get_default_data_dir()))
        object.__setattr__(self, 'experiments_dir', _resolve(self.experiments_dir, get_default_experiments_dir()))
        object.__setattr__(self, 'log_dir', _resolve(self.log_dir, get_default_log_dir()))
        object.__setattr__(
            self,
            'chroma_persist_dir',
            _resolve(self.chroma_persist_dir, self.data_dir / "vectordb"),
        )
    
    @property
    def effective_paper_year_end(self) -> int:
        """Return paper_year_end, auto-detecting current year if set to 0."""
        return self.paper_year_end if self.paper_year_end > 0 else datetime.now().year

    @property
    def papers_dir(self) -> Path:
        """Directory for paper metadata cache."""
        return self.data_dir / "papers"
    
    @property
    def painpoint_dict_path(self) -> Path:
        """Path to pain point dictionary JSON."""
        return self.data_dir / "painpoint_dict.json"
    
    @property
    def prompts_dir(self) -> Path:
        """Directory for prompt templates."""
        return Path(__file__).parent / "prompts"
    
    @property
    def disciplines_path(self) -> Path:
        """Path to disciplines configuration JSON."""
        return self.data_dir / "disciplines.json"
    
    @property
    def survey_insights_dir(self) -> Path:
        """Directory for survey-driven knowledge update artifacts."""
        return self.data_dir / "survey_insights"
    
    @property
    def dynamic_patterns_path(self) -> Path:
        """Path to dynamic transfer patterns JSON."""
        return self.data_dir / "catalogs" / "dynamic_patterns.json"
    
    def ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        for directory in [
            self.chroma_persist_dir,
            self.log_dir,
            self.experiments_dir,
            self.papers_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def save_to_env(updates: dict) -> None:
        """Save settings updates to .env file.
        
        Args:
            updates: Dictionary of environment variable names to values.
                    Keys should be uppercase env var names (e.g., 'DEEPSEEK_API_KEY').
        """
        env_path = get_app_root() / ".env"
        
        # Read existing content
        existing_lines = []
        if env_path.exists():
            existing_lines = env_path.read_text(encoding="utf-8").splitlines()
        
        # Parse existing key-value pairs
        existing_keys = {}
        for i, line in enumerate(existing_lines):
            line_stripped = line.strip()
            if line_stripped and not line_stripped.startswith("#"):
                if "=" in line_stripped:
                    key = line_stripped.split("=", 1)[0].strip()
                    existing_keys[key] = i
        
        # Update or append new values
        for key, value in updates.items():
            if key in existing_keys:
                # Update existing line
                line_idx = existing_keys[key]
                existing_lines[line_idx] = f"{key}={value}"
            else:
                # Append new line
                existing_lines.append(f"{key}={value}")
                existing_keys[key] = len(existing_lines) - 1
        
        # Write back to file
        env_path.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")
        
        # Refresh global settings instance
        global _settings
        _settings = None


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get or create the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_directories()
    return _settings
