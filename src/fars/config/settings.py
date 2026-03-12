"""Settings configuration for FARS using Pydantic."""

import sys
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
        # Go up from src/fars/config/ to project root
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


class Settings(BaseSettings):
    """Global settings for FARS application."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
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
        default="deepseek-reasoner",
        description="DeepSeek model name"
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
    chroma_collection_name: str = Field(
        default="building_extraction_papers",
        description="ChromaDB collection name"
    )
    
    # Embedding Configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence Transformers model for embeddings"
    )
    
    # Research Configuration
    research_domain: str = Field(
        default="遥感建筑物提取",
        description="Research domain focus"
    )
    max_iterations: int = Field(
        default=10,
        description="Maximum iterations for ideation loop"
    )
    score_threshold: float = Field(
        default=4.0,
        description="Minimum score threshold for accepting ideas"
    )
    
    # Paper Search Configuration
    top_venues: list[str] = Field(
        default=[
            "CVPR",
            "ICCV",
            "ECCV",
            "IEEE Transactions on Geoscience and Remote Sensing",
            "ISPRS Journal of Photogrammetry and Remote Sensing",
            "Remote Sensing of Environment",
            "International Journal of Applied Earth Observation and Geoinformation",
        ],
        description="Top venues to search for papers"
    )
    paper_year_start: int = Field(default=2021, description="Start year for paper search")
    paper_year_end: int = Field(default=2026, description="End year for paper search")
    paper_count: int = Field(default=50, description="Number of papers to fetch")
    
    # Retry Configuration
    max_retries: int = Field(default=3, description="Maximum retries for API calls")
    retry_delay: float = Field(default=1.0, description="Initial retry delay in seconds")
    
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
        # Set default paths based on app root if not specified
        if self.data_dir is None:
            object.__setattr__(self, 'data_dir', get_default_data_dir())
        if self.experiments_dir is None:
            object.__setattr__(self, 'experiments_dir', get_default_experiments_dir())
        if self.log_dir is None:
            object.__setattr__(self, 'log_dir', get_default_log_dir())
        if self.chroma_persist_dir is None:
            object.__setattr__(self, 'chroma_persist_dir', self.data_dir / "vectordb")
    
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
    
    def ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        for directory in [
            self.chroma_persist_dir,
            self.log_dir,
            self.experiments_dir,
            self.papers_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get or create the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_directories()
    return _settings
