"""Settings page component for FARS GUI - API keys and configuration."""

import os
import shutil
from pathlib import Path
from typing import Optional

from nicegui import app, ui

from fars.config.settings import get_settings


class SettingsPage:
    """Settings page component for configuring FARS."""
    
    def __init__(self):
        self._load_current_settings()
        self._build_ui()
    
    def _load_current_settings(self):
        """Load current settings from environment or .env file."""
        settings = get_settings()
        
        # API Keys
        self.deepseek_api_key = settings.deepseek_api_key or ""
        self.tavily_api_key = settings.tavily_api_key or ""
        self.semantic_scholar_api_key = settings.semantic_scholar_api_key or ""
        
        # Paths
        self.data_dir = str(settings.data_dir)
        self.experiments_dir = str(settings.experiments_dir)
        
        # Research defaults
        self.default_domain = settings.research_domain
        self.default_iterations = settings.max_iterations
        self.default_threshold = settings.score_threshold
        
        # Model settings
        self.deepseek_model = settings.deepseek_model
        self.paper_search_provider = settings.paper_search_provider
        
        # Store settings reference
        self.settings = settings
    
    def _build_ui(self):
        """Build the settings page UI."""
        with ui.column().classes("w-full max-w-4xl mx-auto p-6"):
            ui.label("设置").classes("text-xl font-bold mb-4")
            
            # API Keys section
            self._build_api_section()
            
            # Paths section
            self._build_paths_section()
            
            # Research defaults section
            self._build_defaults_section()
            
            # Data management section (NEW)
            self._build_data_management_section()
            
            # Action buttons
            self._build_action_buttons()
    
    def _build_api_section(self):
        """Build API keys configuration section."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                ui.label("API 密钥配置").classes("text-base font-bold mb-3")
                
                # DeepSeek API Key
                self.deepseek_input = ui.input(
                    label="DeepSeek API Key",
                    placeholder="sk-...",
                    password=True,
                    password_toggle_button=True,
                ).classes("w-full mb-3")
                self.deepseek_input.bind_value(self, "deepseek_api_key")
                
                # Tavily API Key
                self.tavily_input = ui.input(
                    label="Tavily API Key",
                    placeholder="tvly-...",
                    password=True,
                    password_toggle_button=True,
                ).classes("w-full mb-3")
                self.tavily_input.bind_value(self, "tavily_api_key")
                
                # Semantic Scholar API Key
                self.scholar_input = ui.input(
                    label="Semantic Scholar API Key (可�?",
                    placeholder="可选，用于提高API限制",
                ).classes("w-full")
                self.scholar_input.bind_value(self, "semantic_scholar_api_key")
    
    def _build_paths_section(self):
        """Build paths configuration section."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                ui.label("存储路径").classes("text-base font-bold mb-3")
                
                ui.label(f"数据目录: {self.data_dir}").classes("text-sm text-gray-600")
                ui.label(f"实验目录: {self.experiments_dir}").classes("text-sm text-gray-600")
    
    def _build_defaults_section(self):
        """Build research defaults section."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                ui.label("研究默认设置").classes("text-base font-bold mb-3")
                
                with ui.row().classes("gap-4 w-full"):
                    # Model selection
                    self.model_select = ui.select(
                        label="DeepSeek 模型",
                        options=["deepseek-reasoner", "deepseek-chat"],
                        value=self.deepseek_model,
                    ).classes("flex-1")
                    
                    # Paper search provider
                    self.provider_select = ui.select(
                        label="论文搜索提供商",
                        options=["auto", "tavily", "semantic_scholar"],
                        value=self.paper_search_provider,
                    ).classes("flex-1")
    
    def _build_data_management_section(self):
        """Build data management section with cleanup options."""
        with ui.card().classes("w-full mb-3"):
            with ui.card_section().classes("w-full p-3"):
                ui.label("数据管理").classes("text-base font-bold mb-3")
                
                # Storage statistics
                self._build_storage_stats()
                
                ui.separator().classes("my-3")
                
                # Cleanup buttons
                self._build_cleanup_buttons()
    
    def _build_storage_stats(self):
        """Build storage statistics display."""
        with ui.column().classes("gap-2 w-full"):
            ui.label("存储空间统计:").classes("text-sm font-medium text-gray-500 mb-2")
            
            # Create labels for each directory
            self.stats_labels = {}
            
            dirs_info = [
                ("papers", "论文缓存", self.settings.papers_dir),
                ("checkpoints", "检查点", self.settings.data_dir / "checkpoints"),
                ("experiments", "实验结果", self.settings.experiments_dir),
                ("logs", "日志", self.settings.log_dir),
                ("vectordb", "向量数据库", self.settings.chroma_persist_dir),
            ]
            
            total_size = 0
            total_count = 0
            
            for key, name, path in dirs_info:
                stats = self._get_directory_stats(path)
                total_size += stats["size"]
                total_count += stats["count"]
                
                size_str = self._format_size(stats["size"])
                self.stats_labels[key] = ui.label(
                    f"{name}: {stats['count']} 文件 ({size_str})"
                ).classes("text-sm text-gray-600")
            
            ui.separator().classes("my-2")
            self.total_label = ui.label(
                f"总计: {total_count} 文件 ({self._format_size(total_size)})"
            ).classes("text-sm font-medium")
    
    def _build_cleanup_buttons(self):
        """Build cleanup action buttons."""
        ui.label("清空选项:").classes("text-sm font-medium text-gray-500 mb-2")
        
        with ui.grid().classes("grid-cols-3 gap-2 w-full"):
            # Row 1
            ui.button(
                "清空论文缓存",
                icon="delete",
                on_click=lambda: self._confirm_and_clean(
                    "论文缓存", 
                    self.settings.papers_dir,
                    "删除后需重新下载论文元数据"
                )
            ).props("outline color=orange size=sm")
            
            ui.button(
                "清空检查点",
                icon="delete",
                on_click=lambda: self._confirm_and_clean(
                    "检查点",
                    self.settings.data_dir / "checkpoints",
                    "删除后无法恢复研究进度"
                )
            ).props("outline color=orange size=sm")
            
            ui.button(
                "清空实验结果",
                icon="delete",
                on_click=lambda: self._confirm_and_clean(
                    "实验结果",
                    self.settings.experiments_dir,
                    "删除后无法恢复生成的论文"
                )
            ).props("outline color=orange size=sm")
            
            # Row 2
            ui.button(
                "清空日志",
                icon="delete",
                on_click=lambda: self._confirm_and_clean(
                    "日志",
                    self.settings.log_dir,
                    "仅删除日志文件，无重大影响"
                )
            ).props("outline color=blue size=sm")
            
            ui.button(
                "清空向量数据库",
                icon="delete_forever",
                on_click=lambda: self._confirm_and_clean(
                    "向量数据库",
                    self.settings.chroma_persist_dir,
                    "删除后需重新构建索引，耗时较长"
                )
            ).props("outline color=red size=sm")
            
            ui.button(
                "一键清空全部",
                icon="delete_sweep",
                on_click=self._clean_all
            ).props("color=red size=sm")
    
    def _build_action_buttons(self):
        """Build action buttons."""
        with ui.row().classes("gap-3 justify-end w-full mt-4"):
            ui.button(
                "保存设置",
                icon="save",
                on_click=self._save_settings
            ).props("color=primary unelevated")
            
            ui.button(
                "重置",
                icon="refresh",
                on_click=self._reset_settings
            ).props("outline")
    
    def _get_directory_stats(self, path: Path) -> dict:
        """Get file count and total size of a directory."""
        file_count = 0
        total_size = 0
        try:
            if path.exists():
                for item in path.rglob("*"):
                    if item.is_file():
                        file_count += 1
                        total_size += item.stat().st_size
        except Exception:
            pass
        return {"count": file_count, "size": total_size}
    
    def _format_size(self, size_bytes: int) -> str:
        """Format file size in human readable format."""
        for unit in ["B", "KB", "MB", "GB"]:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} TB"
    
    def _confirm_and_clean(self, target_name: str, target_path: Path, warning: str):
        """Show confirmation dialog and clean directory."""
        stats = self._get_directory_stats(target_path)
        
        with ui.dialog() as dialog, ui.card().classes("p-4"):
            ui.label(f"确定要清空{target_name}吗？").classes("text-lg font-bold")
            ui.label(f"将删�?{stats['count']} 个文�?({self._format_size(stats['size'])})").classes("text-sm text-gray-600 mt-2")
            ui.label(warning).classes("text-sm text-orange-500 mt-1")
            
            with ui.row().classes("gap-2 justify-end w-full mt-4"):
                ui.button("取消", on_click=dialog.close).props("outline")
                ui.button(
                    "确认清空",
                    on_click=lambda: self._execute_clean(target_path, dialog)
                ).props("color=red unelevated")
        
        dialog.open()
    
    def _execute_clean(self, target_path: Path, dialog):
        """Execute the cleanup operation."""
        try:
            if target_path.exists():
                shutil.rmtree(target_path)
                target_path.mkdir(parents=True, exist_ok=True)
            
            dialog.close()
            ui.notify(f"已清�? {target_path.name}", type="positive")
            self._refresh_stats()
        except Exception as e:
            ui.notify(f"清空失败: {e}", type="negative")
    
    def _clean_all(self):
        """Show confirmation dialog for cleaning all data."""
        with ui.dialog() as dialog, ui.card().classes("p-4"):
            ui.label("确定要清空全部数据吗？").classes("text-lg font-bold text-red-500")
            ui.label("此操作将删除所有论文缓存、检查点、实验结果、日志和向量数据库！").classes("text-sm text-gray-600 mt-2")
            ui.label("此操作不可恢复！").classes("text-sm text-red-500 mt-1")
            
            with ui.row().classes("gap-2 justify-end w-full mt-4"):
                ui.button("取消", on_click=dialog.close).props("outline")
                ui.button(
                    "确认清空全部",
                    on_click=lambda: self._execute_clean_all(dialog)
                ).props("color=red unelevated")
        
        dialog.open()
    
    def _execute_clean_all(self, dialog):
        """Execute clean all operation."""
        paths_to_clean = [
            self.settings.papers_dir,
            self.settings.data_dir / "checkpoints",
            self.settings.experiments_dir,
            self.settings.log_dir,
            self.settings.chroma_persist_dir,
        ]
        
        errors = []
        for path in paths_to_clean:
            try:
                if path.exists():
                    shutil.rmtree(path)
                    path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                errors.append(f"{path.name}: {e}")
        
        dialog.close()
        
        if errors:
            ui.notify(f"部分清空失败: {', '.join(errors)}", type="warning")
        else:
            ui.notify("已清空全部数据", type="positive")
        
        self._refresh_stats()
    
    def _refresh_stats(self):
        """Refresh storage statistics display."""
        dirs_info = [
            ("papers", "论文缓存", self.settings.papers_dir),
            ("checkpoints", "检查点", self.settings.data_dir / "checkpoints"),
            ("experiments", "实验结果", self.settings.experiments_dir),
            ("logs", "日志", self.settings.log_dir),
            ("vectordb", "向量数据库", self.settings.chroma_persist_dir),
        ]
        
        total_size = 0
        total_count = 0
        
        for key, name, path in dirs_info:
            stats = self._get_directory_stats(path)
            total_size += stats["size"]
            total_count += stats["count"]
            
            if key in self.stats_labels:
                size_str = self._format_size(stats["size"])
                self.stats_labels[key].text = f"{name}: {stats['count']} 文件 ({size_str})"
        
        if hasattr(self, "total_label"):
            self.total_label.text = f"总计: {total_count} 文件 ({self._format_size(total_size)})"
    
    def _save_settings(self):
        """Save settings to .env file."""
        try:
            env_path = Path(self.settings.model_config.get("env_file", ".env"))
            
            # Read existing .env
            env_content = {}
            if env_path.exists():
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            key, value = line.split("=", 1)
                            env_content[key.strip()] = value.strip()
            
            # Update with new values
            if self.deepseek_api_key:
                env_content["DEEPSEEK_API_KEY"] = self.deepseek_api_key
            if self.tavily_api_key:
                env_content["TAVILY_API_KEY"] = self.tavily_api_key
            if self.semantic_scholar_api_key:
                env_content["SEMANTIC_SCHOLAR_API_KEY"] = self.semantic_scholar_api_key
            
            env_content["DEEPSEEK_MODEL"] = self.model_select.value
            env_content["PAPER_SEARCH_PROVIDER"] = self.provider_select.value
            
            # Write back
            with open(env_path, "w", encoding="utf-8") as f:
                for key, value in env_content.items():
                    f.write(f"{key}={value}\n")
            
            ui.notify("设置已保存，部分设置需重启应用生效", type="positive")
        except Exception as e:
            ui.notify(f"保存失败: {e}", type="negative")
    
    def _reset_settings(self):
        """Reset settings to defaults."""
        self._load_current_settings()
        ui.notify("设置已重置", type="info")
