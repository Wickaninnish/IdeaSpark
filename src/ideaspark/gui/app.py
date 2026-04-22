"""IdeaSpark GUI Application main entry point using NiceGUI."""

import sys
from pathlib import Path

from nicegui import app, ui

from ideaspark.gui.state import AppState
from ideaspark.gui.design_system import DesignSystem
from ideaspark.gui.components.header import create_header
from ideaspark.gui.components.sidebar import create_sidebar


def setup_app_state() -> AppState:
    """Initialize and return the application state."""
    state = AppState()
    app.storage.user["app_state"] = state
    return state


def create_layout(page_content):
    """Create the main layout with header and sidebar."""
    create_header()
    create_sidebar()
    
    # Main content area with responsive padding
    with ui.column().classes("w-full max-w-6xl mx-auto p-4 sm:p-6 md:p-8").props("aria-label='主内容区域'"):
        page_content()


@ui.page("/")
def home_page():
    """Home page - Research direction input."""
    def content():
        from ideaspark.gui.pages.home import create_home_content
        create_home_content()
    
    create_layout(content)


@ui.page("/progress")
def progress_page():
    """Progress page - Show workflow execution progress."""
    def content():
        from ideaspark.gui.pages.progress import ProgressPage
        ProgressPage()
    
    create_layout(content)


@ui.page("/results")
def results_page():
    """Results page - Show research outputs."""
    def content():
        from ideaspark.gui.pages.results import ResultsPage
        ResultsPage()
    
    create_layout(content)


@ui.page("/settings")
def settings_page():
    """Settings page - Configure API keys and paths."""
    def content():
        from ideaspark.gui.pages.settings import SettingsPage
        SettingsPage()
    
    create_layout(content)


def main():
    """Main entry point for IdeaSpark GUI application."""
    # Ensure data directories exist
    from ideaspark.config.settings import get_settings
    settings = get_settings()
    settings.ensure_directories()
    
    # Try to use native mode, fall back to browser mode
    try:
        import webview  # noqa: F401
        native_mode = True
    except ImportError:
        native_mode = False
    
    # Configure NiceGUI
    ui.run(
        title="IdeaSpark - 遥感深度学习研究助手",
        favicon="🔬",
        port=8080,
        reload=False,
        show=True,
        native=native_mode,
        window_size=(1280, 800) if native_mode else None,
        storage_secret="ideaspark_secret_key_2024",
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
