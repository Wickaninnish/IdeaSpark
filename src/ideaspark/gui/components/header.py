"""Header component for IdeaSpark GUI."""

from nicegui import ui


def create_header():
    """Create the application header with responsive design."""
    with ui.header().classes("bg-primary text-white items-center justify-between shadow-md").props("aria-label='应用头部'"):
        with ui.row().classes("items-center gap-4"):
            ui.icon("science", size="md").props("aria-hidden='true'")
            ui.label("IdeaSpark - 遥感深度学习研究助手").classes("text-xl font-bold").props("aria-label='IdeaSpark遥感深度学习研究助手'")
        
        with ui.row().classes("items-center gap-2"):
            ui.button(
                icon="home",
                on_click=lambda: ui.navigate.to("/")
            ).props("flat color=white").classes("focus:ring-2 focus:ring-white focus:ring-opacity-50 transition-all duration-200 hover:bg-white/10").props("aria-label='首页'").tooltip("首页"),
            ui.button(
                icon="settings",
                on_click=lambda: ui.navigate.to("/settings")
            ).props("flat color=white").classes("focus:ring-2 focus:ring-white focus:ring-opacity-50 transition-all duration-200 hover:bg-white/10").props("aria-label='设置'").tooltip("设置")
