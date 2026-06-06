"""Header component for IdeaSpark GUI."""

from nicegui import ui


def create_header(current_path: str = "/"):
    """Create the application header with responsive design."""
    with ui.header().classes("bg-primary text-white items-center justify-between shadow-md").props("aria-label='应用头部'"):
        with ui.row().classes("items-center gap-3"):
            ui.image("/assets/logo.png").classes("w-8 h-8 rounded").props("aria-hidden='true'")
            ui.label("IdeaSpark - 遥感深度学习研究助手").classes("text-xl font-bold").props("aria-label='IdeaSpark遥感深度学习研究助手'")
        
        with ui.row().classes("items-center gap-2"):
            # 首页按钮
            home_cls = "bg-white/20 rounded" if current_path == "/" else ""
            ui.button(
                icon="home",
                on_click=lambda: ui.navigate.to("/")
            ).props("flat color=white").classes(f"focus:ring-2 focus:ring-white focus:ring-opacity-50 transition-all duration-200 hover:bg-white/10 {home_cls}").props("aria-label='首页'").tooltip("首页"),
            # 设置按钮
            settings_cls = "bg-white/20 rounded" if current_path == "/settings" else ""
            ui.button(
                icon="settings",
                on_click=lambda: ui.navigate.to("/settings")
            ).props("flat color=white").classes(f"focus:ring-2 focus:ring-white focus:ring-opacity-50 transition-all duration-200 hover:bg-white/10 {settings_cls}").props("aria-label='设置'").tooltip("设置")
