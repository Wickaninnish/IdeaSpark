"""Header component for FARS GUI."""

from nicegui import ui


class Header:
    """Application header component with navigation."""
    
    def __init__(self, title: str = "IRIS - 智能研究创新系统"):
        self.title = title
        self._build()
    
    def _build(self):
        """Build the header UI."""
        with ui.header().classes("bg-blue-900 text-white items-center justify-between px-4"):
            # Left section - Logo and title
            with ui.row().classes("items-center gap-4"):
                ui.icon("science", size="md")
                ui.label(self.title).classes("text-xl font-bold")
            
            # Center section - Navigation buttons (hidden on small screens)
            with ui.row().classes("items-center gap-2 hidden md:flex"):
                ui.button(
                    "首页",
                    icon="home",
                    on_click=lambda: ui.navigate.to("/")
                ).props("flat color=white")
                
                ui.button(
                    "运行",
                    icon="play_circle",
                    on_click=lambda: ui.navigate.to("/progress")
                ).props("flat color=white")
                
                ui.button(
                    "结果",
                    icon="description",
                    on_click=lambda: ui.navigate.to("/results")
                ).props("flat color=white")
            
            # Right section - Settings and menu
            with ui.row().classes("items-center gap-2"):
                ui.button(
                    icon="settings",
                    on_click=lambda: ui.navigate.to("/settings")
                ).props("flat color=white round")
                
                # Mobile menu button
                with ui.button(icon="menu").props("flat color=white round").classes("md:hidden"):
                    with ui.menu():
                        ui.menu_item("首页", on_click=lambda: ui.navigate.to("/"))
                        ui.menu_item("运行", on_click=lambda: ui.navigate.to("/progress"))
                        ui.menu_item("结果", on_click=lambda: ui.navigate.to("/results"))
                        ui.menu_item("设置", on_click=lambda: ui.navigate.to("/settings"))
