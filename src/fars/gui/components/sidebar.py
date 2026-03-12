"""Sidebar component for FARS GUI."""

from nicegui import ui


class Sidebar:
    """Navigation sidebar component."""
    
    def __init__(self, show_quick_actions: bool = True):
        self.show_quick_actions = show_quick_actions
        self.drawer = None
        self._build()
    
    def _build(self):
        """Build the sidebar UI."""
        with ui.left_drawer().classes("bg-gray-100 p-4") as drawer:
            self.drawer = drawer
            
            # Navigation section
            ui.label("导航").classes("text-lg font-bold mb-4")
            
            with ui.column().classes("gap-2 w-full"):
                self._nav_button("首页", "home", "/")
                self._nav_button("运行进度", "play_circle", "/progress")
                self._nav_button("结果查看", "description", "/results")
                self._nav_button("设置", "settings", "/settings")
            
            if self.show_quick_actions:
                ui.separator().classes("my-4")
                
                # Quick actions section
                ui.label("快速操作").classes("text-sm font-medium text-gray-600 mb-2")
                
                with ui.column().classes("gap-2 w-full"):
                    ui.button(
                        "初始化知识库",
                        icon="cloud_download",
                        on_click=lambda: self._quick_action("init")
                    ).classes("w-full justify-start").props("outline")
                    
                    ui.button(
                        "查看痛点字典",
                        icon="list",
                        on_click=lambda: self._quick_action("painpoints")
                    ).classes("w-full justify-start").props("outline")
            
            # Footer info
            ui.separator().classes("my-4")
            with ui.column().classes("gap-1"):
                ui.label("FARS v0.1.0").classes("text-xs text-gray-400")
                ui.label("IRIS 智能研究创新系统").classes("text-xs text-gray-400")
    
    def _nav_button(self, label: str, icon: str, path: str):
        """Create a navigation button."""
        ui.button(
            label,
            icon=icon,
            on_click=lambda p=path: ui.navigate.to(p)
        ).classes("w-full justify-start")
    
    def _quick_action(self, action: str):
        """Handle quick action button clicks."""
        from nicegui import app
        
        if action == "init":
            app.storage.user["pending_action"] = "init"
            ui.navigate.to("/progress")
        elif action == "painpoints":
            self._show_painpoints_dialog()
    
    def _show_painpoints_dialog(self):
        """Show painpoints dictionary dialog."""
        with ui.dialog() as dialog, ui.card().classes("w-full max-w-2xl"):
            with ui.card_section():
                with ui.row().classes("items-center justify-between"):
                    ui.label("痛点字典").classes("text-lg font-bold")
                    ui.button(icon="close", on_click=dialog.close).props("flat")
            
            with ui.card_section().classes("max-h-96 overflow-auto"):
                try:
                    from fars.knowledge.painpoint_dict import PainPointDict
                    pp_dict = PainPointDict()
                    painpoints = pp_dict.get_all()
                    
                    for pp in painpoints:
                        with ui.row().classes("items-start gap-4 p-2 border-b"):
                            ui.badge(pp.category.value).props("color=blue")
                            with ui.column().classes("flex-grow gap-1"):
                                ui.label(pp.description).classes("font-medium")
                                with ui.row().classes("gap-2"):
                                    ui.label(f"严重度: {pp.severity}").classes("text-xs text-gray-500")
                                    ui.label(f"频率: {pp.frequency}").classes("text-xs text-gray-500")
                except Exception as e:
                    ui.label(f"加载失败: {e}").classes("text-red-500")
        
        dialog.open()
