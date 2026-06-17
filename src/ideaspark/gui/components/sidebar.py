"""Sidebar component for IdeaSpark GUI."""

from nicegui import app, ui


def create_sidebar(current_path: str = "/"):
    """Create the navigation sidebar with responsive design."""

    def _nav_classes(path: str) -> str:
        """Return Tailwind classes for a navigation button based on active state."""
        # 使用 nav-btn 类名配合全局 CSS 统一高度与对齐
        base = "nav-btn w-full transition-all duration-200 focus:ring-2 focus:ring-primary focus:ring-opacity-50"
        if current_path == path:
            return f"{base} nav-btn-active bg-blue-100 text-blue-700 font-semibold"
        return f"{base} text-gray-700 hover:bg-gray-100 active:bg-gray-200"

    # 统一的按钮 props：始终 flat，始终左对齐，始终不大写
    nav_props = "flat no-caps align=left"

    with ui.left_drawer(
        top_corner=True,
        bottom_corner=True
    ).classes("bg-gray-50 p-4 border-r border-gray-200").props("aria-label='导航侧边栏'").style("width: 240px"):
        ui.label("导航").classes("text-base font-bold mb-3 text-gray-700 px-2").props("aria-label='导航菜单'")

        with ui.column().classes("gap-1 w-full").props("role='navigation' aria-label='主导航'"):
            ui.button(
                "首页",
                icon="home",
                on_click=lambda: ui.navigate.to("/"),
            ).classes(_nav_classes("/")).props(f"{nav_props} aria-label='首页 - 开始新的研究'").tooltip("开始新的研究")
            ui.button(
                "运行进度",
                icon="play_circle",
                on_click=lambda: ui.navigate.to("/progress"),
            ).classes(_nav_classes("/progress")).props(f"{nav_props} aria-label='运行进度 - 查看工作流执行状态'").tooltip("查看工作流执行状态")
            ui.button(
                "结果查看",
                icon="description",
                on_click=lambda: ui.navigate.to("/results"),
            ).classes(_nav_classes("/results")).props(f"{nav_props} aria-label='结果查看 - 查看研究结果'").tooltip("查看研究结果")
            ui.button(
                "反馈面板",
                icon="insights",
                on_click=lambda: ui.navigate.to("/dashboard"),
            ).classes(_nav_classes("/dashboard")).props(f"{nav_props} aria-label='反馈面板 - 查看想法质量反馈统计'").tooltip("查看想法质量反馈统计")
            ui.button(
                "设置",
                icon="settings",
                on_click=lambda: ui.navigate.to("/settings"),
            ).classes(_nav_classes("/settings")).props(f"{nav_props} aria-label='设置 - 系统设置'").tooltip("系统设置")

        ui.separator().classes("my-4")

        with ui.column().classes("gap-1 w-full").props("role='region' aria-label='快速操作'"):
            ui.label("快速操作").classes("text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1 px-2").props("aria-label='快速操作菜单'")
            ui.button(
                "更新知识库",
                icon="sync",
                on_click=lambda: [
                    app.storage.user.update({"pending_action": "update_knowledge"}),
                    ui.navigate.to("/progress"),
                ],
            ).classes("nav-btn w-full text-gray-700 hover:bg-gray-100 transition-colors focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("flat no-caps align=left aria-label='更新知识库 - 从综述论文更新知识库'").tooltip("从最新综述论文更新知识库")
