"""Sidebar component for IdeaSpark GUI."""

from nicegui import app, ui


def create_sidebar():
    """Create the navigation sidebar with responsive design."""
    with ui.left_drawer(
        top_corner=True,
        bottom_corner=True
    ).classes("bg-gray-50 p-4 border-r border-gray-200 w-64").props("aria-label='导航侧边栏'").style("width: 240px"):
        ui.label("导航").classes("text-lg font-bold mb-4").props("aria-label='导航菜单'")
        
        with ui.column().classes("gap-2 w-full").props("role='navigation' aria-label='主导航'"):
            ui.button(
                "首页",
                icon="home",
                on_click=lambda: ui.navigate.to("/")
            ).classes("w-full justify-start hover:bg-gray-100 transition-all duration-200 focus:ring-2 focus:ring-primary focus:ring-opacity-50 active:bg-gray-200").props("aria-label='首页 - 开始新的研究'").tooltip("开始新的研究"),
            ui.button(
                "运行进度",
                icon="play_circle",
                on_click=lambda: ui.navigate.to("/progress")
            ).classes("w-full justify-start hover:bg-gray-100 transition-all duration-200 focus:ring-2 focus:ring-primary focus:ring-opacity-50 active:bg-gray-200").props("aria-label='运行进度 - 查看工作流执行状态'").tooltip("查看工作流执行状态"),
            ui.button(
                "结果查看",
                icon="description",
                on_click=lambda: ui.navigate.to("/results")
            ).classes("w-full justify-start hover:bg-gray-100 transition-all duration-200 focus:ring-2 focus:ring-primary focus:ring-opacity-50 active:bg-gray-200").props("aria-label='结果查看 - 查看研究结果'").tooltip("查看研究结果"),
            ui.button(
                "设置",
                icon="settings",
                on_click=lambda: ui.navigate.to("/settings")
            ).classes("w-full justify-start hover:bg-gray-100 transition-all duration-200 focus:ring-2 focus:ring-primary focus:ring-opacity-50 active:bg-gray-200").props("aria-label='设置 - 系统设置'").tooltip("系统设置")
        
        ui.separator().classes("my-4")
        
        with ui.column().classes("gap-2").props("role='region' aria-label='快速操作'"):
            ui.label("快速操作").classes("text-sm font-medium text-gray-600").props("aria-label='快速操作菜单'")
            ui.button(
                "更新知识库",
                icon="sync",
                on_click=lambda: [
                    app.storage.user.update({"pending_action": "update_knowledge"}),
                    ui.navigate.to("/progress")
                ]
            ).classes("w-full justify-start hover:bg-gray-100 transition-colors focus:ring-2 focus:ring-primary focus:ring-opacity-50").props("outline aria-label='更新知识库 - 从综述论文更新知识库'").tooltip("从最新综述论文更新知识库")
