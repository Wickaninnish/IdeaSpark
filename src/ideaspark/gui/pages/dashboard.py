"""Dashboard page for IdeaSpark GUI — feedback & idea-quality overview.

Surfaces the user-feedback signal collected on the results page so the
product's core quality metric (are the generated ideas actually good?) is
visible at a glance, alongside research-memory size.
"""

import logging

from nicegui import ui

logger = logging.getLogger(__name__)


class DashboardPage:
    """Dashboard showing feedback statistics and recent ratings."""

    def __init__(self):
        self._build_ui()

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _load_stats(self) -> dict:
        try:
            from ideaspark.application.feedback_store import FeedbackStore
            store = FeedbackStore()
            return {"stats": store.stats(), "recent": store.recent(limit=20)}
        except Exception as e:
            logger.debug(f"Failed to load feedback stats: {e}")
            return {"stats": {}, "recent": []}

    def _load_memory_stats(self) -> dict:
        try:
            from ideaspark.knowledge.vectorstore import VectorStore
            return VectorStore().get_memory_stats()
        except Exception as e:
            logger.debug(f"Failed to load memory stats: {e}")
            return {}

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        data = self._load_stats()
        stats = data["stats"]
        recent = data["recent"]
        mem_stats = self._load_memory_stats()

        with ui.column().classes("w-full gap-4"):
            # Header
            with ui.card().classes("w-full shadow-md border border-gray-200"):
                with ui.card_section().classes("w-full p-4"):
                    with ui.row().classes("items-center justify-between w-full flex-wrap gap-4"):
                        with ui.column().classes("gap-1"):
                            ui.label("反馈面板").classes("text-xl font-bold")
                            ui.label("查看想法质量反馈，衡量系统产出是否真正有用").classes(
                                "text-sm text-gray-500"
                            )
                        ui.button("刷新", icon="refresh", on_click=lambda: ui.navigate.to("/dashboard")).props("outline")

            # Metric cards
            self._build_metric_cards(stats, mem_stats)

            # Recent feedback
            self._build_recent_section(recent)

    def _build_metric_cards(self, stats: dict, mem_stats: dict):
        total = stats.get("total", 0)
        accepted = stats.get("accepted", 0)
        rejected = stats.get("rejected", 0)
        avg_stars = stats.get("avg_stars")
        rate = stats.get("acceptance_rate")

        cards = [
            ("总反馈数", str(total), "rate_review", "text-indigo-600"),
            ("采纳率", f"{rate*100:.0f}%" if rate is not None else "—", "thumb_up", "text-green-600"),
            ("平均评分", f"{avg_stars}★" if avg_stars else "—", "star", "text-amber-500"),
            ("记忆库条目", str(mem_stats.get("total_memory_entries", "—")), "memory", "text-blue-600"),
        ]

        with ui.row().classes("w-full gap-4 flex-wrap"):
            for title, value, icon, color in cards:
                with ui.card().classes("flex-1 min-w-[160px] shadow-sm border border-gray-200"):
                    with ui.card_section().classes("p-4"):
                        with ui.row().classes("items-center gap-2"):
                            ui.icon(icon).classes(color)
                            ui.label(title).classes("text-sm text-gray-500")
                        ui.label(value).classes(f"text-2xl font-bold {color} mt-1")

        if total > 0:
            # Accept/reject split bar
            with ui.card().classes("w-full shadow-sm border border-gray-200"):
                with ui.card_section().classes("p-4"):
                    ui.label("采纳 vs 拒绝").classes("text-sm font-medium mb-2")
                    with ui.row().classes("w-full items-center gap-2"):
                        ui.label(f"采纳 {accepted}").classes("text-xs text-green-600 w-16")
                        acc_frac = accepted / total if total else 0
                        ui.linear_progress(value=acc_frac, show_value=False).classes("flex-1").props("color=green")
                        ui.label(f"拒绝 {rejected}").classes("text-xs text-red-500 w-16 text-right")

    def _build_recent_section(self, recent: list[dict]):
        with ui.card().classes("w-full shadow-md border border-gray-200"):
            with ui.card_section().classes("w-full p-4"):
                ui.label("最近反馈").classes("text-lg font-bold mb-3")

                if not recent:
                    ui.label("暂无反馈记录。在结果页对想法进行评价后，这里会显示统计。").classes(
                        "text-gray-500 py-4"
                    )
                    return

                for rec in recent:
                    accepted = rec.get("accepted")
                    title = rec.get("idea_title", "未命名想法")
                    stars = rec.get("stars")
                    note = rec.get("note", "")
                    ts = rec.get("timestamp", "")[:19].replace("T", " ")
                    domain = rec.get("domain", "")

                    with ui.card().classes("w-full border border-gray-200 rounded-lg overflow-hidden mb-2"):
                        with ui.card_section().classes("p-3"):
                            with ui.row().classes("items-center gap-2 w-full flex-wrap"):
                                if accepted:
                                    ui.badge("采纳").props("color=green")
                                else:
                                    ui.badge("拒绝").props("color=red")
                                ui.label(title).classes("font-medium flex-1 min-w-0 truncate")
                                if stars:
                                    ui.label(f"{int(stars)}★").classes("text-amber-500 text-sm")
                            meta = []
                            if domain:
                                meta.append(domain)
                            if ts:
                                meta.append(ts)
                            if meta:
                                ui.label(" · ".join(meta)).classes("text-xs text-gray-400 mt-1")
                            if note:
                                ui.label(note).classes("text-sm text-gray-600 mt-1")
