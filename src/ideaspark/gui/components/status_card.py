"""Status card component for IdeaSpark GUI."""

from typing import Optional

from nicegui import ui


class StatusCard:
    """Status display card component."""
    
    def __init__(
        self,
        title: str,
        value: str = "-",
        subtitle: str = "",
        icon: str = "info",
        color: str = "blue",
    ):
        self.title = title
        self.value = value
        self.subtitle = subtitle
        self.icon = icon
        self.color = color
        
        self._value_label: Optional[ui.label] = None
        self._subtitle_label: Optional[ui.label] = None
        self._build()
    
    def _build(self):
        """Build the status card UI."""
        color_classes = {
            "blue": "bg-blue-50 border-blue-200",
            "green": "bg-green-50 border-green-200",
            "orange": "bg-orange-50 border-orange-200",
            "red": "bg-red-50 border-red-200",
            "gray": "bg-gray-50 border-gray-200",
        }
        
        icon_colors = {
            "blue": "text-blue-500",
            "green": "text-green-500",
            "orange": "text-orange-500",
            "red": "text-red-500",
            "gray": "text-gray-500",
        }
        
        card_class = color_classes.get(self.color, color_classes["blue"])
        icon_class = icon_colors.get(self.color, icon_colors["blue"])
        
        with ui.card().classes(f"p-4 border {card_class}"):
            with ui.row().classes("items-center gap-4"):
                ui.icon(self.icon, size="lg").classes(icon_class)
                
                with ui.column().classes("gap-0"):
                    ui.label(self.title).classes("text-sm text-gray-600")
                    self._value_label = ui.label(self.value).classes("text-xl font-bold")
                    if self.subtitle:
                        self._subtitle_label = ui.label(self.subtitle).classes("text-xs text-gray-500")
    
    def update(self, value: str, subtitle: str = None):
        """Update the status card values."""
        if self._value_label:
            self._value_label.text = value
        if subtitle is not None and self._subtitle_label:
            self._subtitle_label.text = subtitle


class ProgressCard:
    """Progress display card with percentage."""
    
    def __init__(
        self,
        title: str,
        progress: float = 0.0,
        status: str = "等待中",
    ):
        self.title = title
        self.progress = progress
        self.status = status
        
        self._progress_bar: Optional[ui.linear_progress] = None
        self._status_label: Optional[ui.label] = None
        self._build()
    
    def _build(self):
        """Build the progress card UI."""
        with ui.card().classes("p-4 w-full"):
            with ui.column().classes("gap-2 w-full"):
                with ui.row().classes("items-center justify-between w-full"):
                    ui.label(self.title).classes("font-medium")
                    self._status_label = ui.label(self.status).classes("text-sm text-gray-600")
                
                self._progress_bar = ui.linear_progress(
                    value=self.progress / 100.0,
                    show_value=False
                ).classes("w-full")
                
                ui.label(f"{self.progress:.0f}%").classes("text-xs text-gray-500 text-right")
    
    def update(self, progress: float, status: str = None):
        """Update progress and status."""
        self.progress = progress
        if self._progress_bar:
            self._progress_bar.value = progress / 100.0
        if status is not None and self._status_label:
            self.status = status
            self._status_label.text = status


class PhaseCard:
    """Workflow phase indicator card."""
    
    def __init__(
        self,
        phase_name: str,
        phase_number: int,
        icon: str = "circle",
        is_active: bool = False,
        is_complete: bool = False,
    ):
        self.phase_name = phase_name
        self.phase_number = phase_number
        self.icon = icon
        self.is_active = is_active
        self.is_complete = is_complete
        
        self._card = None
        self._icon = None
        self._build()
    
    def _build(self):
        """Build the phase card UI."""
        # Determine styling based on state
        if self.is_complete:
            card_class = "bg-green-100 border-green-500"
            icon_class = "text-green-500"
        elif self.is_active:
            card_class = "bg-blue-100 border-blue-500"
            icon_class = "text-blue-500"
        else:
            card_class = "bg-gray-50 border-gray-200"
            icon_class = "text-gray-400"
        
        with ui.card().classes(f"p-4 text-center border {card_class}") as card:
            self._card = card
            
            with ui.column().classes("items-center gap-2"):
                # Phase number badge
                badge_color = "green" if self.is_complete else "blue" if self.is_active else "grey"
                ui.badge(str(self.phase_number)).props(f"color={badge_color}")
                
                # Icon
                self._icon = ui.icon(
                    "check_circle" if self.is_complete else self.icon,
                    size="lg"
                ).classes(icon_class)
                
                # Phase name
                ui.label(self.phase_name).classes("text-sm font-medium")
    
    def set_active(self):
        """Set this phase as active."""
        self.is_active = True
        self.is_complete = False
        self._update_style()
    
    def set_complete(self):
        """Set this phase as complete."""
        self.is_active = False
        self.is_complete = True
        self._update_style()
    
    def set_pending(self):
        """Set this phase as pending."""
        self.is_active = False
        self.is_complete = False
        self._update_style()
    
    def _update_style(self):
        """Update card styling based on state."""
        if self._card:
            if self.is_complete:
                self._card.classes(remove="bg-blue-100 border-blue-500 bg-gray-50 border-gray-200",
                                   add="bg-green-100 border-green-500")
            elif self.is_active:
                self._card.classes(remove="bg-green-100 border-green-500 bg-gray-50 border-gray-200",
                                   add="bg-blue-100 border-blue-500")
            else:
                self._card.classes(remove="bg-green-100 border-green-500 bg-blue-100 border-blue-500",
                                   add="bg-gray-50 border-gray-200")
