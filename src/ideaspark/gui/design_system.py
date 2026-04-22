"""IdeaSpark Design System - Defines visual styles and design tokens."""

from typing import Dict, Tuple, List


class DesignSystem:
    """Design system for IdeaSpark GUI application."""
    
    # Color system
    COLORS = {
        # Primary colors
        "primary": "#1e40af",  # Deep blue - professional, trustworthy
        "primary-light": "#3b82f6",  # Lighter blue for hover states
        "primary-dark": "#1e3a8a",  # Darker blue for active states
        
        # Secondary colors
        "secondary": "#059669",  # Green - success, progress
        "secondary-light": "#10b981",  # Lighter green
        "secondary-dark": "#047857",  # Darker green
        
        # Accent colors
        "accent": "#7c3aed",  # Purple - innovation, creativity
        "accent-light": "#8b5cf6",  # Lighter purple
        "accent-dark": "#6d28d9",  # Darker purple
        
        # Status colors
        "success": "#10b981",  # Success messages
        "warning": "#f59e0b",  # Warnings
        "error": "#ef4444",  # Errors
        "info": "#3b82f6",  # Informational messages
        
        # Neutral colors
        "white": "#ffffff",
        "gray-50": "#f9fafb",
        "gray-100": "#f3f4f6",
        "gray-200": "#e5e7eb",
        "gray-300": "#d1d5db",
        "gray-400": "#9ca3af",
        "gray-500": "#6b7280",
        "gray-600": "#4b5563",
        "gray-700": "#374151",
        "gray-800": "#1f2937",
        "gray-900": "#111827",
        "black": "#000000",
    }
    
    # Font system
    FONTS = {
        "family": "'Inter', 'Roboto', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "sizes": {
            "xs": "0.75rem",  # 12px
            "sm": "0.875rem",  # 14px
            "base": "1rem",  # 16px
            "lg": "1.125rem",  # 18px
            "xl": "1.25rem",  # 20px
            "2xl": "1.5rem",  # 24px
            "3xl": "1.875rem",  # 30px
            "4xl": "2.25rem",  # 36px
        },
        "weights": {
            "normal": "400",
            "medium": "500",
            "semibold": "600",
            "bold": "700",
        },
    }
    
    # Spacing system
    SPACING = {
        "xs": "0.25rem",  # 4px
        "sm": "0.5rem",  # 8px
        "md": "1rem",  # 16px
        "lg": "1.5rem",  # 24px
        "xl": "2rem",  # 32px
        "2xl": "3rem",  # 48px
        "3xl": "4rem",  # 64px
    }
    
    # Border radius
    BORDER_RADIUS = {
        "sm": "0.125rem",  # 2px
        "md": "0.375rem",  # 6px
        "lg": "0.5rem",  # 8px
        "xl": "0.75rem",  # 12px
        "full": "9999px",
    }
    
    # Shadows
    SHADOWS = {
        "sm": "0 1px 2px 0 rgba(0, 0, 0, 0.05)",
        "md": "0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06)",
        "lg": "0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05)",
        "xl": "0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04)",
    }
    
    # Transitions
    TRANSITIONS = {
        "fast": "150ms ease-in-out",
        "normal": "200ms ease-in-out",
        "slow": "300ms ease-in-out",
    }
    
    # Breakpoints for responsive design
    BREAKPOINTS = {
        "sm": "640px",
        "md": "768px",
        "lg": "1024px",
        "xl": "1280px",
        "2xl": "1536px",
    }
    
    # Component styles
    COMPONENTS = {
        "button": {
            "default": {
                "base": "px-4 py-2 rounded-md font-medium transition-colors",
                "primary": "bg-primary text-white hover:bg-primary-light",
                "secondary": "bg-secondary text-white hover:bg-secondary-light",
                "outline": "border border-gray-300 text-gray-700 hover:bg-gray-50",
                "danger": "bg-error text-white hover:bg-error/90",
                "warning": "bg-warning text-white hover:bg-warning/90",
            },
            "sizes": {
                "sm": "text-sm px-3 py-1",
                "md": "text-base px-4 py-2",
                "lg": "text-lg px-6 py-3",
            },
        },
        "card": {
            "base": "bg-white rounded-lg shadow-md border border-gray-200",
            "header": "p-4 border-b border-gray-200",
            "body": "p-4",
            "footer": "p-4 border-t border-gray-200",
        },
        "input": {
            "base": "w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-primary focus:border-transparent",
            "error": "border-error focus:ring-error",
            "disabled": "bg-gray-50 cursor-not-allowed",
        },
        "badge": {
            "base": "px-2 py-0.5 text-xs font-medium rounded-full",
            "primary": "bg-primary/10 text-primary",
            "secondary": "bg-secondary/10 text-secondary",
            "success": "bg-success/10 text-success",
            "warning": "bg-warning/10 text-warning",
            "error": "bg-error/10 text-error",
        },
    }
    
    # Layout styles
    LAYOUT = {
        "container": "max-w-7xl mx-auto px-4 sm:px-6 lg:px-8",
        "header": "bg-primary text-white shadow-md",
        "sidebar": "w-64 bg-gray-50 border-r border-gray-200",
        "main": "flex-1 p-6",
    }
    
    @classmethod
    def get_color(cls, color_name: str) -> str:
        """Get a color value by name."""
        return cls.COLORS.get(color_name, cls.COLORS["gray-500"])
    
    @classmethod
    def get_font_size(cls, size_name: str) -> str:
        """Get a font size by name."""
        return cls.FONTS["sizes"].get(size_name, cls.FONTS["sizes"]["base"])
    
    @classmethod
    def get_spacing(cls, space_name: str) -> str:
        """Get a spacing value by name."""
        return cls.SPACING.get(space_name, cls.SPACING["md"])
    
    @classmethod
    def get_border_radius(cls, radius_name: str) -> str:
        """Get a border radius value by name."""
        return cls.BORDER_RADIUS.get(radius_name, cls.BORDER_RADIUS["md"])
    
    @classmethod
    def get_shadow(cls, shadow_name: str) -> str:
        """Get a shadow value by name."""
        return cls.SHADOWS.get(shadow_name, cls.SHADOWS["md"])
    
    @classmethod
    def get_transition(cls, transition_name: str) -> str:
        """Get a transition value by name."""
        return cls.TRANSITIONS.get(transition_name, cls.TRANSITIONS["normal"])
    
    @classmethod
    def get_breakpoint(cls, breakpoint_name: str) -> str:
        """Get a breakpoint value by name."""
        return cls.BREAKPOINTS.get(breakpoint_name, cls.BREAKPOINTS["md"])
    
    @classmethod
    def get_component_style(cls, component: str, variant: str = "default", size: str = "md") -> str:
        """Get component styles."""
        if component in cls.COMPONENTS:
            styles = cls.COMPONENTS[component]
            base_style = styles.get("base", "")
            
            if variant in styles.get("default", {}):
                base_style += " " + styles["default"][variant]
            
            if "sizes" in styles and size in styles["sizes"]:
                base_style += " " + styles["sizes"][size]
            
            return base_style
        return ""
