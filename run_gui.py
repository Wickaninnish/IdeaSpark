#!/usr/bin/env python
"""GUI launcher script for FARS application."""

import sys
from pathlib import Path

# Add src to path for development
src_path = Path(__file__).parent / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))


def main():
    """Launch the FARS GUI application."""
    try:
        from fars.gui.app import main as gui_main
        gui_main()
    except ImportError as e:
        print(f"Error: Failed to import FARS GUI module: {e}")
        print("Please ensure all dependencies are installed:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
