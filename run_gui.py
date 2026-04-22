#!/usr/bin/env python
"""GUI launcher script for IdeaSpark application."""

import sys
from pathlib import Path

# Add project root and src to path for development
project_root = Path(__file__).parent.resolve()
src_path = project_root / "src"

if src_path.exists():
    sys.path.insert(0, str(src_path))


def main():
    """Launch the IdeaSpark GUI application."""
    try:
        from ideaspark.gui.app import main as gui_main
        gui_main()
    except ImportError as e:
        print(f"Error: Failed to import IdeaSpark GUI module: {e}")
        print("Please ensure all dependencies are installed:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
