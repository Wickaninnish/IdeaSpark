#!/usr/bin/env python
"""GUI launcher script for IdeaSpark application."""

import sys
import traceback
from pathlib import Path

# Add project root and src to path for development
project_root = Path(__file__).parent.resolve()
src_path = project_root / "src"

if src_path.exists():
    sys.path.insert(0, str(src_path))


def _write_crash_log(exc: Exception) -> Path:
    """Write crash info to a log file beside the exe so users can report it."""
    log_path = project_root / "startup_error.log"
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("IdeaSpark startup error\n")
            f.write("=" * 60 + "\n")
            traceback.print_exc(file=f)
            f.write("\nPython: " + sys.version + "\n")
            f.write("Frozen: " + str(getattr(sys, 'frozen', False)) + "\n")
            f.write("Executable: " + sys.executable + "\n")
    except Exception:
        pass
    return log_path


def main():
    """Launch the IdeaSpark GUI application."""
    try:
        from ideaspark.gui.app import main as gui_main
        gui_main()
    except ImportError as e:
        log_path = _write_crash_log(e)
        msg = (
            f"启动失败 - 缺少依赖模块\n\n"
            f"错误信息: {e}\n\n"
            f"详细日志已写入:\n{log_path}\n\n"
            f"请确认已正确安装所有依赖：\n"
            f"  pip install -r requirements.txt"
        )
        _show_error(msg)
        sys.exit(1)
    except Exception as e:
        log_path = _write_crash_log(e)
        msg = (
            f"启动失败\n\n"
            f"错误信息: {e}\n\n"
            f"详细日志已写入:\n{log_path}"
        )
        _show_error(msg)
        sys.exit(1)


def _show_error(message: str) -> None:
    """Display an error dialog or print to stderr."""
    # Try tkinter messagebox first (works on most Windows)
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("IdeaSpark - 启动错误", message)
        root.destroy()
        return
    except Exception:
        pass
    # Fallback: print to stderr (visible in console mode)
    print(message, file=sys.stderr)


if __name__ == "__main__":
    main()
