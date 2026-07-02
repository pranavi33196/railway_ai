"""Root-level configuration entry point (re-exports from config package)."""

from config import AppSettings, get_log_file_path, setup_logging

__all__ = [
    "AppSettings",
    "get_log_file_path",
    "setup_logging",
]
