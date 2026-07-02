"""Configuration package for the Railway Intelligent Recommendation System."""

from config.logging_config import get_log_file_path, setup_logging
from config.settings import AppSettings

__all__ = [
    "AppSettings",
    "get_log_file_path",
    "setup_logging",
]
