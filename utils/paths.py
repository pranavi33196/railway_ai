"""Minimal path utilities for directory validation and creation."""

from __future__ import annotations

from pathlib import Path


def ensure_directories(*paths: Path) -> list[Path]:
    """Create directories if they do not exist and return the created paths."""
    created: list[Path] = []
    for path in paths:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    return created


def validate_existing_directories(*paths: Path) -> list[Path]:
    """Return paths that are missing on disk."""
    return [path for path in paths if not path.exists()]
