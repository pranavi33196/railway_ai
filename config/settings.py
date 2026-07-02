"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppSettings:
    """Central configuration for paths, logging, and runtime behavior."""

    base_dir: Path
    data_dir: Path
    dataset_dir: Path
    output_dir: Path
    log_dir: Path
    log_level: str
    log_to_file: bool
    project_name: str = "Railway Decision Support System"
    project_phase: int = 11

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> AppSettings:
        """Load settings from environment variables with sensible defaults."""
        load_dotenv()

        resolved_base = base_dir
        if resolved_base is None:
            env_base = os.getenv("BASE_DIR")
            if env_base:
                resolved_base = Path(env_base).resolve()
            else:
                resolved_base = Path(__file__).resolve().parent.parent

        return cls(
            base_dir=resolved_base,
            data_dir=_resolve_path(resolved_base, os.getenv("DATA_DIR", "data")),
            dataset_dir=_resolve_path(resolved_base, os.getenv("DATASET_DIR", "dataset")),
            output_dir=_resolve_path(resolved_base, os.getenv("OUTPUT_DIR", "outputs")),
            log_dir=_resolve_path(resolved_base, os.getenv("LOG_DIR", "outputs/logs")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            log_to_file=_env_bool("LOG_TO_FILE", True),
        )

    @property
    def processed_dir(self) -> Path:
        """Directory for intermediate cleaned datasets."""
        return (self.data_dir / "processed").resolve()

    @property
    def graph_dir(self) -> Path:
        """Directory for exported graph artifacts and metrics."""
        return (self.output_dir / "graph").resolve()

    @property
    def features_dir(self) -> Path:
        """Directory for exported station feature matrices."""
        return (self.output_dir / "features").resolve()

    @property
    def dss_dir(self) -> Path:
        """Directory for Decision Support System reports."""
        return (self.output_dir / "dss").resolve()

    @property
    def required_directories(self) -> tuple[Path, ...]:
        """Directories that must exist for the application to run."""
        return (
            self.data_dir,
            self.dataset_dir,
            self.output_dir,
            self.features_dir,
            self.dss_dir,
            self.log_dir,
        )

    @property
    def phase_directories(self) -> tuple[Path, ...]:
        """Top-level module directories reserved for later development phases."""
        return tuple(
            (self.base_dir / name).resolve()
            for name in (
                "graph",
                "preprocessing",
                "features",
                "models",
                "recommendation",
                "dashboard",
            )
        )
