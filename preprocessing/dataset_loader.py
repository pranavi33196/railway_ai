"""Dataset discovery and loading from configured project directories."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config.settings import AppSettings
from preprocessing.csv_loader import CSVLoader
from preprocessing.exceptions import DatasetDiscoveryError, DatasetParseError
from preprocessing.json_parser import JSONParser

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".json", ".csv"}


@dataclass(frozen=True)
class LoadedDataset:
    """Container for a loaded dataset and its metadata."""

    name: str
    path: Path
    kind: str
    frame: pd.DataFrame


class DatasetLoader:
    """Discover and load railway datasets from data and dataset directories."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.json_parser = JSONParser()
        self.csv_loader = CSVLoader()

    def discover_files(self) -> list[Path]:
        """Find supported dataset files under configured directories."""
        discovered: list[Path] = []
        search_roots = (self.settings.data_dir, self.settings.dataset_dir)
        for root in search_roots:
            if not root.exists():
                logger.warning("Dataset search path does not exist: %s", root)
                continue
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    if "processed" in path.parts:
                        continue
                    discovered.append(path.resolve())

        logger.info("Discovered %s dataset files", len(discovered))
        return discovered

    def load_all(self) -> list[LoadedDataset]:
        """Discover and load all supported datasets."""
        files = self.discover_files()
        if not files:
            raise DatasetDiscoveryError(
                f"No dataset files found under {self.settings.data_dir} or {self.settings.dataset_dir}"
            )

        loaded: list[LoadedDataset] = []
        for path in files:
            try:
                loaded.append(self.load_file(path))
            except DatasetParseError:
                logger.exception("Skipping unreadable dataset: %s", path)
        if not loaded:
            raise DatasetDiscoveryError("All discovered datasets failed to load.")
        return loaded

    def load_file(self, path: Path) -> LoadedDataset:
        """Load a single dataset file based on its extension and naming."""
        suffix = path.suffix.lower()
        if suffix == ".json":
            frame = self.json_parser.parse_file(path)
            kind = "json_route"
        elif suffix == ".csv":
            frame = self._load_csv(path)
            kind = self._csv_kind(path)
        else:
            raise DatasetParseError(f"Unsupported file extension: {path.suffix}")

        return LoadedDataset(name=path.stem, path=path, kind=kind, frame=frame)

    def _load_csv(self, path: Path) -> pd.DataFrame:
        stem = path.stem.lower()
        if "delay" in stem:
            return self.csv_loader.load_delay(path)
        if "railyatri" in stem:
            return self.csv_loader.load_railyatri(path)
        logger.warning("Unknown CSV schema for %s; loading with generic parser", path.name)
        return pd.read_csv(path)

    @staticmethod
    def _csv_kind(path: Path) -> str:
        stem = path.stem.lower()
        if "delay" in stem:
            return "csv_delay"
        if "railyatri" in stem:
            return "csv_schedule"
        return "csv_generic"
