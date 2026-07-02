"""Load route-stop records used for graph construction."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config.settings import AppSettings
from graph.exceptions import GraphError

logger = logging.getLogger(__name__)

ROUTE_COLUMNS = (
    "train_number",
    "stop_sequence",
    "station_name",
    "station_code",
    "arrives",
    "departs",
    "distance_km",
    "record_type",
    "source_file",
)


class RouteDataSource:
    """Load cleaned route-stop rows from processed datasets."""

    ROUTE_RECORD_TYPE = "route_stop"
    ROUTE_FILE_SUFFIX = "_clean.csv"

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    @property
    def processed_dir(self) -> Path:
        return self.settings.processed_dir

    def discover_route_files(self) -> list[Path]:
        """Return processed CSV files that contain route-stop records."""
        if not self.processed_dir.exists():
            raise GraphError(f"Processed data directory not found: {self.processed_dir}")

        files = sorted(self.processed_dir.glob(f"*{self.ROUTE_FILE_SUFFIX}"))
        route_files: list[Path] = []
        for path in files:
            sample = pd.read_csv(path, usecols=["record_type"], nrows=5000)
            if (sample["record_type"] == self.ROUTE_RECORD_TYPE).any():
                route_files.append(path)
        if not route_files:
            raise GraphError(
                "No route-stop datasets found. Run the Phase 2 pipeline first "
                "(`python main.py --run-pipeline`)."
            )
        logger.info("Discovered %s route dataset(s): %s", len(route_files), route_files)
        return route_files

    def load_route_stops(self) -> pd.DataFrame:
        """Load and combine route-stop rows from all discovered files."""
        frames: list[pd.DataFrame] = []
        for path in self.discover_route_files():
            frame = pd.read_csv(path, usecols=list(ROUTE_COLUMNS))
            route_rows = frame[frame["record_type"] == self.ROUTE_RECORD_TYPE].copy()
            if route_rows.empty:
                logger.warning("Skipping empty route dataset: %s", path.name)
                continue
            frames.append(route_rows)
            logger.info("Loaded %s route rows from %s", len(route_rows), path.name)

        if not frames:
            raise GraphError("No route-stop rows available for graph construction.")

        combined = pd.concat(frames, ignore_index=True)
        combined["stop_sequence"] = pd.to_numeric(combined["stop_sequence"], errors="coerce")
        combined["distance_km"] = pd.to_numeric(combined["distance_km"], errors="coerce")
        combined = combined.dropna(subset=["train_number", "stop_sequence", "station_code"])
        combined["station_code"] = combined["station_code"].astype(str).str.strip().str.upper()
        combined["station_name"] = combined["station_name"].fillna("").astype(str).str.strip()
        combined = combined[combined["station_code"] != ""]
        logger.info("Prepared %s route-stop rows across %s trains", len(combined), combined["train_number"].nunique())
        return combined
