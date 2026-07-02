"""Extract delay-based station features from historical delay records."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from features.exceptions import FeatureError

logger = logging.getLogger(__name__)


class DelayFeatureExtractor:
    """Aggregate historical delay statistics per station using chunked reads."""

    DELAY_FILE_NAME = "combined_delay_clean.csv"
    CHUNK_SIZE = 500_000

    def __init__(self, processed_dir: Path) -> None:
        self.processed_dir = processed_dir

    @property
    def delay_path(self) -> Path:
        return self.processed_dir / self.DELAY_FILE_NAME

    def extract(self) -> pd.DataFrame:
        """Compute delay features for each station with historical observations."""
        if not self.delay_path.exists():
            raise FeatureError(
                f"Delay dataset not found: {self.delay_path}. Run Phase 2 pipeline first."
            )

        totals: dict[str, dict[str, float]] = {}
        logger.info("Aggregating delay features from %s", self.delay_path.name)

        usecols = ["record_type", "station_code", "delay_minutes"]
        for chunk_index, chunk in enumerate(
            pd.read_csv(self.delay_path, usecols=usecols, chunksize=self.CHUNK_SIZE),
            start=1,
        ):
            delay_rows = chunk[chunk["record_type"] == "delay"].copy()
            if delay_rows.empty:
                continue

            delay_rows["station_code"] = (
                delay_rows["station_code"].astype(str).str.strip().str.upper()
            )
            delay_rows["delay_minutes"] = pd.to_numeric(
                delay_rows["delay_minutes"], errors="coerce"
            ).fillna(0.0)
            delay_rows = delay_rows[delay_rows["station_code"] != ""]

            grouped = delay_rows.groupby("station_code")["delay_minutes"].agg(["count", "sum"])
            squared = delay_rows.groupby("station_code")["delay_minutes"].apply(
                lambda values: float(np.square(values).sum())
            )

            for station_code, row in grouped.iterrows():
                bucket = totals.setdefault(
                    station_code,
                    {"count": 0.0, "sum_delay": 0.0, "sum_delay_sq": 0.0},
                )
                bucket["count"] += float(row["count"])
                bucket["sum_delay"] += float(row["sum"])
                bucket["sum_delay_sq"] += float(squared.loc[station_code])

            if chunk_index % 20 == 0:
                logger.info("Processed %s delay chunks (%s stations so far)", chunk_index, len(totals))

        if not totals:
            raise FeatureError("No delay records found for feature extraction.")

        rows: list[dict[str, float | str]] = []
        for station_code, stats in totals.items():
            count = stats["count"]
            avg_delay = stats["sum_delay"] / count
            mean_sq = stats["sum_delay_sq"] / count
            delay_variance = max(mean_sq - (avg_delay**2), 0.0)
            rows.append(
                {
                    "station_code": station_code,
                    "historical_delay_count": count,
                    "historical_delay_total": stats["sum_delay"],
                    "avg_delay": avg_delay,
                    "delay_variance": delay_variance,
                }
            )

        frame = pd.DataFrame(rows).sort_values("station_code").reset_index(drop=True)
        logger.info("Extracted delay features for %s stations", len(frame))
        return frame
