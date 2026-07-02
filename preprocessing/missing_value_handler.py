"""Missing value imputation strategies for railway datasets."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MissingValueHandler:
    """Apply column-type-aware missing value strategies."""

    NUMERIC_FILL_ZERO = frozenset({"delay_minutes"})
    NUMERIC_MEDIAN = frozenset({"distance_km", "stop_sequence", "route_day", "station_number"})
    CATEGORICAL_UNKNOWN = frozenset(
        {
            "train_name",
            "route",
            "train_category",
            "train_type",
            "station_name",
            "station_code",
            "arrives",
            "departs",
            "run_days",
            "departure_time",
            "arrival_time",
            "source_file",
            "record_type",
        }
    )
    BOOLEAN_DEFAULT_FALSE = frozenset(
        {"runs_sun", "runs_mon", "runs_tue", "runs_wed", "runs_thu", "runs_fri", "runs_sat"}
    )

    def handle(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values using strategies appropriate to each column."""
        if frame.empty:
            return frame

        cleaned = frame.copy()
        filled_counts: dict[str, int] = {}

        for column in cleaned.columns:
            missing = int(cleaned[column].isna().sum())
            if missing == 0:
                continue

            if column in self.NUMERIC_FILL_ZERO:
                cleaned[column] = cleaned[column].fillna(0)
            elif column in self.NUMERIC_MEDIAN:
                median = cleaned[column].median()
                cleaned[column] = cleaned[column].fillna(median if pd.notna(median) else 0)
            elif column in self.BOOLEAN_DEFAULT_FALSE:
                cleaned[column] = cleaned[column].fillna(False)
            elif column in self.CATEGORICAL_UNKNOWN:
                cleaned[column] = cleaned[column].fillna("Unknown")
            elif pd.api.types.is_numeric_dtype(cleaned[column]):
                median = cleaned[column].median()
                cleaned[column] = cleaned[column].fillna(median if pd.notna(median) else 0)
            elif pd.api.types.is_bool_dtype(cleaned[column]):
                cleaned[column] = cleaned[column].fillna(False)
            else:
                cleaned[column] = cleaned[column].fillna("Unknown")

            filled_counts[column] = missing

        if filled_counts:
            logger.info("Filled missing values: %s", filled_counts)
        return cleaned

    def report(self, frame: pd.DataFrame) -> dict[str, int]:
        """Return missing value counts per column."""
        return {column: int(frame[column].isna().sum()) for column in frame.columns}
