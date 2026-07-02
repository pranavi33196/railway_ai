"""Numeric feature normalization for merged railway datasets."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class NormalizationReport:
    """Summary of applied normalization transforms."""

    method: str
    columns: list[str] = field(default_factory=list)
    stats: dict[str, dict[str, float]] = field(default_factory=dict)


class FeatureNormalizer:
    """Normalize numeric columns using min-max scaling."""

    DEFAULT_COLUMNS = ("distance_km", "delay_minutes", "stop_sequence", "route_day", "station_number")

    def normalize(
        self,
        frame: pd.DataFrame,
        columns: tuple[str, ...] | None = None,
        suffix: str = "_normalized",
    ) -> tuple[pd.DataFrame, NormalizationReport]:
        """Apply min-max normalization to selected numeric columns."""
        if frame.empty:
            return frame, NormalizationReport(method="min_max")

        target_columns = columns or self.DEFAULT_COLUMNS
        normalized = frame.copy()
        report = NormalizationReport(method="min_max")

        for column in target_columns:
            if column not in normalized.columns:
                continue
            series = pd.to_numeric(normalized[column], errors="coerce")
            if series.notna().sum() == 0:
                continue

            min_value = float(series.min())
            max_value = float(series.max())
            output_column = f"{column}{suffix}"

            if np.isclose(min_value, max_value):
                normalized[output_column] = 0.0
            else:
                normalized[output_column] = (series - min_value) / (max_value - min_value)

            report.columns.append(column)
            report.stats[column] = {"min": min_value, "max": max_value}

        if report.columns:
            logger.info("Normalized numeric columns: %s", report.columns)
        return normalized, report
