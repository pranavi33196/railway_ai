"""Min-max normalization for station feature matrices."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FeatureNormalizationReport:
    """Summary of feature normalization."""

    method: str
    columns: list[str] = field(default_factory=list)
    stats: dict[str, dict[str, float]] = field(default_factory=dict)


class StationFeatureNormalizer:
    """Normalize numeric station features using min-max scaling."""

    ID_COLUMNS = ("station_code", "station_name", "community_id")

    def normalize(
        self,
        frame: pd.DataFrame,
        suffix: str = "_normalized",
    ) -> tuple[pd.DataFrame, FeatureNormalizationReport]:
        """Apply min-max normalization to all numeric feature columns."""
        normalized = frame.copy()
        report = FeatureNormalizationReport(method="min_max")

        numeric_columns = [
            column
            for column in normalized.columns
            if column not in self.ID_COLUMNS
            and pd.api.types.is_numeric_dtype(normalized[column])
            and not column.endswith(suffix)
        ]

        for column in numeric_columns:
            series = pd.to_numeric(normalized[column], errors="coerce").fillna(0.0)
            min_value = float(series.min())
            max_value = float(series.max())
            output_column = f"{column}{suffix}"

            if np.isclose(min_value, max_value):
                normalized[output_column] = 0.0
            else:
                normalized[output_column] = (series - min_value) / (max_value - min_value)

            report.columns.append(column)
            report.stats[column] = {"min": min_value, "max": max_value}

        logger.info("Normalized %s feature columns", len(report.columns))
        return normalized, report
