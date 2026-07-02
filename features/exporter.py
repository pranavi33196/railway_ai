"""Export station feature matrices and metadata."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from features.feature_normalizer import FeatureNormalizationReport
from utils.paths import ensure_directories

logger = logging.getLogger(__name__)


class FeatureExporter:
    """Persist raw and normalized station feature matrices."""

    RAW_MATRIX_NAME = "station_feature_matrix.csv"
    NORMALIZED_MATRIX_NAME = "station_feature_matrix_normalized.csv"
    REPORT_NAME = "feature_report.json"

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def export_all(
        self,
        raw_matrix: pd.DataFrame,
        normalized_matrix: pd.DataFrame,
        normalization_report: FeatureNormalizationReport,
    ) -> list[Path]:
        """Save feature artifacts and return saved paths."""
        ensure_directories(self.output_dir)
        saved: list[Path] = []

        raw_path = self.output_dir / self.RAW_MATRIX_NAME
        raw_matrix.to_csv(raw_path, index=False)
        saved.append(raw_path)
        logger.info("Saved raw feature matrix: %s", raw_path)

        normalized_path = self.output_dir / self.NORMALIZED_MATRIX_NAME
        normalized_matrix.to_csv(normalized_path, index=False)
        saved.append(normalized_path)
        logger.info("Saved normalized feature matrix: %s", normalized_path)

        report_path = self.output_dir / self.REPORT_NAME
        report = self._build_report(raw_matrix, normalized_matrix, normalization_report)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        saved.append(report_path)
        logger.info("Saved feature report: %s", report_path)
        return saved

    @staticmethod
    def _build_report(
        raw_matrix: pd.DataFrame,
        normalized_matrix: pd.DataFrame,
        normalization_report: FeatureNormalizationReport,
    ) -> dict[str, Any]:
        feature_columns = [
            column
            for column in raw_matrix.columns
            if column not in ("station_code", "station_name", "community_id")
        ]
        return {
            "station_count": len(raw_matrix),
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "normalization": {
                "method": normalization_report.method,
                "columns": normalization_report.columns,
                "stats": normalization_report.stats,
            },
            "summary": {
                column: {
                    "min": float(raw_matrix[column].min()),
                    "max": float(raw_matrix[column].max()),
                    "mean": float(raw_matrix[column].mean()),
                }
                for column in feature_columns
                if pd.api.types.is_numeric_dtype(raw_matrix[column])
            },
            "normalized_output_columns": [
                column for column in normalized_matrix.columns if column.endswith("_normalized")
            ],
        }
