"""End-to-end station feature engineering pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from config.settings import AppSettings
from features.exceptions import FeatureError
from features.exporter import FeatureExporter
from features.feature_normalizer import FeatureNormalizationReport, StationFeatureNormalizer
from features.station_feature_builder import StationFeatureBuilder

logger = logging.getLogger(__name__)


@dataclass
class FeaturePipelineReport:
    """Summary of a completed feature pipeline run."""

    station_count: int
    feature_count: int
    output_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "station_count": self.station_count,
            "feature_count": self.feature_count,
            "output_files": self.output_files,
        }


class FeaturePipeline:
    """Orchestrate station feature extraction, normalization, and export."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.builder = StationFeatureBuilder(settings)
        self.normalizer = StationFeatureNormalizer()
        self.exporter = FeatureExporter(settings.features_dir)

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame, FeaturePipelineReport]:
        """Execute the full feature engineering pipeline."""
        raw_matrix = self.builder.build()
        normalized_matrix, normalization_report = self.normalizer.normalize(raw_matrix)
        output_files = self.exporter.export_all(raw_matrix, normalized_matrix, normalization_report)

        feature_count = len(
            [
                column
                for column in raw_matrix.columns
                if column not in ("station_code", "station_name", "community_id")
            ]
        )
        report = FeaturePipelineReport(
            station_count=len(raw_matrix),
            feature_count=feature_count,
            output_files=[str(path) for path in output_files],
        )
        logger.info(
            "Feature pipeline complete: %s stations, %s features",
            report.station_count,
            report.feature_count,
        )
        return raw_matrix, normalized_matrix, report


def run_feature_pipeline(settings: AppSettings | None = None) -> int:
    """Run the feature pipeline and return a process exit code."""
    from config import AppSettings as Settings, setup_logging

    resolved_settings = settings or Settings.from_env()
    setup_logging(resolved_settings, logger_name="railway_ai.features")
    try:
        pipeline = FeaturePipeline(resolved_settings)
        _, _, report = pipeline.run()
        logger.info("Feature outputs written to %s", resolved_settings.features_dir)
        logger.info("Stations: %s | Features: %s", report.station_count, report.feature_count)
        return 0
    except FeatureError:
        logger.exception("Feature pipeline failed.")
        return 1


def main() -> int:
    """CLI entry point for `python -m features.pipeline`."""
    return run_feature_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
