"""End-to-end data preprocessing pipeline orchestrator."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import AppSettings
from preprocessing.data_cleaner import DataCleaner
from preprocessing.dataset_loader import DatasetLoader, LoadedDataset
from preprocessing.duplicate_remover import DuplicateRemover
from preprocessing.exceptions import PipelineError
from preprocessing.feature_normalizer import FeatureNormalizer, NormalizationReport
from preprocessing.missing_value_handler import MissingValueHandler
from utils.paths import ensure_directories

logger = logging.getLogger(__name__)

UNIFIED_COLUMNS = (
    "record_type",
    "source_file",
    "train_number",
    "train_name",
    "train_category",
    "train_type",
    "route",
    "run_days",
    "runs_sun",
    "runs_mon",
    "runs_tue",
    "runs_wed",
    "runs_thu",
    "runs_fri",
    "runs_sat",
    "stop_sequence",
    "station_name",
    "station_code",
    "arrives",
    "departs",
    "distance_km",
    "route_day",
    "departure_time",
    "arrival_time",
    "observation_date",
    "station_number",
    "delay_minutes",
)


@dataclass
class PipelineReport:
    """Metadata describing a completed pipeline run."""

    started_at: str
    completed_at: str
    source_files: list[dict[str, Any]] = field(default_factory=list)
    row_counts: dict[str, int] = field(default_factory=dict)
    missing_values_before: dict[str, int] = field(default_factory=dict)
    missing_values_after: dict[str, int] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)
    output_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DataPipeline:
    """Orchestrate loading, cleaning, merging, and exporting railway datasets."""

    MERGED_CSV_NAME = "unified_railway_dataset.csv"
    MERGED_PARQUET_NAME = "unified_railway_dataset.parquet"
    REPORT_NAME = "pipeline_report.json"

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.loader = DatasetLoader(settings)
        self.cleaner = DataCleaner()
        self.missing_handler = MissingValueHandler()
        self.duplicate_remover = DuplicateRemover()
        self.normalizer = FeatureNormalizer()

    @property
    def processed_dir(self) -> Path:
        return self.settings.data_dir / "processed"

    def run(self) -> tuple[pd.DataFrame, PipelineReport]:
        """Execute the full preprocessing pipeline."""
        started_at = datetime.now(timezone.utc)
        report = PipelineReport(started_at=started_at.isoformat(), completed_at="")

        ensure_directories(
            self.processed_dir,
            self.settings.dataset_dir,
            self.settings.output_dir,
        )

        try:
            datasets = self.loader.load_all()
            cleaned_frames = [self._clean_dataset(dataset, report) for dataset in datasets]
            merged = self._merge_frames(cleaned_frames)
            report.row_counts["merged_raw"] = len(merged)

            missing_before = self.missing_handler.report(merged)
            report.missing_values_before = {
                column: count for column, count in missing_before.items() if count > 0
            }

            merged = self.missing_handler.handle(merged)
            merged = self.duplicate_remover.remove(merged)
            report.row_counts["merged_deduplicated"] = len(merged)

            missing_after = self.missing_handler.report(merged)
            report.missing_values_after = {
                column: count for column, count in missing_after.items() if count > 0
            }

            merged, normalization = self.normalizer.normalize(merged)
            report.normalization = {
                "method": normalization.method,
                "columns": normalization.columns,
                "stats": normalization.stats,
            }
            report.row_counts["merged_final"] = len(merged)

            output_files = self._save_outputs(merged, report, datasets)
            report.output_files = [str(path) for path in output_files]
            report.completed_at = datetime.now(timezone.utc).isoformat()
            logger.info("Pipeline completed successfully with %s rows", len(merged))
            return merged, report
        except Exception as exc:
            raise PipelineError("Data pipeline execution failed.") from exc

    def _clean_dataset(self, dataset: LoadedDataset, report: PipelineReport) -> pd.DataFrame:
        cleaned = self.cleaner.clean(dataset.frame)
        aligned = self._align_columns(cleaned)
        output_path = self.processed_dir / f"{dataset.name}_clean.csv"
        aligned.to_csv(output_path, index=False)
        logger.info("Saved processed dataset: %s", output_path)

        report.source_files.append(
            {
                "name": dataset.name,
                "path": str(dataset.path),
                "kind": dataset.kind,
                "rows": len(aligned),
                "processed_path": str(output_path),
            }
        )
        report.row_counts[dataset.name] = len(aligned)
        return aligned

    def _merge_frames(self, frames: list[pd.DataFrame]) -> pd.DataFrame:
        if not frames:
            raise PipelineError("No datasets available to merge.")
        merged = pd.concat(frames, ignore_index=True, sort=False)
        merged = self._align_columns(merged)
        logger.info("Merged %s source datasets into %s rows", len(frames), len(merged))
        return merged

    def _align_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        aligned = frame.copy()
        for column in UNIFIED_COLUMNS:
            if column not in aligned.columns:
                aligned[column] = pd.NA
        return aligned[list(UNIFIED_COLUMNS)]

    def _save_outputs(
        self,
        frame: pd.DataFrame,
        report: PipelineReport,
        datasets: list[LoadedDataset],
    ) -> list[Path]:
        saved: list[Path] = []

        dataset_csv = self.settings.dataset_dir / self.MERGED_CSV_NAME
        frame.to_csv(dataset_csv, index=False)
        saved.append(dataset_csv)
        logger.info("Saved merged dataset CSV: %s", dataset_csv)

        parquet_path = self.settings.dataset_dir / self.MERGED_PARQUET_NAME
        try:
            frame.to_parquet(parquet_path, index=False)
            saved.append(parquet_path)
            logger.info("Saved merged dataset Parquet: %s", parquet_path)
        except ImportError:
            logger.warning("Parquet export skipped; install pyarrow for parquet support.")

        report_path = self.settings.output_dir / self.REPORT_NAME
        report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        saved.append(report_path)
        logger.info("Saved pipeline report: %s", report_path)

        summary_path = self.processed_dir / "source_summary.json"
        summary = {
            "generated_at": report.completed_at or datetime.now(timezone.utc).isoformat(),
            "sources": report.source_files,
            "record_type_counts": frame["record_type"].value_counts(dropna=False).to_dict()
            if "record_type" in frame.columns
            else {},
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        saved.append(summary_path)
        return saved


def run_pipeline(settings: AppSettings | None = None) -> int:
    """Run the preprocessing pipeline and return a process exit code."""
    from config import AppSettings as Settings, setup_logging

    resolved_settings = settings or Settings.from_env()
    setup_logging(resolved_settings, logger_name="railway_ai.preprocessing")
    pipeline = DataPipeline(resolved_settings)
    _, report = pipeline.run()
    logger.info("Pipeline report saved with %s output files", len(report.output_files))
    return 0


def main() -> int:
    """CLI entry point for `python -m preprocessing.pipeline`."""
    import sys

    try:
        return run_pipeline()
    except Exception:
        logger.exception("Pipeline failed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
