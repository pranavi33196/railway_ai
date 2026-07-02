"""ML Model training, evaluation, and serialization pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config.settings import AppSettings
from models.baseline import DelayRiskBaselineModel
from models.exceptions import ModelDataError, ModelTrainingError

logger = logging.getLogger(__name__)


@dataclass
class ModelEvaluationReport:
    """Evaluation metrics for the trained model."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    class_metrics: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "class_metrics": self.class_metrics,
            "confusion_matrix": self.confusion_matrix,
        }


class ModelPipeline:
    """Orchestrates data preparation, model training, evaluation, and persistence."""

    DELAY_FILE_NAME = "combined_delay_clean.csv"
    FEATURES_FILE_NAME = "station_feature_matrix_normalized.csv"
    MODEL_FILE_NAME = "random_forest_baseline.joblib"
    METADATA_FILE_NAME = "model_features.json"
    REPORT_FILE_NAME = "baseline_evaluation.json"

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.models_dir = (settings.output_dir / "models").resolve()

    def run(self, sample_size: int = 100_000, random_state: int = 42) -> tuple[DelayRiskBaselineModel, ModelEvaluationReport]:
        """Execute the full ML pipeline."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Starting baseline model training pipeline...")

        # 1. Load data
        station_features = self._load_station_features()
        route_stops = self._load_route_stops()
        delays = self._load_and_sample_delays(sample_size, random_state)

        # 2. Merge and build dataset
        df = self._build_dataset(delays, route_stops, station_features)
        
        # 3. Extract features and target
        X, y = self._prepare_features_and_target(df)
        
        # 4. Split train and test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state, stratify=y
        )
        logger.info("Split dataset: Train size = %s, Test size = %s", len(X_train), len(X_test))

        # 5. Train baseline model
        model = DelayRiskBaselineModel(random_state=random_state)
        model.fit(X_train, y_train)

        # 6. Evaluate model
        y_pred = model.predict(X_test)
        report = self._evaluate_model(y_test, y_pred)

        # 7. Persist outputs
        self._save_outputs(model, report, X.columns.tolist())

        return model, report

    def _load_station_features(self) -> pd.DataFrame:
        """Load normalized station feature matrix."""
        features_path = self.settings.features_dir / self.FEATURES_FILE_NAME
        if not features_path.exists():
            raise ModelDataError(
                f"Station features not found: {features_path}. Run Phase 4 pipeline first."
            )
        df = pd.read_csv(features_path)
        df["station_code"] = df["station_code"].astype(str).str.strip().str.upper()
        logger.info("Loaded features for %s stations from %s", len(df), features_path.name)
        return df

    def _load_route_stops(self) -> pd.DataFrame:
        """Load route stop sequences from processed clean files."""
        processed_dir = self.settings.processed_dir
        if not processed_dir.exists():
            raise ModelDataError(f"Processed directory not found: {processed_dir}")

        route_files = sorted(processed_dir.glob("*_clean.csv"))
        route_files = [f for f in route_files if "delay" not in f.name and "railyatri" not in f.name]
        
        if not route_files:
            raise ModelDataError("No clean route CSV files found in processed directory.")

        frames = []
        use_cols = [
            "train_number", "station_code", "stop_sequence", "distance_km",
            "arrives", "departs", "train_category", "train_type"
        ]
        
        for file in route_files:
            df = pd.read_csv(file, usecols=lambda col: col in use_cols)
            df = df.dropna(subset=["train_number", "station_code", "stop_sequence"])
            frames.append(df)
            
        combined = pd.concat(frames, ignore_index=True)
        combined["train_number"] = combined["train_number"].astype(str).str.strip()
        # Pad integer train numbers to 5 digits
        combined["train_number"] = combined["train_number"].apply(
            lambda x: x.split(".")[0].zfill(5) if x.split(".")[0].isdigit() else x
        )
        combined["station_code"] = combined["station_code"].astype(str).str.strip().str.upper()
        combined["stop_sequence"] = pd.to_numeric(combined["stop_sequence"], errors="coerce")
        combined["distance_km"] = pd.to_numeric(combined["distance_km"], errors="coerce").fillna(0.0)
        
        # Calculate max stop sequence per train for stop_sequence_ratio calculation
        max_seqs = combined.groupby("train_number")["stop_sequence"].transform("max")
        combined["stop_sequence_ratio"] = combined["stop_sequence"] / max_seqs
        combined["stop_sequence_ratio"] = combined["stop_sequence_ratio"].fillna(0.0)

        logger.info("Loaded %s route-stops across %s unique trains", len(combined), combined["train_number"].nunique())
        return combined

    def _load_and_sample_delays(self, sample_size: int, random_state: int) -> pd.DataFrame:
        """Sample representative delay records from massive combined_delay_clean.csv in a memory-safe way."""
        delay_path = self.settings.processed_dir / self.DELAY_FILE_NAME
        if not delay_path.exists():
            raise ModelDataError(f"Delay dataset not found: {delay_path}. Run Phase 2 pipeline first.")

        logger.info("Sampling %s delay records from %s", sample_size, delay_path.name)
        chunk_size = 1_000_000
        rng = np.random.default_rng(random_state)
        
        # We target collecting a slightly larger candidate pool to ensure we have enough valid rows, 
        # and then we take a final sample.
        # We sample up to 8,000 rows per chunk. Across ~39 chunks, this yields up to ~312,000 candidate rows.
        target_per_chunk = 8000
        collected_chunks = []
        use_cols = ["record_type", "train_number", "station_code", "delay_minutes", "observation_date"]

        try:
            for chunk_idx, chunk in enumerate(pd.read_csv(delay_path, usecols=use_cols, chunksize=chunk_size), 1):
                valid = chunk[
                    (chunk["record_type"] == "delay") &
                    (chunk["delay_minutes"].notna()) &
                    (chunk["station_code"].notna())
                ].copy()

                if valid.empty:
                    continue

                valid["station_code"] = valid["station_code"].astype(str).str.strip().str.upper()
                valid["train_number"] = valid["train_number"].astype(str).str.strip()
                valid["train_number"] = valid["train_number"].apply(
                    lambda x: x.split(".")[0].zfill(5) if x.split(".")[0].isdigit() else x
                )

                if len(valid) > target_per_chunk:
                    sampled_chunk = valid.sample(n=target_per_chunk, random_state=rng.integers(0, 1_000_000))
                else:
                    sampled_chunk = valid

                collected_chunks.append(sampled_chunk)
                if chunk_idx % 10 == 0:
                    logger.debug("Processed %s delay chunks, gathered %s candidates", chunk_idx, sum(len(c) for c in collected_chunks))

        except Exception as exc:
            raise ModelDataError(f"Failed to read chunks from {delay_path}") from exc

        if not collected_chunks:
            raise ModelDataError("No valid delay records found in combined_delay_clean.csv")

        candidates = pd.concat(collected_chunks, ignore_index=True)
        logger.info("Gathered %s candidate observations from delay chunks", len(candidates))
        
        if len(candidates) > sample_size:
            sampled_delays = candidates.sample(n=sample_size, random_state=random_state)
        else:
            logger.warning("Collected candidates (%s) is less than requested sample size (%s)", len(candidates), sample_size)
            sampled_delays = candidates

        return sampled_delays.reset_index(drop=True)

    def _build_dataset(self, delays: pd.DataFrame, route_stops: pd.DataFrame, station_features: pd.DataFrame) -> pd.DataFrame:
        """Merge delays with route stops and station features."""
        logger.info("Merging delay records with route stops and station features...")
        
        # Merge delays and route stops on train_number & station_code
        merged = pd.merge(delays, route_stops, on=["train_number", "station_code"], how="inner")
        logger.info("Merged delays + route stops: %s rows matched", len(merged))

        if merged.empty:
            raise ModelDataError("Zero records matched when merging delays and route stops. Check train_number formatting.")

        # Merge with station features on station_code
        final_df = pd.merge(merged, station_features, on="station_code", how="left")
        logger.info("Merged with station features: %s rows", len(final_df))
        
        # Fill any missing station features with 0.0 (since they are min-max normalized, 0.0 is the minimum/neutral)
        feature_cols = [c for c in station_features.columns if c not in ("station_code", "station_name", "community_id")]
        final_df[feature_cols] = final_df[feature_cols].fillna(0.0)
        
        return final_df

    def _prepare_features_and_target(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Process columns into numeric features and delay risk classification labels."""
        logger.info("Preparing feature matrix and target classes...")
        
        # 1. Target Labeling (0 = Low Delay, 1 = Medium Delay, 2 = High Delay)
        # Thresholds: Low < 15, Medium 15-60, High >= 60
        y = pd.cut(
            df["delay_minutes"],
            bins=[-np.inf, 15.0, 60.0, np.inf],
            labels=[0, 1, 2]
        ).astype(int)
        
        logger.info("Target distribution: Class 0 (Low): %s, Class 1 (Med): %s, Class 2 (High): %s", 
                    (y == 0).sum(), (y == 1).sum(), (y == 2).sum())

        # 2. Base features
        features_df = pd.DataFrame()
        features_df["stop_sequence"] = df["stop_sequence"]
        features_df["stop_sequence_ratio"] = df["stop_sequence_ratio"]
        features_df["distance_km"] = df["distance_km"]
        
        # Scheduled arrival & departure hours/minutes
        features_df["arrival_minutes"] = df["arrives"].apply(self._parse_time_to_minutes)
        features_df["departure_minutes"] = df["departs"].apply(self._parse_time_to_minutes)

        # Date-based features
        obs_dates = pd.to_datetime(df["observation_date"])
        features_df["weekday"] = obs_dates.dt.weekday
        features_df["is_weekend"] = (obs_dates.dt.weekday >= 5).astype(float)

        # One-hot encode Train Category
        categories = pd.get_dummies(df["train_category"], prefix="train_cat", dtype=float)
        # Ensure we always have the 3 standard categories in the final feature list
        for cat in ["EXPRESS", "PASSENGER", "SUPERFAST"]:
            col_name = f"train_cat_{cat}"
            if col_name not in categories.columns:
                categories[col_name] = 0.0
        
        features_df = pd.concat([features_df, categories], axis=1)

        # 3. Add station features
        station_feature_cols = [
            "historical_delay_count_normalized",
            "historical_delay_total_normalized",
            "avg_delay_normalized",
            "delay_variance_normalized",
            "train_frequency_normalized",
            "degree_centrality_normalized",
            "betweenness_centrality_normalized",
            "closeness_centrality_normalized",
            "pagerank_normalized",
            "neighbor_count_normalized",
            "avg_neighbor_degree_centrality_normalized",
            "avg_neighbor_betweenness_normalized",
            "avg_neighbor_closeness_normalized",
            "avg_neighbor_pagerank_normalized",
            "avg_edge_train_frequency_normalized",
            "avg_edge_distance_km_normalized",
        ]
        for col in station_feature_cols:
            if col in df.columns:
                features_df[col] = df[col]
            else:
                features_df[col] = 0.0

        # Sort columns to ensure consistent order
        features_df = features_df.reindex(sorted(features_df.columns), axis=1)
        return features_df, y

    @staticmethod
    def _parse_time_to_minutes(time_str: Any) -> float:
        """Parse time string like HH:MM, 'Source', or 'Destination' into minutes from midnight."""
        if pd.isna(time_str) or not isinstance(time_str, str):
            return 0.0
        val = time_str.strip().lower()
        if val in ("source", "destination", ""):
            return 0.0
        try:
            parts = val.split(":")
            if len(parts) >= 2:
                return float(parts[0]) * 60.0 + float(parts[1])
        except Exception:
            pass
        return 0.0

    def _evaluate_model(self, y_true: pd.Series, y_pred: np.ndarray) -> ModelEvaluationReport:
        """Compute performance metrics for predictions."""
        logger.info("Evaluating model predictions...")
        
        accuracy = float(np.mean(y_true == y_pred))
        report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        
        # Convert confusion matrix to lists
        cm = confusion_matrix(y_true, y_pred).tolist()
        
        class_metrics = {}
        for cls_lbl in ["0", "1", "2"]:
            if cls_lbl in report_dict:
                class_metrics[cls_lbl] = {
                    "precision": float(report_dict[cls_lbl]["precision"]),
                    "recall": float(report_dict[cls_lbl]["recall"]),
                    "f1-score": float(report_dict[cls_lbl]["f1-score"]),
                    "support": float(report_dict[cls_lbl]["support"]),
                }
            else:
                class_metrics[cls_lbl] = {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0.0}

        return ModelEvaluationReport(
            accuracy=accuracy,
            macro_precision=float(report_dict["macro avg"]["precision"]),
            macro_recall=float(report_dict["macro avg"]["recall"]),
            macro_f1=float(report_dict["macro avg"]["f1-score"]),
            class_metrics=class_metrics,
            confusion_matrix=cm,
        )

    def _save_outputs(self, model: DelayRiskBaselineModel, report: ModelEvaluationReport, features: list[str]) -> None:
        """Serialize baseline model, evaluation metrics, and feature lists."""
        # 1. Save model joblib
        model_path = self.models_dir / self.MODEL_FILE_NAME
        model.save(model_path)

        # 2. Save feature order metadata
        meta = {
            "model_type": "RandomForestClassifier",
            "features": features,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "class_mapping": {
                "0": "Low Delay (<15m)",
                "1": "Medium Delay (15m-60m)",
                "2": "High Delay (>=60m)"
            }
        }
        meta_path = self.models_dir / self.METADATA_FILE_NAME
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Saved feature metadata to %s", meta_path)

        # 3. Save evaluation report
        report_path = self.models_dir / self.REPORT_FILE_NAME
        report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved evaluation report to %s", report_path)


def run_model_pipeline(settings: AppSettings | None = None, sample_size: int = 100_000) -> int:
    """Run model training and evaluation pipeline and return a process exit code."""
    from config import AppSettings as Settings, setup_logging

    resolved_settings = settings or Settings.from_env()
    setup_logging(resolved_settings, logger_name="railway_ai.models")
    
    try:
        pipeline = ModelPipeline(resolved_settings)
        _, report = pipeline.run(sample_size=sample_size)
        logger.info("Model pipeline complete! Accuracy: %.4f | Macro F1: %.4f", report.accuracy, report.macro_f1)
        return 0
    except Exception:
        logger.exception("Model pipeline failed.")
        return 1
