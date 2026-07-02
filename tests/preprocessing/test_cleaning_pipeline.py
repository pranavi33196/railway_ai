"""Tests for cleaning, missing values, deduplication, and normalization."""

from __future__ import annotations

import pandas as pd

from preprocessing.data_cleaner import DataCleaner
from preprocessing.duplicate_remover import DuplicateRemover
from preprocessing.feature_normalizer import FeatureNormalizer
from preprocessing.missing_value_handler import MissingValueHandler


def test_data_cleaner_normalizes_train_numbers() -> None:
    frame = pd.DataFrame(
        {
            "train_number": [961, "12267"],
            "train_name": ["  Valley Queen ", "Punjab Mail"],
            "record_type": ["route_stop", "route_stop"],
        }
    )

    cleaned = DataCleaner().clean(frame)

    assert cleaned.iloc[0]["train_number"] == "00961"
    assert cleaned.iloc[0]["train_name"] == "Valley Queen"


def test_missing_value_handler_fills_by_type() -> None:
    frame = pd.DataFrame(
        {
            "delay_minutes": [None, 5.0],
            "station_name": [None, "NAGPUR"],
            "runs_mon": [None, True],
            "record_type": ["delay", "delay"],
        }
    )

    handled = MissingValueHandler().handle(frame)

    assert handled.iloc[0]["delay_minutes"] == 0
    assert handled.iloc[0]["station_name"] == "Unknown"
    assert handled.iloc[0]["runs_mon"] is False


def test_duplicate_remover_uses_record_type_keys() -> None:
    frame = pd.DataFrame(
        {
            "record_type": ["delay", "delay", "schedule"],
            "train_number": ["00961", "00961", "12267"],
            "observation_date": ["2025-02-08", "2025-02-08", None],
            "station_number": [1, 1, None],
            "station_code": ["MJ", "MJ", None],
            "train_name": [None, None, "Duronto"],
            "departure_time": [None, None, "23:25"],
            "arrival_time": [None, None, "05:55"],
        }
    )

    deduped = DuplicateRemover().remove(frame)

    assert len(deduped) == 2


def test_feature_normalizer_scales_numeric_columns() -> None:
    frame = pd.DataFrame({"distance_km": [0.0, 50.0, 100.0], "record_type": ["route_stop"] * 3})

    normalized, report = FeatureNormalizer().normalize(frame)

    assert "distance_km_normalized" in normalized.columns
    assert normalized.iloc[0]["distance_km_normalized"] == 0.0
    assert normalized.iloc[-1]["distance_km_normalized"] == 1.0
    assert report.columns == ["distance_km"]
