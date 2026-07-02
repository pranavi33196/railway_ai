"""Tests for the machine learning models and pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.baseline import DelayRiskBaselineModel
from models.exceptions import ModelError
from models.pipeline import ModelPipeline


def test_delay_risk_baseline_model_fit_and_predict() -> None:
    """Test that the baseline model can be trained and yields expected predictions."""
    X = pd.DataFrame(
        {
            "feature_1": [0.1, 0.9, 0.4, 0.8],
            "feature_2": [1.0, 0.0, 0.5, 0.2],
        }
    )
    y = np.array([0, 2, 1, 2])

    model = DelayRiskBaselineModel(n_estimators=10, random_state=42)
    assert not model.is_trained

    model.fit(X, y)
    assert model.is_trained
    assert list(model.features) == ["feature_1", "feature_2"]

    preds = model.predict(X)
    assert len(preds) == 4
    assert np.all(np.isin(preds, [0, 1, 2]))

    probs = model.predict_proba(X)
    assert probs.shape == (4, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_delay_risk_baseline_model_alignment() -> None:
    """Test that the model aligns input features during prediction."""
    X_train = pd.DataFrame(
        {
            "feature_1": [0.1, 0.9],
            "feature_2": [1.0, 0.0],
        }
    )
    y_train = np.array([0, 2])

    model = DelayRiskBaselineModel(n_estimators=5, random_state=42)
    model.fit(X_train, y_train)

    # Input has features in a different order and has a missing feature
    X_test = pd.DataFrame(
        {
            "feature_2": [0.5],
        }
    )
    # This should align without raising an error (feature_1 filled with 0.0)
    preds = model.predict(X_test)
    assert len(preds) == 1


def test_delay_risk_baseline_model_serialization(tmp_path: Path) -> None:
    """Test that the model can be successfully saved and loaded."""
    X = pd.DataFrame({"feature_1": [0.1, 0.9]})
    y = np.array([0, 2])

    model = DelayRiskBaselineModel(n_estimators=5, random_state=42)
    model.fit(X, y)

    model_path = tmp_path / "test_model.joblib"
    model.save(model_path)
    assert model_path.exists()

    loaded_model = DelayRiskBaselineModel.load(model_path)
    assert loaded_model.is_trained
    assert loaded_model.features == ["feature_1"]

    preds = loaded_model.predict(X)
    assert len(preds) == 2


def test_parse_time_to_minutes() -> None:
    """Test that helper parses time strings to minutes from midnight correctly."""
    assert ModelPipeline._parse_time_to_minutes("00:00") == 0.0
    assert ModelPipeline._parse_time_to_minutes("01:30") == 90.0
    assert ModelPipeline._parse_time_to_minutes("12:00") == 720.0
    assert ModelPipeline._parse_time_to_minutes("23:59") == 1439.0
    assert ModelPipeline._parse_time_to_minutes("Source") == 0.0
    assert ModelPipeline._parse_time_to_minutes("Destination") == 0.0
    assert ModelPipeline._parse_time_to_minutes(None) == 0.0
    assert ModelPipeline._parse_time_to_minutes(float("nan")) == 0.0
    assert ModelPipeline._parse_time_to_minutes("invalid-format") == 0.0
