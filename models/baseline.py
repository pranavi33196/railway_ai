"""Random Forest baseline model for train delay risk prediction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from models.exceptions import ModelTrainingError, ModelError

logger = logging.getLogger(__name__)


class DelayRiskBaselineModel:
    """Wrapper around RandomForestClassifier for delay risk classification."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = 15,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        random_state: int = 42,
    ) -> None:
        """Initialize the Random Forest classifier wrapper."""
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        self.features: list[str] = []
        self._is_trained = False

    @property
    def is_trained(self) -> bool:
        """Return True if the model has been fitted."""
        return self._is_trained

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> DelayRiskBaselineModel:
        """Train the Random Forest classifier.

        Args:
            X: DataFrame of feature vectors.
            y: Target delay risk labels (0 = Low, 1 = Medium, 2 = High).
        """
        logger.info("Training Random Forest model on %s samples with %s features", len(X), X.shape[1])
        self.features = list(X.columns)

        try:
            self.classifier.fit(X, y)
            self._is_trained = True
            logger.info("Baseline model training completed successfully.")
        except Exception as exc:
            raise ModelTrainingError("Failed to train the RandomForest classifier.") from exc

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict delay risk class labels for inputs.

        Args:
            X: DataFrame of feature vectors.
        """
        if not self._is_trained:
            raise ModelError("Cannot predict; model has not been trained.")
        X_aligned = self._align_features(X)
        return self.classifier.predict(X_aligned)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict delay risk class probabilities for inputs.

        Args:
            X: DataFrame of feature vectors.
        """
        if not self._is_trained:
            raise ModelError("Cannot predict probabilities; model has not been trained.")
        X_aligned = self._align_features(X)
        return self.classifier.predict_proba(X_aligned)

    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure input DataFrame matches training feature columns exactly."""
        missing = [col for col in self.features if col not in X.columns]
        if missing:
            logger.debug("Feature alignment: filling missing columns with 0: %s", missing)
        
        # Create a copy and fill missing columns with 0.0
        X_aligned = X.copy()
        for col in missing:
            X_aligned[col] = 0.0
            
        # Reorder and keep only trained features
        return X_aligned[self.features]

    def save(self, file_path: Path | str) -> Path:
        """Save the trained model wrapper to a joblib file.

        Args:
            file_path: Path where the model should be saved.
        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(self, path)
            logger.info("Saved model to %s", path)
            return path
        except Exception as exc:
            raise ModelError(f"Failed to save model to {path}") from exc

    @classmethod
    def load(cls, file_path: Path | str) -> DelayRiskBaselineModel:
        """Load a saved model wrapper from a joblib file.

        Args:
            file_path: Path to the joblib file.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        try:
            model = joblib.load(path)
            if not isinstance(model, cls):
                raise ModelError(f"Loaded object is not of type {cls.__name__}")
            logger.info("Loaded model from %s (Trained: %s)", path, model.is_trained)
            return model
        except Exception as exc:
            if isinstance(exc, (FileNotFoundError, ModelError)):
                raise
            raise ModelError(f"Failed to load model from {path}") from exc
