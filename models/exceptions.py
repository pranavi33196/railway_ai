"""Custom exceptions for the models package."""

from __future__ import annotations


class ModelError(Exception):
    """Base exception for all model-related errors."""


class ModelTrainingError(ModelError):
    """Raised when model training fails."""


class ModelDataError(ModelError):
    """Raised when there is an issue with input data or feature formatting."""
