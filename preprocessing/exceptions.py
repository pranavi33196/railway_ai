"""Custom exceptions for the data preprocessing pipeline."""


class PreprocessingError(Exception):
    """Base exception for preprocessing failures."""


class DatasetDiscoveryError(PreprocessingError):
    """Raised when no datasets can be discovered in configured directories."""


class DatasetParseError(PreprocessingError):
    """Raised when a dataset file cannot be parsed."""


class PipelineError(PreprocessingError):
    """Raised when the data pipeline fails during execution."""
