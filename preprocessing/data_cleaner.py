"""Data cleaning operations for railway datasets."""

from __future__ import annotations

import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)

WHITESPACE_PATTERN = re.compile(r"\s+")


class DataCleaner:
    """Clean and standardize railway dataset columns."""

    TEXT_COLUMNS = (
        "train_name",
        "route",
        "train_category",
        "train_type",
        "station_name",
        "station_code",
        "arrives",
        "departs",
        "run_days",
        "departure_time",
        "arrival_time",
        "source_file",
        "record_type",
    )

    def clean(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply standard cleaning transformations."""
        if frame.empty:
            return frame

        cleaned = frame.copy()
        cleaned.columns = [str(column).strip().lower() for column in cleaned.columns]

        if "train_number" in cleaned.columns:
            cleaned["train_number"] = cleaned["train_number"].apply(self._normalize_train_number)

        for column in self.TEXT_COLUMNS:
            if column in cleaned.columns:
                cleaned[column] = cleaned[column].astype(str).str.strip()
                cleaned[column] = cleaned[column].replace({"nan": "", "None": ""})
                cleaned[column] = cleaned[column].apply(self._collapse_whitespace)

        if "station_code" in cleaned.columns:
            cleaned["station_code"] = cleaned["station_code"].str.upper()

        if "train_category" in cleaned.columns:
            cleaned["train_category"] = cleaned["train_category"].str.upper()

        if "train_type" in cleaned.columns:
            cleaned["train_type"] = cleaned["train_type"].str.title()

        numeric_columns = ("distance_km", "delay_minutes", "stop_sequence", "route_day", "station_number")
        for column in numeric_columns:
            if column in cleaned.columns:
                cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

        if "observation_date" in cleaned.columns:
            cleaned["observation_date"] = pd.to_datetime(cleaned["observation_date"], errors="coerce")

        cleaned = cleaned.dropna(how="all")
        logger.info("Cleaned dataset shape: %s", cleaned.shape)
        return cleaned.reset_index(drop=True)

    @staticmethod
    def _normalize_train_number(value: object) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return ""
        if text.endswith(".0"):
            text = text[:-2]
        if text.isdigit():
            return text.zfill(5)
        return text

    @staticmethod
    def _collapse_whitespace(value: str) -> str:
        if not value:
            return value
        return WHITESPACE_PATTERN.sub(" ", value).strip()
