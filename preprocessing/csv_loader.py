"""CSV loaders for railway delay and schedule datasets."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from preprocessing.exceptions import DatasetParseError

logger = logging.getLogger(__name__)

RAILYATRI_COLUMN_MAP = {
    "train_number": "train_number",
    "train_name": "train_name",
    "type": "train_type",
    "run_days": "run_days",
    "departure": "departure_time",
    "arrival": "arrival_time",
}

DELAY_COLUMN_MAP = {
    "date": "observation_date",
    "station_no": "station_number",
    "station_name": "station_code",
    "delay": "delay_minutes",
    "train_no": "train_number",
}


class CSVLoader:
    """Load and standardize CSV railway datasets."""

    def load_railyatri(self, path: Path) -> pd.DataFrame:
        """Load RailYatri schedule CSV into a standardized schedule frame."""
        logger.info("Loading RailYatri CSV: %s", path)
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as exc:
            raise DatasetParseError(f"Failed to read CSV file: {path}") from exc

        frame = frame.rename(columns=RAILYATRI_COLUMN_MAP)
        frame["record_type"] = "schedule"
        frame["source_file"] = path.name
        frame["train_number"] = frame["train_number"].apply(self._normalize_train_number)
        for column in ("train_name", "train_type", "run_days", "departure_time", "arrival_time"):
            if column in frame.columns:
                frame[column] = frame[column].astype(str).str.strip()
        logger.info("Loaded %s schedule rows from %s", len(frame), path.name)
        return frame

    def load_delay(self, path: Path, chunksize: int | None = 100_000) -> pd.DataFrame:
        """Load delay CSV, optionally using chunked reads for large files."""
        logger.info("Loading delay CSV: %s", path)
        try:
            if chunksize is None:
                frame = pd.read_csv(path)
            else:
                chunks = []
                for chunk in pd.read_csv(path, chunksize=chunksize):
                    chunks.append(self._standardize_delay_chunk(chunk, path.name))
                if not chunks:
                    return pd.DataFrame()
                frame = pd.concat(chunks, ignore_index=True)
                logger.info("Loaded %s delay rows from %s", len(frame), path.name)
                return frame
        except (OSError, pd.errors.ParserError) as exc:
            raise DatasetParseError(f"Failed to read CSV file: {path}") from exc

        return self._standardize_delay_chunk(frame, path.name)

    def _standardize_delay_chunk(self, frame: pd.DataFrame, source_file: str) -> pd.DataFrame:
        chunk = frame.rename(columns=DELAY_COLUMN_MAP)
        chunk["record_type"] = "delay"
        chunk["source_file"] = source_file
        chunk["train_number"] = chunk["train_number"].apply(self._normalize_train_number)
        chunk["observation_date"] = pd.to_datetime(chunk["observation_date"], errors="coerce")
        chunk["station_number"] = pd.to_numeric(chunk["station_number"], errors="coerce")
        chunk["delay_minutes"] = pd.to_numeric(chunk["delay_minutes"], errors="coerce")
        chunk["station_code"] = chunk["station_code"].astype(str).str.strip().str.upper()
        return chunk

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
