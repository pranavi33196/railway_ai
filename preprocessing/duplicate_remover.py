"""Duplicate record detection and removal."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class DuplicateRemover:
    """Remove duplicate rows using record-type-specific keys."""

    ROUTE_STOP_KEYS = (
        "record_type",
        "train_number",
        "stop_sequence",
        "station_name",
        "station_code",
    )
    SCHEDULE_KEYS = ("record_type", "train_number", "train_name", "departure_time", "arrival_time")
    DELAY_KEYS = (
        "record_type",
        "train_number",
        "observation_date",
        "station_number",
        "station_code",
    )

    def remove(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate rows, preserving the first occurrence."""
        if frame.empty or "record_type" not in frame.columns:
            before = len(frame)
            deduped = frame.drop_duplicates().reset_index(drop=True)
            removed = before - len(deduped)
            if removed:
                logger.info("Removed %s exact duplicate rows", removed)
            return deduped

        parts: list[pd.DataFrame] = []
        for record_type, subset in frame.groupby("record_type", dropna=False):
            keys = self._keys_for_record_type(str(record_type), subset.columns)
            before = len(subset)
            deduped = subset.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
            removed = before - len(deduped)
            if removed:
                logger.info("Removed %s duplicates for record_type=%s", removed, record_type)
            parts.append(deduped)

        return pd.concat(parts, ignore_index=True, sort=False)

    def _keys_for_record_type(self, record_type: str, columns: pd.Index) -> list[str]:
        if record_type == "route_stop":
            keys = self.ROUTE_STOP_KEYS
        elif record_type == "schedule":
            keys = self.SCHEDULE_KEYS
        elif record_type == "delay":
            keys = self.DELAY_KEYS
        else:
            keys = tuple(columns)

        return [key for key in keys if key in columns]
