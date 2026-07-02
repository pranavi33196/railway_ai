"""Parser for JSON railway train schedule datasets."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from preprocessing.exceptions import DatasetParseError

logger = logging.getLogger(__name__)

DAY_COLUMNS = ("runs_sun", "runs_mon", "runs_tue", "runs_wed", "runs_thu", "runs_fri", "runs_sat")
DAY_KEYS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")
DISTANCE_PATTERN = re.compile(r"([\d.]+)")


class JSONParser:
    """Parse railway JSON datasets into flattened route-stop records."""

    def __init__(self, train_category: str | None = None) -> None:
        self.train_category = train_category

    def parse_file(self, path: Path) -> pd.DataFrame:
        """Load and flatten a JSON train schedule file."""
        logger.info("Parsing JSON dataset: %s", path)
        try:
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetParseError(f"Failed to parse JSON file: {path}") from exc

        if not isinstance(payload, list):
            raise DatasetParseError(f"Expected a JSON array in {path}")

        category = self.train_category or self._infer_category(path)
        records = [record for item in payload for record in self._flatten_train(item, category, path.name)]
        frame = pd.DataFrame(records)
        logger.info("Parsed %s rows from %s", len(frame), path.name)
        return frame

    @staticmethod
    def _infer_category(path: Path) -> str:
        stem = path.stem.upper()
        if "SF" in stem:
            return "SUPERFAST"
        if "PASS" in stem:
            return "PASSENGER"
        if "EXP" in stem:
            return "EXPRESS"
        return "UNKNOWN"

    def _flatten_train(self, train: dict[str, Any], category: str, source_file: str) -> list[dict[str, Any]]:
        train_number = self._normalize_train_number(train.get("trainNumber"))
        train_name = str(train.get("trainName", "")).strip()
        route = str(train.get("route", "")).strip()
        running_days = train.get("runningDays") or {}

        base: dict[str, Any] = {
            "record_type": "route_stop",
            "source_file": source_file,
            "train_category": category,
            "train_number": train_number,
            "train_name": train_name,
            "route": route,
        }
        for column, day_key in zip(DAY_COLUMNS, DAY_KEYS, strict=True):
            base[column] = bool(running_days.get(day_key, False))

        stops = train.get("trainRoute") or []
        if not stops:
            return [base]

        rows: list[dict[str, Any]] = []
        for stop in stops:
            station_name, station_code = self._split_station(str(stop.get("stationName", "")))
            row = {
                **base,
                "stop_sequence": self._to_int(stop.get("sno")),
                "station_name": station_name,
                "station_code": station_code,
                "arrives": str(stop.get("arrives", "")).strip(),
                "departs": str(stop.get("departs", "")).strip(),
                "distance_km": self._parse_distance(stop.get("distance")),
                "route_day": self._to_int(stop.get("day")),
            }
            rows.append(row)
        return rows

    @staticmethod
    def _normalize_train_number(value: Any) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        text = str(value).strip()
        if not text:
            return ""
        if text.isdigit():
            return text.zfill(5)
        return text

    @staticmethod
    def _split_station(raw: str) -> tuple[str, str]:
        text = raw.strip()
        if " - " in text:
            name, code = text.rsplit(" - ", 1)
            return name.strip(), code.strip()
        return text, ""

    @staticmethod
    def _parse_distance(value: Any) -> float | None:
        if value is None:
            return None
        match = DISTANCE_PATTERN.search(str(value))
        if not match:
            return None
        return float(match.group(1))

    @staticmethod
    def _to_int(value: Any) -> int | None:
        if value is None or value == "":
            return None
        try:
            return int(str(value).strip())
        except ValueError:
            return None
