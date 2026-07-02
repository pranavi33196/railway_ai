"""Tests for JSONParser."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from preprocessing.json_parser import JSONParser


def test_parse_file_flattens_train_route(tmp_path: Path) -> None:
    payload = [
        {
            "trainNumber": "00961",
            "trainName": "VALLEY QUEEN SPL",
            "route": "MARWAR JN to KHAMIL GHAT",
            "runningDays": {"SUN": True, "MON": False, "TUE": False, "WED": True, "THU": True, "FRI": False, "SAT": True},
            "trainRoute": [
                {
                    "sno": "1",
                    "stationName": "MARWAR JN - MJ",
                    "arrives": "Source",
                    "departs": "09:45",
                    "distance": "0 kms",
                    "day": "1",
                },
                {
                    "sno": "2",
                    "stationName": "PHULAD - FLD",
                    "arrives": "11:00",
                    "departs": "11:15",
                    "distance": "25 kms",
                    "day": "1",
                },
            ],
        }
    ]
    path = tmp_path / "EXP-TRAINS.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame = JSONParser(train_category="EXPRESS").parse_file(path)

    assert len(frame) == 2
    assert frame.iloc[0]["train_number"] == "00961"
    assert frame.iloc[0]["station_code"] == "MJ"
    assert frame.iloc[1]["distance_km"] == 25.0
    assert frame.iloc[0]["record_type"] == "route_stop"
    assert frame.iloc[0]["train_category"] == "EXPRESS"
    assert bool(frame.iloc[0]["runs_sun"]) is True
    assert bool(frame.iloc[0]["runs_mon"]) is False
