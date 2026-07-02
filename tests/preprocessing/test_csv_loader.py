"""Tests for CSVLoader."""

from __future__ import annotations

from pathlib import Path

from preprocessing.csv_loader import CSVLoader


def test_load_railyatri_standardizes_columns(tmp_path: Path) -> None:
    path = tmp_path / "railyatri.csv"
    path.write_text(
        "train_number,train_name,type,run_days,departure,arrival\n"
        "12267,MUMBAI CENTRAL - AHMEDABAD AC Duronto Exp,Duronto,\"M,T,W,T,F,S,S\", 23:25,05:55\n",
        encoding="utf-8",
    )

    frame = CSVLoader().load_railyatri(path)

    assert frame.iloc[0]["train_number"] == "12267"
    assert frame.iloc[0]["record_type"] == "schedule"
    assert frame.iloc[0]["train_type"] == "Duronto"


def test_load_delay_normalizes_train_number(tmp_path: Path) -> None:
    path = tmp_path / "combined_delay.csv"
    path.write_text(
        "date,station_no,station_name,delay,train_no\n"
        "2025-02-08,1,MJ,,961\n"
        "2025-02-12,1,MJ,0,961\n",
        encoding="utf-8",
    )

    frame = CSVLoader().load_delay(path, chunksize=None)

    assert frame.iloc[0]["train_number"] == "00961"
    assert frame.iloc[0]["record_type"] == "delay"
    assert frame.iloc[1]["delay_minutes"] == 0.0
