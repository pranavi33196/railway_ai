"""Tests for station feature engineering."""

from __future__ import annotations

import pandas as pd

from features.feature_normalizer import StationFeatureNormalizer
from features.neighbor_features import NeighborFeatureCalculator


def test_neighbor_feature_calculator(tmp_path) -> None:
    graph_dir = tmp_path / "graph"
    graph_dir.mkdir()

    node_metrics = pd.DataFrame(
        [
            {
                "station_code": "AAA",
                "station_name": "Alpha",
                "degree_centrality": 0.5,
                "betweenness_centrality": 0.1,
                "closeness_centrality": 0.2,
                "pagerank": 0.3,
                "community_id": 0,
            },
            {
                "station_code": "BBB",
                "station_name": "Beta",
                "degree_centrality": 0.4,
                "betweenness_centrality": 0.2,
                "closeness_centrality": 0.3,
                "pagerank": 0.2,
                "community_id": 0,
            },
            {
                "station_code": "CCC",
                "station_name": "Gamma",
                "degree_centrality": 0.2,
                "betweenness_centrality": 0.0,
                "closeness_centrality": 0.1,
                "pagerank": 0.1,
                "community_id": 1,
            },
        ]
    )
    edges = pd.DataFrame(
        [
            {
                "source_station": "AAA",
                "target_station": "BBB",
                "distance_km": 10.0,
                "travel_time_minutes": 15.0,
                "train_frequency": 4,
            },
            {
                "source_station": "BBB",
                "target_station": "CCC",
                "distance_km": 20.0,
                "travel_time_minutes": 25.0,
                "train_frequency": 2,
            },
        ]
    )
    edges.to_csv(graph_dir / "edge_list.csv", index=False)

    calculator = NeighborFeatureCalculator(graph_dir)
    result = calculator.compute(node_metrics)

    aaa = result[result["station_code"] == "AAA"].iloc[0]
    bbb = result[result["station_code"] == "BBB"].iloc[0]

    assert aaa["neighbor_count"] == 1
    assert bbb["neighbor_count"] == 2
    assert aaa["avg_neighbor_degree_centrality"] == 0.4
    assert bbb["avg_edge_train_frequency"] == 3.0


def test_station_feature_normalizer_adds_scaled_columns() -> None:
    frame = pd.DataFrame(
        {
            "station_code": ["AAA", "BBB"],
            "station_name": ["Alpha", "Beta"],
            "avg_delay": [0.0, 100.0],
            "train_frequency": [1.0, 3.0],
            "community_id": [0, 1],
        }
    )
    normalizer = StationFeatureNormalizer()
    normalized, report = normalizer.normalize(frame)

    assert "avg_delay_normalized" in normalized.columns
    assert normalized.loc[0, "avg_delay_normalized"] == 0.0
    assert normalized.loc[1, "avg_delay_normalized"] == 1.0
    assert report.method == "min_max"
