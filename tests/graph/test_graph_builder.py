"""Tests for railway graph construction."""

from __future__ import annotations

import pandas as pd
import pytest

from graph.graph_builder import RailwayGraphBuilder
from graph.metrics import GraphMetricsCalculator


@pytest.fixture
def sample_route_stops() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "train_number": "T1",
                "stop_sequence": 1,
                "station_name": "Alpha",
                "station_code": "AAA",
                "arrives": "Source",
                "departs": "09:00",
                "distance_km": 0.0,
                "record_type": "route_stop",
                "source_file": "test.json",
            },
            {
                "train_number": "T1",
                "stop_sequence": 2,
                "station_name": "Beta",
                "station_code": "BBB",
                "arrives": "10:00",
                "departs": "10:10",
                "distance_km": 50.0,
                "record_type": "route_stop",
                "source_file": "test.json",
            },
            {
                "train_number": "T2",
                "stop_sequence": 1,
                "station_name": "Alpha",
                "station_code": "AAA",
                "arrives": "Source",
                "departs": "08:00",
                "distance_km": 0.0,
                "record_type": "route_stop",
                "source_file": "test.json",
            },
            {
                "train_number": "T2",
                "stop_sequence": 2,
                "station_name": "Beta",
                "station_code": "BBB",
                "arrives": "09:30",
                "departs": "09:40",
                "distance_km": 50.0,
                "record_type": "route_stop",
                "source_file": "test.json",
            },
        ]
    )


def test_graph_builder_creates_nodes_and_edges(sample_route_stops: pd.DataFrame) -> None:
    builder = RailwayGraphBuilder()
    graph, report = builder.build(sample_route_stops)

    assert report.node_count == 2
    assert report.edge_count == 1
    assert report.train_count == 2
    assert graph.has_edge("AAA", "BBB")
    assert graph.edges["AAA", "BBB"]["train_frequency"] == 2
    assert graph.edges["AAA", "BBB"]["distance_km"] == 50.0


def test_metrics_calculator_adds_centrality(sample_route_stops: pd.DataFrame) -> None:
    builder = RailwayGraphBuilder()
    graph, _ = builder.build(sample_route_stops)
    calculator = GraphMetricsCalculator()
    result = calculator.compute(graph)

    assert len(result.node_metrics) == 2
    assert "degree_centrality" in result.node_metrics.columns
    assert "community_id" in result.node_metrics.columns
    assert graph.nodes["AAA"]["pagerank"] > 0
