"""Compute neighbor-based station statistics from the railway graph."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from features.exceptions import FeatureError

logger = logging.getLogger(__name__)


class NeighborFeatureCalculator:
    """Derive neighbor statistics using edge list and node metrics."""

    EDGE_LIST_NAME = "edge_list.csv"

    METRIC_COLUMNS = (
        "degree_centrality",
        "betweenness_centrality",
        "closeness_centrality",
        "pagerank",
    )

    def __init__(self, graph_dir: Path) -> None:
        self.graph_dir = graph_dir

    @property
    def edge_list_path(self) -> Path:
        return self.graph_dir / self.EDGE_LIST_NAME

    def compute(self, node_metrics: pd.DataFrame) -> pd.DataFrame:
        """Compute undirected neighbor statistics for each station."""
        if not self.edge_list_path.exists():
            raise FeatureError(
                f"Edge list not found: {self.edge_list_path}. Run Phase 3 pipeline first."
            )

        edges = pd.read_csv(self.edge_list_path)
        metrics = node_metrics.set_index("station_code")

        outgoing = edges.rename(
            columns={
                "source_station": "station_code",
                "target_station": "neighbor_code",
            }
        )
        incoming = edges.rename(
            columns={
                "target_station": "station_code",
                "source_station": "neighbor_code",
            }
        )
        adjacency = pd.concat([outgoing, incoming], ignore_index=True)
        adjacency = adjacency[adjacency["station_code"] != adjacency["neighbor_code"]]

        for column in self.METRIC_COLUMNS:
            adjacency[f"neighbor_{column}"] = adjacency["neighbor_code"].map(metrics[column])

        grouped = adjacency.groupby("station_code")
        result = grouped.agg(
            neighbor_count=("neighbor_code", "nunique"),
            avg_neighbor_degree_centrality=("neighbor_degree_centrality", "mean"),
            avg_neighbor_betweenness=("neighbor_betweenness_centrality", "mean"),
            avg_neighbor_closeness=("neighbor_closeness_centrality", "mean"),
            avg_neighbor_pagerank=("neighbor_pagerank", "mean"),
            avg_edge_train_frequency=("train_frequency", "mean"),
            avg_edge_distance_km=("distance_km", "mean"),
        ).reset_index()

        logger.info("Computed neighbor statistics for %s stations", len(result))
        return result.sort_values("station_code").reset_index(drop=True)
