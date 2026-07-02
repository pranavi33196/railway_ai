"""Assemble the complete station feature matrix."""

from __future__ import annotations

import logging

import pandas as pd

from config.settings import AppSettings
from features.delay_features import DelayFeatureExtractor
from features.graph_features import GraphFeatureLoader
from features.neighbor_features import NeighborFeatureCalculator
from features.route_features import RouteFeatureExtractor
from graph.data_source import RouteDataSource

logger = logging.getLogger(__name__)


class StationFeatureBuilder:
    """Merge delay, route, graph, and neighbor features into one matrix."""

    DELAY_FILL_COLUMNS = (
        "historical_delay_count",
        "historical_delay_total",
        "avg_delay",
        "delay_variance",
    )

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.delay_extractor = DelayFeatureExtractor(settings.processed_dir)
        self.graph_loader = GraphFeatureLoader(settings.graph_dir)
        self.route_extractor = RouteFeatureExtractor(RouteDataSource(settings))
        self.neighbor_calculator = NeighborFeatureCalculator(settings.graph_dir)

    def build(self) -> pd.DataFrame:
        """Build the raw station feature matrix."""
        graph_features = self.graph_loader.load()
        delay_features = self.delay_extractor.extract()
        route_features = self.route_extractor.extract()
        neighbor_features = self.neighbor_calculator.compute(graph_features)

        matrix = graph_features.merge(delay_features, on="station_code", how="left")
        matrix = matrix.merge(route_features, on="station_code", how="left")
        matrix = matrix.merge(neighbor_features, on="station_code", how="left")

        for column in self.DELAY_FILL_COLUMNS:
            if column in matrix.columns:
                matrix[column] = matrix[column].fillna(0.0)

        matrix["train_frequency"] = matrix["train_frequency"].fillna(0.0).astype(float)
        matrix["neighbor_count"] = matrix["neighbor_count"].fillna(0.0).astype(float)

        neighbor_columns = [
            column
            for column in neighbor_features.columns
            if column != "station_code" and column in matrix.columns
        ]
        for column in neighbor_columns:
            matrix[column] = matrix[column].fillna(0.0)

        ordered_columns = [
            "station_code",
            "station_name",
            "historical_delay_count",
            "historical_delay_total",
            "avg_delay",
            "delay_variance",
            "train_frequency",
            "degree_centrality",
            "betweenness_centrality",
            "closeness_centrality",
            "pagerank",
            "community_id",
            "neighbor_count",
            "avg_neighbor_degree_centrality",
            "avg_neighbor_betweenness",
            "avg_neighbor_closeness",
            "avg_neighbor_pagerank",
            "avg_edge_train_frequency",
            "avg_edge_distance_km",
        ]
        matrix = matrix[ordered_columns].sort_values("station_code").reset_index(drop=True)
        logger.info("Built station feature matrix with %s stations and %s features", len(matrix), len(ordered_columns) - 2)
        return matrix
