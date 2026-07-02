"""Extract route-based station features such as train frequency."""

from __future__ import annotations

import logging

import pandas as pd

from graph.data_source import RouteDataSource

logger = logging.getLogger(__name__)


class RouteFeatureExtractor:
    """Compute train frequency per station from route-stop records."""

    def __init__(self, data_source: RouteDataSource) -> None:
        self.data_source = data_source

    def extract(self) -> pd.DataFrame:
        """Count distinct trains serving each station."""
        route_stops = self.data_source.load_route_stops()
        frequency = (
            route_stops.groupby("station_code")["train_number"]
            .nunique()
            .reset_index(name="train_frequency")
            .sort_values("station_code")
            .reset_index(drop=True)
        )
        logger.info("Extracted train frequency for %s stations", len(frequency))
        return frequency
