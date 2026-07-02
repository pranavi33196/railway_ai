"""Build a NetworkX railway graph from route-stop records."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

import networkx as nx
import pandas as pd

from graph.exceptions import GraphError

logger = logging.getLogger(__name__)

TIME_PATTERN = re.compile(r"^(\d{1,2}):(\d{2})$")
NON_TIME_VALUES = {"SOURCE", "DESTINATION", "NA", "N/A", ""}


@dataclass(frozen=True)
class EdgeObservation:
    """Single train traversal between two consecutive stations."""

    source_station: str
    target_station: str
    train_number: str
    distance_km: float
    travel_time_minutes: float | None


@dataclass(frozen=True)
class GraphBuildReport:
    """Summary statistics from graph construction."""

    node_count: int
    edge_count: int
    train_count: int
    route_observation_count: int
    skipped_segments: int


class RailwayGraphBuilder:
    """Construct a directed railway network graph from route-stop data."""

    def __init__(self) -> None:
        self._graph: nx.DiGraph | None = None

    @property
    def graph(self) -> nx.DiGraph:
        if self._graph is None:
            raise GraphError("Graph has not been built yet.")
        return self._graph

    def build(self, route_stops: pd.DataFrame) -> tuple[nx.DiGraph, GraphBuildReport]:
        """Build a directed graph where stations are nodes and route segments are edges."""
        observations, skipped = self._extract_edge_observations(route_stops)
        if not observations:
            raise GraphError("No valid route segments found to build the graph.")

        graph = nx.DiGraph()
        node_names: dict[str, str] = {}

        for _, row in route_stops.iterrows():
            code = row["station_code"]
            name = row["station_name"]
            if code and (code not in node_names or not node_names[code]):
                node_names[code] = name

        for code, name in node_names.items():
            graph.add_node(code, station_name=name)

        edge_groups: dict[tuple[str, str], list[EdgeObservation]] = {}
        for observation in observations:
            key = (observation.source_station, observation.target_station)
            edge_groups.setdefault(key, []).append(observation)

        for (source, target), group in edge_groups.items():
            distances = [item.distance_km for item in group if item.distance_km >= 0]
            travel_times = [
                item.travel_time_minutes
                for item in group
                if item.travel_time_minutes is not None and item.travel_time_minutes >= 0
            ]
            trains = sorted({item.train_number for item in group})
            graph.add_edge(
                source,
                target,
                distance_km=float(sum(distances) / len(distances)) if distances else 0.0,
                travel_time_minutes=float(sum(travel_times) / len(travel_times))
                if travel_times
                else None,
                train_frequency=len(trains),
                trains=trains,
            )

        report = GraphBuildReport(
            node_count=graph.number_of_nodes(),
            edge_count=graph.number_of_edges(),
            train_count=route_stops["train_number"].nunique(),
            route_observation_count=len(observations),
            skipped_segments=skipped,
        )
        self._graph = graph
        logger.info(
            "Built railway graph: %s nodes, %s edges, %s trains",
            report.node_count,
            report.edge_count,
            report.train_count,
        )
        return graph, report

    def _extract_edge_observations(
        self,
        route_stops: pd.DataFrame,
    ) -> tuple[list[EdgeObservation], int]:
        observations: list[EdgeObservation] = []
        skipped = 0

        grouped = route_stops.sort_values(["train_number", "stop_sequence"]).groupby(
            "train_number",
            sort=False,
        )
        for train_number, group in grouped:
            rows = group.reset_index(drop=True)
            for index in range(len(rows) - 1):
                current = rows.iloc[index]
                nxt = rows.iloc[index + 1]
                source = current["station_code"]
                target = nxt["station_code"]
                if source == target:
                    skipped += 1
                    continue

                distance = self._segment_distance(current, nxt)
                travel_time = self._segment_travel_time(current, nxt)
                observations.append(
                    EdgeObservation(
                        source_station=source,
                        target_station=target,
                        train_number=str(train_number),
                        distance_km=distance,
                        travel_time_minutes=travel_time,
                    )
                )
        return observations, skipped

    @staticmethod
    def _segment_distance(current: pd.Series, nxt: pd.Series) -> float:
        current_distance = float(current["distance_km"]) if pd.notna(current["distance_km"]) else 0.0
        next_distance = float(nxt["distance_km"]) if pd.notna(nxt["distance_km"]) else 0.0
        delta = next_distance - current_distance
        if delta > 0:
            return delta
        if next_distance > 0:
            return next_distance
        return 0.0

    @staticmethod
    def _segment_travel_time(current: pd.Series, nxt: pd.Series) -> float | None:
        departure = RailwayGraphBuilder._parse_time(current.get("departs"))
        arrival = RailwayGraphBuilder._parse_time(nxt.get("arrives"))
        if departure is None or arrival is None:
            return None
        delta = arrival - departure
        if delta.total_seconds() < 0:
            delta += timedelta(days=1)
        return delta.total_seconds() / 60.0

    @staticmethod
    def _parse_time(value: object) -> datetime | None:
        if value is None or pd.isna(value):
            return None
        text = str(value).strip().upper()
        if text in NON_TIME_VALUES:
            return None
        match = TIME_PATTERN.match(text)
        if not match:
            return None
        hour, minute = int(match.group(1)), int(match.group(2))
        return datetime(1900, 1, 1, hour, minute)
