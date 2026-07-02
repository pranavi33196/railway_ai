"""Export railway graph artifacts and statistics."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from graph.graph_builder import GraphBuildReport
from graph.metrics import GraphMetricsResult
from utils.paths import ensure_directories

logger = logging.getLogger(__name__)


class GraphExporter:
    """Persist graph structures, metrics, and summary statistics."""

    GRAPHML_NAME = "railway_graph.graphml"
    NODE_METRICS_NAME = "node_metrics.csv"
    EDGE_LIST_NAME = "edge_list.csv"
    STATISTICS_NAME = "graph_statistics.json"

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def export_all(
        self,
        graph: nx.DiGraph,
        build_report: GraphBuildReport,
        metrics_result: GraphMetricsResult,
    ) -> list[Path]:
        """Export graph files and return saved paths."""
        ensure_directories(self.output_dir)
        saved: list[Path] = []

        graph_path = self.output_dir / self.GRAPHML_NAME
        serializable = self._prepare_graph_for_export(graph)
        nx.write_graphml(serializable, graph_path)
        saved.append(graph_path)
        logger.info("Saved graph: %s", graph_path)

        node_metrics_path = self.output_dir / self.NODE_METRICS_NAME
        metrics_result.node_metrics.to_csv(node_metrics_path, index=False)
        saved.append(node_metrics_path)
        logger.info("Saved node metrics: %s", node_metrics_path)

        edge_list_path = self.output_dir / self.EDGE_LIST_NAME
        edge_frame = self._edge_dataframe(graph)
        edge_frame.to_csv(edge_list_path, index=False)
        saved.append(edge_list_path)
        logger.info("Saved edge list: %s", edge_list_path)

        stats_path = self.output_dir / self.STATISTICS_NAME
        stats = self._build_statistics(graph, build_report, metrics_result)
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        saved.append(stats_path)
        logger.info("Saved graph statistics: %s", stats_path)
        return saved

    @staticmethod
    def _prepare_graph_for_export(graph: nx.DiGraph) -> nx.DiGraph:
        export_graph = graph.copy()
        for _, _, data in export_graph.edges(data=True):
            trains = data.get("trains", [])
            data["trains"] = ",".join(trains) if trains else ""
            if data.get("travel_time_minutes") is None:
                data["travel_time_minutes"] = -1.0
        return export_graph

    @staticmethod
    def _edge_dataframe(graph: nx.DiGraph) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for source, target, data in graph.edges(data=True):
            rows.append(
                {
                    "source_station": source,
                    "target_station": target,
                    "distance_km": data.get("distance_km", 0.0),
                    "travel_time_minutes": data.get("travel_time_minutes"),
                    "train_frequency": data.get("train_frequency", 0),
                }
            )
        return pd.DataFrame(rows).sort_values(["source_station", "target_station"]).reset_index(drop=True)

    @staticmethod
    def _build_statistics(
        graph: nx.DiGraph,
        build_report: GraphBuildReport,
        metrics_result: GraphMetricsResult,
    ) -> dict[str, Any]:
        undirected = graph.to_undirected()
        density = nx.density(undirected) if undirected.number_of_nodes() > 1 else 0.0
        components = nx.number_connected_components(undirected)

        edge_distances = [
            data.get("distance_km", 0.0)
            for _, _, data in graph.edges(data=True)
            if data.get("distance_km") is not None
        ]
        edge_frequencies = [data.get("train_frequency", 0) for _, _, data in graph.edges(data=True)]

        return {
            "build_report": asdict(build_report),
            "graph_summary": {
                "directed_nodes": graph.number_of_nodes(),
                "directed_edges": graph.number_of_edges(),
                "undirected_density": density,
                "connected_components": components,
                "is_strongly_connected": nx.is_strongly_connected(graph)
                if graph.number_of_nodes() > 0
                else False,
            },
            "edge_statistics": {
                "avg_distance_km": float(sum(edge_distances) / len(edge_distances))
                if edge_distances
                else 0.0,
                "max_distance_km": float(max(edge_distances)) if edge_distances else 0.0,
                "avg_train_frequency": float(sum(edge_frequencies) / len(edge_frequencies))
                if edge_frequencies
                else 0.0,
                "max_train_frequency": int(max(edge_frequencies)) if edge_frequencies else 0,
            },
            "community_detection": {
                "algorithm": metrics_result.algorithm,
                "community_count": metrics_result.community_count,
                "modularity": metrics_result.modularity,
            },
            "centrality_summary": {
                column: {
                    "min": float(metrics_result.node_metrics[column].min()),
                    "max": float(metrics_result.node_metrics[column].max()),
                    "mean": float(metrics_result.node_metrics[column].mean()),
                }
                for column in (
                    "degree_centrality",
                    "betweenness_centrality",
                    "closeness_centrality",
                    "pagerank",
                )
            },
            "warnings": metrics_result.warnings,
        }
