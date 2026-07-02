"""Compute graph centrality metrics and community structure."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import networkx as nx
import pandas as pd

from graph.exceptions import GraphError

logger = logging.getLogger(__name__)


@dataclass
class GraphMetricsResult:
    """Container for node metrics and community assignments."""

    node_metrics: pd.DataFrame
    communities: dict[str, int]
    community_count: int
    algorithm: str
    modularity: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["node_metrics"] = self.node_metrics.to_dict(orient="records")
        return payload


class GraphMetricsCalculator:
    """Calculate centrality and community metrics for a railway graph."""

    def compute(self, graph: nx.DiGraph) -> GraphMetricsResult:
        """Compute all required graph metrics and store them on nodes."""
        if graph.number_of_nodes() == 0:
            raise GraphError("Cannot compute metrics for an empty graph.")

        warnings: list[str] = []
        undirected = graph.to_undirected()

        logger.info("Computing degree centrality")
        degree = nx.degree_centrality(undirected)

        logger.info("Computing betweenness centrality")
        if undirected.number_of_nodes() > 5000:
            betweenness = nx.betweenness_centrality(undirected, k=min(500, undirected.number_of_nodes()))
            warnings.append("Betweenness centrality computed with k-sample approximation.")
        else:
            betweenness = nx.betweenness_centrality(undirected)

        logger.info("Computing closeness centrality")
        closeness = nx.closeness_centrality(undirected)

        logger.info("Computing PageRank")
        pagerank = nx.pagerank(graph, alpha=0.85)

        logger.info("Detecting communities")
        communities, algorithm, modularity = self._detect_communities(undirected)

        rows: list[dict[str, Any]] = []
        for node in graph.nodes:
            station_name = graph.nodes[node].get("station_name", "")
            community_id = communities.get(node, -1)
            graph.nodes[node]["degree_centrality"] = degree.get(node, 0.0)
            graph.nodes[node]["betweenness_centrality"] = betweenness.get(node, 0.0)
            graph.nodes[node]["closeness_centrality"] = closeness.get(node, 0.0)
            graph.nodes[node]["pagerank"] = pagerank.get(node, 0.0)
            graph.nodes[node]["community_id"] = community_id
            rows.append(
                {
                    "station_code": node,
                    "station_name": station_name,
                    "degree_centrality": degree.get(node, 0.0),
                    "betweenness_centrality": betweenness.get(node, 0.0),
                    "closeness_centrality": closeness.get(node, 0.0),
                    "pagerank": pagerank.get(node, 0.0),
                    "community_id": community_id,
                }
            )

        node_metrics = pd.DataFrame(rows).sort_values("station_code").reset_index(drop=True)
        community_count = len(set(communities.values()))
        logger.info("Computed metrics for %s nodes across %s communities", len(node_metrics), community_count)

        return GraphMetricsResult(
            node_metrics=node_metrics,
            communities=communities,
            community_count=community_count,
            algorithm=algorithm,
            modularity=modularity,
            warnings=warnings,
        )

    @staticmethod
    def _detect_communities(graph: nx.Graph) -> tuple[dict[str, int], str, float | None]:
        if graph.number_of_edges() == 0:
            return {node: 0 for node in graph.nodes}, "singleton", None

        if graph.number_of_nodes() <= 10000:
            communities = list(nx.community.greedy_modularity_communities(graph))
            algorithm = "greedy_modularity"
        else:
            communities = list(nx.community.louvain_communities(graph, seed=42))
            algorithm = "louvain"

        assignments: dict[str, int] = {}
        for community_id, community in enumerate(communities):
            for node in community:
                assignments[node] = community_id

        for node in graph.nodes:
            assignments.setdefault(node, -1)

        modularity = nx.community.modularity(graph, communities)
        return assignments, algorithm, float(modularity)
