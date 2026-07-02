"""End-to-end graph construction and analysis pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.settings import AppSettings
from graph.data_source import RouteDataSource
from graph.exceptions import GraphError
from graph.exporter import GraphExporter
from graph.graph_builder import GraphBuildReport, RailwayGraphBuilder
from graph.metrics import GraphMetricsCalculator, GraphMetricsResult

logger = logging.getLogger(__name__)


@dataclass
class GraphPipelineReport:
    """Summary of a completed graph pipeline run."""

    build_report: GraphBuildReport
    metrics_algorithm: str
    community_count: int
    modularity: float | None
    output_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "build_report": {
                "node_count": self.build_report.node_count,
                "edge_count": self.build_report.edge_count,
                "train_count": self.build_report.train_count,
                "route_observation_count": self.build_report.route_observation_count,
                "skipped_segments": self.build_report.skipped_segments,
            },
            "metrics_algorithm": self.metrics_algorithm,
            "community_count": self.community_count,
            "modularity": self.modularity,
            "output_files": self.output_files,
            "warnings": self.warnings,
        }


class GraphPipeline:
    """Orchestrate graph construction, metric computation, and export."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.data_source = RouteDataSource(settings)
        self.builder = RailwayGraphBuilder()
        self.metrics_calculator = GraphMetricsCalculator()
        self.exporter = GraphExporter(settings.graph_dir)

    def run(self) -> GraphPipelineReport:
        """Execute the full graph pipeline."""
        route_stops = self.data_source.load_route_stops()
        graph, build_report = self.builder.build(route_stops)
        metrics_result = self.metrics_calculator.compute(graph)
        output_files = self.exporter.export_all(graph, build_report, metrics_result)

        report = GraphPipelineReport(
            build_report=build_report,
            metrics_algorithm=metrics_result.algorithm,
            community_count=metrics_result.community_count,
            modularity=metrics_result.modularity,
            output_files=[str(path) for path in output_files],
            warnings=metrics_result.warnings,
        )
        logger.info(
            "Graph pipeline complete: %s nodes, %s edges, %s communities",
            build_report.node_count,
            build_report.edge_count,
            metrics_result.community_count,
        )
        return report


def run_graph_pipeline(settings: AppSettings | None = None) -> int:
    """Run the graph pipeline and return a process exit code."""
    from config import AppSettings as Settings, setup_logging

    resolved_settings = settings or Settings.from_env()
    setup_logging(resolved_settings, logger_name="railway_ai.graph")
    try:
        pipeline = GraphPipeline(resolved_settings)
        report = pipeline.run()
        logger.info("Graph outputs written to %s", resolved_settings.graph_dir)
        logger.info("Community detection: %s (modularity=%s)", report.metrics_algorithm, report.modularity)
        return 0
    except GraphError:
        logger.exception("Graph pipeline failed.")
        return 1


def main() -> int:
    """CLI entry point for `python -m graph.pipeline`."""
    return run_graph_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
