"""Load graph-derived station features."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from features.exceptions import FeatureError

logger = logging.getLogger(__name__)


class GraphFeatureLoader:
    """Load centrality and community metrics exported by the graph pipeline."""

    NODE_METRICS_NAME = "node_metrics.csv"

    def __init__(self, graph_dir: Path) -> None:
        self.graph_dir = graph_dir

    @property
    def node_metrics_path(self) -> Path:
        return self.graph_dir / self.NODE_METRICS_NAME

    def load(self) -> pd.DataFrame:
        """Load node-level graph metrics."""
        if not self.node_metrics_path.exists():
            raise FeatureError(
                f"Node metrics not found: {self.node_metrics_path}. Run Phase 3 pipeline first."
            )

        frame = pd.read_csv(self.node_metrics_path)
        frame["station_code"] = frame["station_code"].astype(str).str.strip().str.upper()
        logger.info("Loaded graph features for %s stations", len(frame))
        return frame
