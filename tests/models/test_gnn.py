"""Unit tests for GNN model architectures and the GNN training pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from models.gnn import StationGCN, StationGraphSAGE


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


def _make_simple_graph(num_nodes: int = 10, in_channels: int = 5) -> Data:
    """Create a simple random PyG Data object for testing."""
    torch.manual_seed(0)
    x = torch.randn(num_nodes, in_channels)
    # Build a chain graph: 0-1-2-...(num_nodes-1)
    src = list(range(num_nodes - 1)) + list(range(1, num_nodes))
    dst = list(range(1, num_nodes)) + list(range(num_nodes - 1))
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    y = torch.randn(num_nodes, 1)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[:7] = True
    val_mask[7:9] = True
    test_mask[9:] = True

    return Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)


# ─────────────────────────────────────────────────────────────────────────────
# StationGCN Tests
# ─────────────────────────────────────────────────────────────────────────────


class TestStationGCN:
    """Tests for the StationGCN architecture."""

    def test_forward_output_shapes(self) -> None:
        """GCN forward pass returns correct prediction and embedding shapes."""
        num_nodes, in_channels, hidden, emb_dim = 10, 5, 16, 8
        data = _make_simple_graph(num_nodes, in_channels)
        model = StationGCN(in_channels=in_channels, hidden_channels=hidden, out_channels=emb_dim)
        model.eval()

        with torch.no_grad():
            preds, embeddings = model(data.x, data.edge_index)

        assert preds.shape == (num_nodes, 1), "Prediction shape should be (N, 1)"
        assert embeddings.shape == (num_nodes, emb_dim), f"Embedding shape should be (N, {emb_dim})"

    def test_forward_is_deterministic(self) -> None:
        """GCN inference with eval mode and same inputs is deterministic."""
        num_nodes, in_channels = 10, 5
        data = _make_simple_graph(num_nodes, in_channels)
        model = StationGCN(in_channels=in_channels, hidden_channels=16, out_channels=8)
        model.eval()

        with torch.no_grad():
            preds1, emb1 = model(data.x, data.edge_index)
            preds2, emb2 = model(data.x, data.edge_index)

        assert torch.allclose(preds1, preds2), "GCN predictions should be deterministic in eval mode"
        assert torch.allclose(emb1, emb2), "GCN embeddings should be deterministic in eval mode"

    def test_different_embedding_dims(self) -> None:
        """GCN respects out_channels parameter for varying embedding sizes."""
        data = _make_simple_graph(8, 4)
        for emb_dim in [4, 16, 32]:
            model = StationGCN(in_channels=4, hidden_channels=16, out_channels=emb_dim)
            model.eval()
            with torch.no_grad():
                _, embeddings = model(data.x, data.edge_index)
            assert embeddings.shape[1] == emb_dim

    def test_training_mode_produces_gradients(self) -> None:
        """Ensure gradients flow through GCN during training mode."""
        data = _make_simple_graph(10, 5)
        model = StationGCN(in_channels=5, hidden_channels=16, out_channels=8)
        model.train()

        preds, _ = model(data.x, data.edge_index)
        loss = preds.mean()
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for parameter: {name}"


# ─────────────────────────────────────────────────────────────────────────────
# StationGraphSAGE Tests
# ─────────────────────────────────────────────────────────────────────────────


class TestStationGraphSAGE:
    """Tests for the StationGraphSAGE architecture."""

    def test_forward_output_shapes(self) -> None:
        """GraphSAGE forward pass returns correct prediction and embedding shapes."""
        num_nodes, in_channels, hidden, emb_dim = 12, 6, 24, 10
        data = _make_simple_graph(num_nodes, in_channels)
        model = StationGraphSAGE(in_channels=in_channels, hidden_channels=hidden, out_channels=emb_dim)
        model.eval()

        with torch.no_grad():
            preds, embeddings = model(data.x, data.edge_index)

        assert preds.shape == (num_nodes, 1), "Prediction shape should be (N, 1)"
        assert embeddings.shape == (num_nodes, emb_dim)

    def test_forward_is_deterministic(self) -> None:
        """GraphSAGE inference in eval mode is deterministic."""
        data = _make_simple_graph(10, 5)
        model = StationGraphSAGE(in_channels=5, hidden_channels=16, out_channels=8)
        model.eval()

        with torch.no_grad():
            preds1, emb1 = model(data.x, data.edge_index)
            preds2, emb2 = model(data.x, data.edge_index)

        assert torch.allclose(preds1, preds2)
        assert torch.allclose(emb1, emb2)

    def test_training_mode_produces_gradients(self) -> None:
        """Gradients flow through GraphSAGE during training mode."""
        data = _make_simple_graph(10, 5)
        model = StationGraphSAGE(in_channels=5, hidden_channels=16, out_channels=8)
        model.train()

        preds, _ = model(data.x, data.edge_index)
        loss = preds.mean()
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for parameter: {name}"


# ─────────────────────────────────────────────────────────────────────────────
# GNNPipeline tests (using mocks to avoid filesystem/data dependencies)
# ─────────────────────────────────────────────────────────────────────────────


class TestGNNPipeline:
    """Tests for GNNPipeline logic with mocked IO."""

    def _make_fake_settings(self, tmp_path: Path) -> MagicMock:
        """Create a minimal mock AppSettings pointing to tmp_path."""
        settings = MagicMock()
        settings.output_dir = tmp_path
        settings.features_dir = tmp_path / "features"
        settings.graph_dir = tmp_path / "graph"
        settings.features_dir.mkdir(parents=True)
        settings.graph_dir.mkdir(parents=True)
        return settings

    def _write_fake_features(self, features_dir: Path, num_stations: int = 20) -> None:
        """Write a minimal station feature CSV to the given directory."""
        rng = np.random.default_rng(42)
        data = {
            "station_code": [f"S{i:03d}" for i in range(num_stations)],
            "avg_delay_normalized": rng.uniform(0.0, 1.0, num_stations),
            "feature_a": rng.uniform(0.0, 1.0, num_stations),
            "feature_b": rng.uniform(0.0, 1.0, num_stations),
            "feature_c": rng.uniform(0.0, 1.0, num_stations),
        }
        pd.DataFrame(data).to_csv(features_dir / "station_feature_matrix_normalized.csv", index=False)

    def _write_fake_edges(self, graph_dir: Path, num_stations: int = 20) -> None:
        """Write a minimal edge list CSV to the given directory."""
        data = {
            "source_station": [f"S{i:03d}" for i in range(num_stations - 1)],
            "target_station": [f"S{i+1:03d}" for i in range(num_stations - 1)],
        }
        pd.DataFrame(data).to_csv(graph_dir / "edge_list.csv", index=False)

    def test_pipeline_run_gcn_produces_outputs(self, tmp_path: Path) -> None:
        """GNN GCN pipeline run produces embeddings CSV, model weights, and report JSON."""
        from models.gnn_pipeline import GNNPipeline

        settings = self._make_fake_settings(tmp_path)
        self._write_fake_features(settings.features_dir)
        self._write_fake_edges(settings.graph_dir)

        pipeline = GNNPipeline(settings)
        _, report = pipeline.run(
            model_type="gcn",
            embedding_dim=8,
            hidden_dim=16,
            max_epochs=5,
            patience=3,
        )

        # Verify report structure
        assert "model_type" in report
        assert report["model_type"] == "gcn"
        assert "test_loss_mse" in report
        assert isinstance(report["test_loss_mse"], float)

        # Verify output files exist
        models_dir = tmp_path / "models"
        assert (models_dir / "gnn_model.pt").exists(), "GNN model weights file should exist"
        assert (models_dir / "gnn_report.json").exists(), "GNN report JSON should exist"
        assert (settings.features_dir / "station_embeddings.csv").exists(), "Embeddings CSV should exist"

    def test_pipeline_run_sage_produces_outputs(self, tmp_path: Path) -> None:
        """GNN GraphSAGE pipeline run produces correct outputs."""
        from models.gnn_pipeline import GNNPipeline

        settings = self._make_fake_settings(tmp_path)
        self._write_fake_features(settings.features_dir)
        self._write_fake_edges(settings.graph_dir)

        pipeline = GNNPipeline(settings)
        _, report = pipeline.run(
            model_type="sage",
            embedding_dim=4,
            hidden_dim=8,
            max_epochs=5,
            patience=3,
        )

        assert report["model_type"] == "sage"
        embeddings_csv = settings.features_dir / "station_embeddings.csv"
        assert embeddings_csv.exists()

        emb_df = pd.read_csv(embeddings_csv)
        assert "station_code" in emb_df.columns
        assert emb_df.shape[1] == 1 + 4  # station_code + 4 embedding dims

    def test_pipeline_run_embeddings_shape(self, tmp_path: Path) -> None:
        """Embeddings CSV has correct number of rows (one per station)."""
        from models.gnn_pipeline import GNNPipeline

        num_stations = 25
        settings = self._make_fake_settings(tmp_path)
        self._write_fake_features(settings.features_dir, num_stations=num_stations)
        self._write_fake_edges(settings.graph_dir, num_stations=num_stations)

        pipeline = GNNPipeline(settings)
        pipeline.run(model_type="gcn", embedding_dim=6, hidden_dim=12, max_epochs=5, patience=3)

        emb_df = pd.read_csv(settings.features_dir / "station_embeddings.csv")
        assert len(emb_df) == num_stations, "Embeddings CSV should have one row per station"

    def test_pipeline_raises_on_missing_features(self, tmp_path: Path) -> None:
        """Pipeline raises ModelDataError when features file is absent."""
        from models.exceptions import ModelDataError
        from models.gnn_pipeline import GNNPipeline

        settings = self._make_fake_settings(tmp_path)
        # No feature file written

        pipeline = GNNPipeline(settings)
        with pytest.raises(ModelDataError, match="Features file not found"):
            pipeline.run()

    def test_pipeline_raises_on_missing_edges(self, tmp_path: Path) -> None:
        """Pipeline raises ModelDataError when edge list is absent."""
        from models.exceptions import ModelDataError
        from models.gnn_pipeline import GNNPipeline

        settings = self._make_fake_settings(tmp_path)
        self._write_fake_features(settings.features_dir)
        # No edge file written

        pipeline = GNNPipeline(settings)
        with pytest.raises(ModelDataError, match="Edge list file not found"):
            pipeline.run()

    def test_pipeline_raises_on_invalid_model_type(self, tmp_path: Path) -> None:
        """Pipeline raises ValueError for an unsupported GNN model type."""
        from models.gnn_pipeline import GNNPipeline

        settings = self._make_fake_settings(tmp_path)
        self._write_fake_features(settings.features_dir)
        self._write_fake_edges(settings.graph_dir)

        pipeline = GNNPipeline(settings)
        with pytest.raises(ValueError, match="Unsupported GNN model type"):
            pipeline.run(model_type="invalid_gnn")

    def test_report_json_is_valid(self, tmp_path: Path) -> None:
        """Saved report JSON is valid and contains required keys."""
        from models.gnn_pipeline import GNNPipeline

        settings = self._make_fake_settings(tmp_path)
        self._write_fake_features(settings.features_dir)
        self._write_fake_edges(settings.graph_dir)

        pipeline = GNNPipeline(settings)
        pipeline.run(model_type="gcn", embedding_dim=4, hidden_dim=8, max_epochs=5, patience=3)

        report_path = tmp_path / "models" / "gnn_report.json"
        with report_path.open() as f:
            report = json.load(f)

        required_keys = {
            "model_type", "embedding_dim", "trained_at",
            "best_epoch", "best_val_loss_mse", "test_loss_mse",
            "train_loss_curve", "val_loss_curve",
        }
        assert required_keys.issubset(report.keys()), f"Missing report keys: {required_keys - report.keys()}"
