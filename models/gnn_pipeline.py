"""Pipeline to load railway graph, train PyG GNN, and export station embeddings."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data

from config.settings import AppSettings
from models.exceptions import ModelDataError, ModelTrainingError
from models.gnn import StationGCN, StationGraphSAGE

logger = logging.getLogger(__name__)


class GNNPipeline:
    """Orchestrates GNN dataset creation, model training, and embedding export."""

    EDGE_LIST_NAME = "edge_list.csv"
    FEATURES_FILE_NAME = "station_feature_matrix_normalized.csv"
    EMBEDDINGS_FILE_NAME = "station_embeddings.csv"
    MODEL_CHECKPOINT_NAME = "gnn_model.pt"
    REPORT_FILE_NAME = "gnn_report.json"

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.models_dir = (settings.output_dir / "models").resolve()
        self.features_dir = settings.features_dir

    def run(
        self,
        model_type: str = "gcn",
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        lr: float = 0.01,
        weight_decay: float = 5e-4,
        max_epochs: int = 200,
        patience: int = 20,
        random_state: int = 42,
    ) -> tuple[nn.Module, dict[str, Any]]:
        """Execute the GNN training and embedding extraction pipeline."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(random_state)
        np.random.seed(random_state)

        logger.info("Initializing GNN pipeline (Model Type: %s)...", model_type.upper())

        # 1. Load datasets and construct PyG Data object
        data, station_codes = self._build_pyg_data(random_state)

        # 2. Instantiate GNN Model
        if model_type.lower() == "gcn":
            model = StationGCN(
                in_channels=data.num_node_features,
                hidden_channels=hidden_dim,
                out_channels=embedding_dim,
            )
        elif model_type.lower() == "sage":
            model = StationGraphSAGE(
                in_channels=data.num_node_features,
                hidden_channels=hidden_dim,
                out_channels=embedding_dim,
            )
        else:
            raise ValueError(f"Unsupported GNN model type: {model_type}")

        # 3. Train model
        history = self._train_model(
            model, data, lr, weight_decay, max_epochs, patience
        )

        # 4. Evaluate and export embeddings
        test_loss, embeddings = self._evaluate_and_extract_embeddings(model, data)

        # 5. Persist outputs
        self._save_outputs(model, history, test_loss, embeddings, station_codes, model_type, embedding_dim)

        report = {
            "model_type": model_type,
            "embedding_dim": embedding_dim,
            "test_loss_mse": test_loss,
            "best_epoch": history["best_epoch"],
            "train_loss_curve": history["train_loss"],
            "val_loss_curve": history["val_loss"],
        }
        return model, report

    def _build_pyg_data(self, random_state: int) -> tuple[Data, list[str]]:
        """Load features and edge list to construct a PyG Data object."""
        features_path = self.features_dir / self.FEATURES_FILE_NAME
        edges_path = self.settings.graph_dir / self.EDGE_LIST_NAME

        if not features_path.exists():
            raise ModelDataError(f"Features file not found: {features_path}. Run Phase 4 first.")
        if not edges_path.exists():
            raise ModelDataError(f"Edge list file not found: {edges_path}. Run Phase 3 first.")

        # Load station features
        station_df = pd.read_csv(features_path)
        station_df["station_code"] = station_df["station_code"].astype(str).str.strip().str.upper()
        station_codes = station_df["station_code"].tolist()
        num_nodes = len(station_df)

        # Station code mapping to integer index
        code_to_idx = {code: idx for idx, code in enumerate(station_codes)}

        # Extract features matrix (x) and target (y)
        exclude_cols = {"station_code", "station_name", "community_id"}
        feature_cols = [col for col in station_df.columns if col not in exclude_cols]
        
        x = torch.tensor(station_df[feature_cols].values, dtype=torch.float)
        
        # Target: avg_delay_normalized (predicting delay characteristics)
        if "avg_delay_normalized" not in station_df.columns:
            raise ModelDataError("Target feature 'avg_delay_normalized' missing from features matrix.")
        y = torch.tensor(station_df["avg_delay_normalized"].values, dtype=torch.float).unsqueeze(1)

        # Load edges
        edges_df = pd.read_csv(edges_path)
        edge_list: list[tuple[int, int]] = []
        
        for _, row in edges_df.iterrows():
            src = str(row["source_station"]).strip().upper()
            dst = str(row["target_station"]).strip().upper()
            
            if src in code_to_idx and dst in code_to_idx:
                src_idx = code_to_idx[src]
                dst_idx = code_to_idx[dst]
                # Undirected edges
                edge_list.append((src_idx, dst_idx))
                edge_list.append((dst_idx, src_idx))
            else:
                logger.debug("Edge skipping: station missing in node list. Src: %s, Dst: %s", src, dst)

        if not edge_list:
            raise ModelDataError("No valid edges found in edge_list.csv matching station feature codes.")

        # Convert edge list to tensor of shape (2, num_undirected_edges)
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

        # Construct masks
        rng = np.random.default_rng(random_state)
        indices = rng.permutation(num_nodes)
        
        train_end = int(0.70 * num_nodes)
        val_end = int(0.85 * num_nodes)

        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True

        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask[val_idx] = True

        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask[test_idx] = True

        # Build PyG Data
        data = Data(
            x=x,
            edge_index=edge_index,
            y=y,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
        )

        logger.info(
            "Constructed PyG Data: %s nodes, %s features, %s edges",
            data.num_nodes, data.num_node_features, data.num_edges
        )
        logger.info(
            "Node splits: Train=%s, Val=%s, Test=%s",
            data.train_mask.sum().item(),
            data.val_mask.sum().item(),
            data.test_mask.sum().item(),
        )

        return data, station_codes

    def _train_model(
        self,
        model: nn.Module,
        data: Data,
        lr: float,
        weight_decay: float,
        max_epochs: int,
        patience: int,
    ) -> dict[str, Any]:
        """Execute GNN training loop with early stopping."""
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        train_losses = []
        val_losses = []
        best_val_loss = float("inf")
        best_epoch = 0
        patience_counter = 0
        best_model_state: dict[str, Any] = {}

        logger.info("Training GNN model...")

        for epoch in range(1, max_epochs + 1):
            # Training step
            model.train()
            optimizer.zero_grad()
            pred, _ = model(data.x, data.edge_index)
            loss = criterion(pred[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()

            # Validation step
            model.eval()
            with torch.no_grad():
                pred, _ = model(data.x, data.edge_index)
                val_loss = criterion(pred[data.val_mask], data.y[data.val_mask]).item()

            train_loss_val = loss.item()
            train_losses.append(train_loss_val)
            val_losses.append(val_loss)

            # Check if validation loss improved
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if epoch % 20 == 0 or epoch == 1:
                logger.info(
                    "Epoch %03d/%d | Train Loss: %.6f | Val Loss: %.6f",
                    epoch, max_epochs, train_loss_val, val_loss
                )

            # Early stopping
            if patience_counter >= patience:
                logger.info("Early stopping triggered at epoch %d. Best Epoch: %d", epoch, best_epoch)
                break

        # Load best weights
        if best_model_state:
            model.load_state_dict(best_model_state)
            logger.info("Loaded best model state from epoch %d (Val Loss: %.6f)", best_epoch, best_val_loss)
        else:
            raise ModelTrainingError("Training did not yield a valid model state.")

        return {
            "train_loss": train_losses,
            "val_loss": val_losses,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        }

    def _evaluate_and_extract_embeddings(self, model: nn.Module, data: Data) -> tuple[float, np.ndarray]:
        """Evaluate GNN performance on test nodes and extract final embeddings."""
        model.eval()
        criterion = nn.MSELoss()
        
        with torch.no_grad():
            pred, embeddings = model(data.x, data.edge_index)
            test_loss = criterion(pred[data.test_mask], data.y[data.test_mask]).item()
            
        logger.info("GNN Test MSE Loss: %.6f", test_loss)
        return test_loss, embeddings.cpu().numpy()

    def _save_outputs(
        self,
        model: nn.Module,
        history: dict[str, Any],
        test_loss: float,
        embeddings: np.ndarray,
        station_codes: list[str],
        model_type: str,
        embedding_dim: int,
    ) -> None:
        """Persist GNN model weights, report logs, and embeddings CSV."""
        # 1. Save GNN model weights
        checkpoint_path = self.models_dir / self.MODEL_CHECKPOINT_NAME
        try:
            torch.save(model.state_dict(), checkpoint_path)
            logger.info("Saved GNN model checkpoint to %s", checkpoint_path)
        except Exception as exc:
            raise ModelTrainingError(f"Failed to save GNN weights to {checkpoint_path}") from exc

        # 2. Save station embeddings CSV
        emb_cols = [f"emb_{i}" for i in range(embedding_dim)]
        emb_df = pd.DataFrame(embeddings, columns=emb_cols)
        emb_df.insert(0, "station_code", station_codes)
        
        embeddings_csv = self.features_dir / self.EMBEDDINGS_FILE_NAME
        emb_df.to_csv(embeddings_csv, index=False)
        logger.info("Saved %s station embeddings to %s", len(emb_df), embeddings_csv)

        # 3. Save report JSON
        report = {
            "model_type": model_type.lower(),
            "embedding_dim": embedding_dim,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "best_epoch": history["best_epoch"],
            "best_val_loss_mse": history["best_val_loss"],
            "test_loss_mse": test_loss,
            "train_loss_curve": history["train_loss"],
            "val_loss_curve": history["val_loss"],
        }
        report_path = self.models_dir / self.REPORT_FILE_NAME
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved GNN training report to %s", report_path)


def run_gnn_pipeline(settings: AppSettings | None = None, model_type: str = "gcn") -> int:
    """Run the GNN model pipeline and return process exit code."""
    from config import AppSettings as Settings, setup_logging

    resolved_settings = settings or Settings.from_env()
    setup_logging(resolved_settings, logger_name="railway_ai.models.gnn")

    try:
        pipeline = GNNPipeline(resolved_settings)
        _, report = pipeline.run(model_type=model_type)
        logger.info(
            "GNN training pipeline finished! Type: %s | Test MSE: %.6f",
            report["model_type"].upper(), report["test_loss_mse"]
        )
        return 0
    except Exception:
        logger.exception("GNN training pipeline failed.")
        return 1
