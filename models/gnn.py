"""Graph Neural Network architectures for station embedding learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv


class StationGCN(nn.Module):
    """2-Layer Graph Convolutional Network for node regression & embedding."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.regression_head = nn.Linear(out_channels, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform forward pass.

        Returns:
            A tuple of (predictions, embeddings) where predictions is of shape (N, 1) 
            and embeddings is of shape (N, out_channels).
        """
        # First convolution
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Second convolution (our embedding layer)
        embeddings = self.conv2(x, edge_index)
        x_emb = F.relu(embeddings)

        # Regression output
        out = self.regression_head(x_emb)
        return out, embeddings


class StationGraphSAGE(nn.Module):
    """2-Layer GraphSAGE Network for node regression & embedding."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean")
        self.conv2 = SAGEConv(hidden_channels, out_channels, aggr="mean")
        self.regression_head = nn.Linear(out_channels, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Perform forward pass.

        Returns:
            A tuple of (predictions, embeddings) where predictions is of shape (N, 1) 
            and embeddings is of shape (N, out_channels).
        """
        # First convolution
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Second convolution (our embedding layer)
        embeddings = self.conv2(x, edge_index)
        x_emb = F.relu(embeddings)

        # Regression output
        out = self.regression_head(x_emb)
        return out, embeddings
