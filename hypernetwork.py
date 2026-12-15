"""Small score network used to parameterize client aggregation weights."""

import torch.nn as nn


class AggregationHyperNetwork(nn.Module):
    """Map (participants, feature_dim) to one unnormalized score per client.

    Layers use PyTorch's default initialization. Softmax is applied by the server.
    """

    def __init__(self, feature_dim, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, features):
        return self.network(features).squeeze(-1)
