"""Neural network architecture for visibility classification."""
import torch
import torch.nn as nn


class VisibilityNet(nn.Module):
    """MLP classifier for weather visibility prediction.

    Input: 5 meteorological features
    Output: 5 visibility categories (Clear, Haze, Fog, Heavy_Fog, Whiteout)
    """

    def __init__(self, input_dim: int = 5, hidden_dims: list = None,
                 num_classes: int = 5, dropout: float = 0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
