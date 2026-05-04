"""
GRU model architecture for time-series hedge fund forecasting.

Design rationale:
    Financial entities (identified by 'code') are observed across multiple timesteps.
    A GRU captures temporal dependencies within each entity's feature trajectory,
    something the existing BottleneckAutoencoderMLP (which treats rows independently)
    cannot do.

    The architecture uses:
    1. A GRU encoder that processes per-entity time-ordered feature sequences.
    2. A residual MLP head that concatenates the GRU's final hidden state with
       the current timestep's critical engineered features (spreads, z-scores,
       target encodings) for the final prediction.

    This is deliberately kept lightweight (2-layer GRU + 3-layer MLP head) to
    stay within T4 memory budgets while maximising throughput.
"""
import torch
import torch.nn as nn


class SequenceGRU(nn.Module):
    """
    GRU-based model for sequential tabular financial data.

    Parameters
    ----------
    input_dim : int
        Number of features per timestep fed into the GRU.
    critical_dim : int
        Number of engineered strong features concatenated after the GRU output.
    hidden_dim : int
        GRU hidden state size.
    num_layers : int
        Number of stacked GRU layers.
    drop_rate : float
        Dropout rate applied in both the GRU and the MLP head.
    bidirectional : bool
        Whether the GRU reads sequences in both directions.
    """

    def __init__(
        self,
        input_dim: int,
        critical_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        drop_rate: float = 0.3,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Input projection — stabilises GRU training on heterogeneous features
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=drop_rate if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        gru_out_dim = hidden_dim * self.num_directions
        combined_dim = gru_out_dim + critical_dim

        self.mlp_head = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(drop_rate),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(drop_rate * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_critical: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x_seq : Tensor [batch, seq_len, input_dim]
            Time-ordered feature sequences.
        x_critical : Tensor [batch, critical_dim]
            Current-timestep engineered features (spreads, z-scores, etc.).

        Returns
        -------
        Tensor [batch, 1]
        """
        # Project input features
        projected = self.input_proj(x_seq)          # [B, T, hidden_dim]

        # GRU encoding
        _, h_n = self.gru(projected)                # h_n: [layers*dirs, B, hidden_dim]

        # Take the final layer's hidden state(s)
        if self.bidirectional:
            # Concatenate forward and backward final hidden states
            h_forward = h_n[-2]   # [B, hidden_dim]
            h_backward = h_n[-1]  # [B, hidden_dim]
            gru_out = torch.cat([h_forward, h_backward], dim=1)
        else:
            gru_out = h_n[-1]     # [B, hidden_dim]

        # Concatenate with critical features and predict
        combined = torch.cat([gru_out, x_critical], dim=1)
        return self.mlp_head(combined)
