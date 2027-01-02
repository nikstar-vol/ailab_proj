"""Per-starter scoring with optional interaction inside a race."""

import torch
from torch import nn


class RaceScorer(nn.Module):
    """One logit per starter, independent of the order of the rows."""

    def __init__(self, inputs: int, architecture: str):
        super().__init__()
        width = 32 if architecture == "driver" else 16
        self.encoder = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(.30))
        self.architecture = architecture
        head_width = width
        if architecture == "sets":
            head_width *= 2
        elif architecture in ("single", "multi"):
            heads = 1 if architecture == "single" else 4
            self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        elif architecture == "transformer":
            self.block = nn.TransformerEncoderLayer(width, 4, 32, dropout=.30, batch_first=True)
        elif architecture not in ("driver", "individual"):
            raise ValueError(f"Unknown architecture {architecture}")
        self.head = nn.Sequential(nn.Linear(head_width, 16), nn.ReLU(), nn.Dropout(.30), nn.Linear(16, 1))

    def encode(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode (race, starter, feature) inputs with True for each actual starter."""
        h = self.encoder(inputs)
        if self.architecture == "sets":
            pooled = h.masked_fill(~mask.unsqueeze(-1), 0).sum(1) / mask.sum(1, keepdim=True)
            h = torch.cat([h, pooled.unsqueeze(1).expand_as(h)], dim=-1)
        elif self.architecture in ("single", "multi"):
            context, _ = self.attention(h, h, h, key_padding_mask=~mask, need_weights=False)
            h = h + context
        elif self.architecture == "transformer":
            h = self.block(h, src_key_padding_mask=~mask)
        return h

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(inputs, mask)).squeeze(-1).masked_fill(~mask, 0)

    @torch.no_grad()
    def transfer_grid(self, source):
        """Preserve the grid score when adding the remaining driver inputs."""
        if self.architecture != "sets" or source.architecture != "sets" or source.encoder[0].in_features != 1:
            raise ValueError("Expected a grid-only Deep Sets source.")
        layer = self.encoder[0]
        layer.weight.zero_()
        layer.weight[:, :1].copy_(source.encoder[0].weight)
        layer.bias.copy_(source.encoder[0].bias)
        self.head.load_state_dict(source.head.state_dict())
