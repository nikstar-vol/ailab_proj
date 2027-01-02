"""Training objectives for individual starters and masked race batches."""

import torch
from torch import nn

from ai.neural_network.models.mlp import NUM_CLASSES


def weighted_loss(labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> nn.CrossEntropyLoss:
    """Balance the total weight of each class using training labels only."""
    counts = torch.bincount(labels, minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError(f"Training labels must include all {num_classes} classes.")
    weights = len(labels) / (num_classes * counts.float())
    return nn.CrossEntropyLoss(weight=weights)


def race_loss(
    scores: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    objective: str,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average comparisons within each race, then give every race equal weight."""
    if objective == "pair":
        pairs = (mask & target.bool()).unsqueeze(2) & (mask & ~target.bool()).unsqueeze(1)
        costs = nn.functional.softplus(scores.unsqueeze(1) - scores.unsqueeze(2))
        return ((costs * pairs).sum((1, 2)) / pairs.sum((1, 2))).mean()
    if objective == "list":
        log_p = scores.masked_fill(~mask, -torch.inf).log_softmax(1)
        return -(log_p.masked_fill(~mask, 0) * target).sum(1).mean() / 3
    if objective == "combined":
        return .5 * (race_loss(scores, target, mask, "binary") + race_loss(scores, target, mask, "pair"))
    if objective not in ("binary", "weighted") or (objective == "weighted" and pos_weight is None):
        raise ValueError("Expected a known objective and training weights for weighted BCE.")
    weight = pos_weight if objective == "weighted" else None
    costs = nn.functional.binary_cross_entropy_with_logits(scores, target, pos_weight=weight, reduction="none")
    return ((costs * mask).sum(1) / mask.sum(1)).mean()
