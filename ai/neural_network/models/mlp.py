"""Multilayer perceptron for the ordered and binary podium tasks."""

import math
from dataclasses import dataclass

from torch import Tensor, nn

NUM_CLASSES = 4  # Outside the podium, P1, P2, P3


@dataclass(frozen=True)
class Hyperparameters:
    # Network
    hidden_sizes: tuple[int, ...] = (128, 64)
    dropout: float = 0.30

    # Training
    seed: int = 42
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    max_epochs: int = 100
    patience: int = 10

    def __post_init__(self):
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Expected finite, non-negative weight decay.")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be at least 1.")


class Q1MLP(nn.Module):
    """Map one starter to four position logits or two membership logits."""

    def __init__(self, n_inputs: int, config: Hyperparameters, num_classes: int = NUM_CLASSES):
        super().__init__()
        layers = []
        for width in config.hidden_sizes:
            layers.extend([nn.Linear(n_inputs, width), nn.ReLU(), nn.Dropout(config.dropout)])
            n_inputs = width
        layers.append(nn.Linear(n_inputs, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.network(inputs)


def build_model(n_inputs: int, config: Hyperparameters = Hyperparameters(), num_classes: int = NUM_CLASSES) -> Q1MLP:
    return Q1MLP(n_inputs, config, num_classes)
