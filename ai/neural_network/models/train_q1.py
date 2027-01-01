"""Check the Q1 classifier by default. Pass --train to train on the first 18 races."""

import argparse
import math
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Direct script execution puts only this folder on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.preprocessing.q1_preprocessing import ROOT, prepare_data


def record_experiment(title, settings, metrics):
    """Append aggregate results without reading earlier entries."""
    rendered = metrics.to_string(float_format=lambda value: f"{value:.3f}")
    table = "\n".join(line.rstrip() for line in rendered.splitlines())
    entry = f"\n## {title}\n\n{settings}\n\n```text\n{table}\n```\n"
    with (ROOT / "docs/experiments.md").open("a", encoding="utf-8") as log:
        log.write(entry)
    print(table)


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


NUM_CLASSES = 4  # Outside the podium, P1, P2, P3


class Q1MLP(nn.Module):
    def __init__(self, n_inputs, config, num_classes=NUM_CLASSES):
        super().__init__()
        layers = []
        for width in config.hidden_sizes:
            layers.extend([nn.Linear(n_inputs, width), nn.ReLU(), nn.Dropout(config.dropout)])
            n_inputs = width
        layers.append(nn.Linear(n_inputs, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


def build_model(n_inputs, config=Hyperparameters(), num_classes=NUM_CLASSES):
    return Q1MLP(n_inputs, config, num_classes)


def to_tensors(X, y):
    if not X.index.equals(y.index) or "target" in X.columns:
        raise ValueError("Keep the target separate and in the same order as the inputs.")
    inputs = torch.tensor(X.to_numpy(), dtype=torch.float32)
    labels = torch.tensor(y.to_numpy(), dtype=torch.long)
    return inputs, labels


class Q1Trainer:
    def __init__(self, model, criterion, config):
        self.model = model
        self.criterion = criterion
        self.config = config

    def train_epoch(self, batches, optimizer):
        self.model.train()
        for inputs, labels in batches:
            optimizer.zero_grad()
            loss = self.criterion(self.model(inputs), labels)
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def evaluate(self, data):
        self.model.eval()
        inputs, labels = data
        logits = self.model(inputs)
        loss = self.criterion(logits, labels).item()
        if not math.isfinite(loss):
            raise ValueError("Training or validation loss is not finite.")
        return logits, loss

    def check_model(self, n_inputs):
        inputs = torch.zeros(NUM_CLASSES, n_inputs)
        labels = torch.arange(NUM_CLASSES)
        logits, loss = self.evaluate((inputs, labels))
        if logits.shape != (NUM_CLASSES, NUM_CLASSES):
            raise ValueError("Unexpected classifier output shape.")
        print(f"Synthetic batch {tuple(logits.shape)}, loss {loss:.4f}. Training is off.")

    def fit(self, train, validation, *, verbose=True):
        batches = DataLoader(TensorDataset(*train), batch_size=self.config.batch_size, shuffle=True)
        optimizer_type = torch.optim.AdamW if self.config.weight_decay else torch.optim.Adam
        optimizer = optimizer_type(self.model.parameters(), lr=self.config.learning_rate,
                                   weight_decay=self.config.weight_decay)
        best_loss = math.inf
        history = []

        for epoch in range(1, self.config.max_epochs + 1):
            self.train_epoch(batches, optimizer)
            _, train_loss = self.evaluate(train)
            _, val_loss = self.evaluate(validation)
            history.append((train_loss, val_loss))
            if verbose:
                print(f"Epoch {epoch:3d}/{self.config.max_epochs}  Train Loss {train_loss:.4f}  "
                      f"Validation Loss {val_loss:.4f}", flush=True)

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_weights = deepcopy(self.model.state_dict())
            elif epoch - best_epoch >= self.config.patience:
                break

        self.model.load_state_dict(best_weights)
        if verbose:
            print(f"Best epoch {best_epoch}, validation loss {best_loss:.4f}")
        return pd.DataFrame(history, columns=["Train", "Validation"], index=range(1, epoch + 1))


def fit(model, train, validation, criterion):
    return Q1Trainer(model, criterion, Hyperparameters()).fit(train, validation)


def weighted_loss(labels, num_classes=NUM_CLASSES):
    counts = torch.bincount(labels, minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError(f"Training labels must include all {num_classes} classes.")
    weights = len(labels) / (num_classes * counts.float())
    return nn.CrossEntropyLoss(weight=weights)


def podium_hits(X_val, y_val, logits):
    # Count correct drivers, regardless of their order on the podium.
    results = pd.DataFrame(index=X_val.index)
    results["score"] = logits.softmax(dim=1)[:, 1:].sum(dim=1).numpy()
    results["grid"] = X_val["grid_position"]
    results["podium"] = y_val > 0

    hits = []
    for meeting, race in results.groupby("meeting_key"):
        mlp_hits = race.nlargest(3, "score")["podium"].sum()
        grid_hits = race.nsmallest(3, "grid")["podium"].sum()
        hits.append((meeting, mlp_hits, grid_hits))
    return pd.DataFrame(hits, columns=["Race", "MLP hits", "Grid hits"]).set_index("Race")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--train", action="store_true", help="Run Adam and evaluate on validation races.")
    args = parser.parse_args()

    config = Hyperparameters()
    torch.manual_seed(config.seed)
    splits, _ = prepare_data()
    X_train, y_train = splits["train"]
    X_val, y_val = splits["validation"]
    if not X_train.columns.equals(X_val.columns):
        raise ValueError("Training and validation features must have the same order.")
    train = to_tensors(X_train, y_train)
    validation = to_tensors(X_val, y_val)
    print("Train", X_train.shape, "Validation", X_val.shape)

    n_inputs = X_train.shape[1]
    model = build_model(n_inputs, config)
    trainer = Q1Trainer(model, weighted_loss(train[1]), config)

    if not args.train:
        trainer.check_model(n_inputs)
        return

    history = trainer.fit(train, validation)
    logits, _ = trainer.evaluate(validation)
    hits = podium_hits(X_val, y_val, logits)
    print(hits)
    print("Mean hits out of 3 per validation race")
    record_experiment(
        "Q1 classifier",
        f"Full profile, seed {config.seed}, 18 training and 4 validation races. "
        f"Selected epoch {history.Validation.idxmin()}. Mean validation hits out of three.",
        hits.mean(),
    )


if __name__ == "__main__":
    main()
