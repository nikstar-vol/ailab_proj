"""Train a row-wise MLP or a masked race scorer with the original schedules."""

import math
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai.neural_network.evaluation import podium_picks
from ai.neural_network.losses import race_loss
from ai.neural_network.models.mlp import Hyperparameters, NUM_CLASSES
from ai.neural_network.models.race import RaceScorer

RACE_EPOCHS = 40


def to_tensors(X, y):
    if not X.index.equals(y.index) or "target" in X.columns:
        raise ValueError("Keep the target separate and in the same order as the inputs.")
    # Reversing a pandas view can give NumPy negative strides, unsupported by PyTorch.
    inputs = torch.as_tensor(X.to_numpy(copy=True), dtype=torch.float32)
    labels = torch.as_tensor(y.to_numpy(copy=True), dtype=torch.long)
    return inputs, labels


class Q1Trainer:
    """Restore the best validation weights after early stopping or the full run."""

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


def race_batch(X, y):
    """Pack whole events and retain the row indices for restoring starter order."""
    inputs, labels = to_tensors(X, y)
    if not X.index.is_unique or not y.isin([0, 1]).all() or not torch.isfinite(inputs).all():
        raise ValueError("Expected unique starters, binary targets and finite race inputs.")
    groups = X.groupby(level="meeting_key", sort=False).indices.values()
    rows = nn.utils.rnn.pad_sequence([torch.as_tensor(g) for g in groups], batch_first=True, padding_value=-1)
    mask = rows.ge(0)
    target = labels[rows].masked_fill(~mask, 0).float()
    if not target.sum(1).eq(3).all() or mask.sum(1).min() <= 3:
        raise ValueError("Expected three podium finishers and at least one other starter per race.")
    return inputs[rows].masked_fill(~mask.unsqueeze(-1), 0), target, mask, rows


def run_race_model(splits, seed: int, architecture: str, objective: str, *, pretrained=None):
    """Use a fixed schedule and return loss curves and selections for each split."""
    batches = {key: race_batch(X, y) for key, (X, y) in splits.items()}
    x, target, mask, _ = batches["train"]
    pos_weight = (mask.sum() - target.sum()) / target.sum()
    torch.manual_seed(seed)
    model = RaceScorer(x.size(-1), architecture)
    if pretrained is not None:
        model.transfer_grid(pretrained)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    shuffle = torch.Generator().manual_seed(seed)

    def step(batch):
        inputs, labels, valid, _ = batch
        scores = model(inputs, valid)
        return scores, race_loss(scores, labels, valid, objective, pos_weight)

    losses = []
    for epoch in range(1, RACE_EPOCHS + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=shuffle).split(4):
            optimizer.zero_grad()
            _, loss = step((x[indices], target[indices], mask[indices], None))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            losses.append([step(batches[k])[1].item() for k in ("train", "validation")])
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite race loss.")
    history = pd.DataFrame(losses, columns=["Train", "Validation"])
    history["epoch"] = history.index + 1
    history.attrs["parameters"] = sum(p.numel() for p in model.parameters())
    predictions = []
    with torch.no_grad():
        for name, (X, y) in splits.items():
            _, _, valid, rows = batches[name]
            logits = model(batches[name][0], valid)
            scores = pd.Series(logits[valid].numpy(), index=X.index[rows[valid].numpy()]).reindex(y.index)
            # Explicit grid order makes a tie independent of input row order.
            order = X.grid_position.sort_values(kind="stable").index
            for row in podium_picks(scores.loc[order], y.loc[order]):
                predictions.append(dict(row, split=name, best_epoch=RACE_EPOCHS))
    return history, predictions


def pretrain_grid(records, seed):
    """Fit two heads on the same historical field representation."""
    grid = records[["grid_position"]]
    grid = (grid - grid.mean()) / grid.std(ddof=0)
    x, podium, mask, rows = race_batch(grid, records.podium)
    dnf = torch.as_tensor(records.dnf.to_numpy(copy=True))[rows].masked_fill(~mask, 0).float()
    torch.manual_seed(seed)
    model = RaceScorer(1, "sets")
    retirement = torch.nn.Linear(32, 1)
    optimizer = torch.optim.Adam([*model.parameters(), *retirement.parameters()], lr=.001)
    shuffle = torch.Generator().manual_seed(seed)
    for _ in range(RACE_EPOCHS):
        for idx in torch.randperm(len(x), generator=shuffle).split(4):
            optimizer.zero_grad()
            valid = mask[idx]
            h = model.encode(x[idx], valid)
            rank = race_loss(model.head(h).squeeze(-1), podium[idx], valid, "pair")
            binary = race_loss(retirement(h).squeeze(-1), dnf[idx], valid, "binary")
            loss = (rank + binary) / 2
            if not torch.isfinite(loss):
                raise ValueError("Non-finite pretraining loss.")
            loss.backward()
            optimizer.step()
    return model.eval()
