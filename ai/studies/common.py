"""Shared binary MLP runs and chronological windows for the numbered studies."""

import pandas as pd
import torch

from ai.neural_network.evaluation import podium_picks
from ai.neural_network.losses import weighted_loss
from ai.neural_network.models.mlp import Hyperparameters, build_model
from ai.neural_network.training import Q1Trainer, run_race_model, to_tensors
from ai.preprocessing.q1_preprocessing import ROOT, prepare_splits, split_races
from ai.studies.reporting import print_loss_chart

SEEDS = range(42, 47)
WINDOWS = (10, 14, 18)


def run_model(splits, seed, *, hidden_sizes=(32, 16), activations=None, verbose=False):
    """Train for 100 epochs and score the minimum validation loss checkpoint."""
    config = Hyperparameters(hidden_sizes=hidden_sizes, seed=seed, max_epochs=100, patience=100)
    torch.manual_seed(seed)
    train = to_tensors(*splits["train"])
    validation = to_tensors(*splits["validation"])
    model = build_model(train[0].shape[1], config, num_classes=2)
    trainer = Q1Trainer(model, weighted_loss(train[1], num_classes=2), config)
    # Record the full curve. fit restores the lowest validation loss before scoring.
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"\nSeed {seed} · {parameters:,} trainable parameters", flush=True)
    history = trainer.fit(train, validation, verbose=verbose)
    if verbose:
        print_loss_chart(history)
    history.attrs["parameters"] = parameters
    history.index.name = "epoch"
    best_epoch = history.Validation.idxmin()
    predictions = []
    for split, (X, y) in splits.items():
        logits, loss = trainer.evaluate(to_tensors(X, y))
        scores = pd.Series(logits.softmax(dim=1)[:, 1].numpy(), index=y.index)
        for row in podium_picks(scores, y):
            predictions.append(dict(row, split=split, loss=loss, best_epoch=best_epoch))
    if activations is not None:
        model.eval()
        with torch.no_grad():
            X = pd.concat([splits[s][0] for s in ("train", "test")])
            values = torch.tensor(X.to_numpy(), dtype=torch.float32)
            for layer in model.network:
                values = layer(values)
                if isinstance(layer, torch.nn.ReLU):
                    activations.append(pd.DataFrame(values.numpy(), index=X.index))
    return history.reset_index(), predictions


def compact_window(tables, count, variants, *, include_test=False, curves=None, models=None, history_size=None):
    numeric, flags, labels = tables
    events = ROOT / "data/config/events.json"
    groups = split_races(labels.index, events, count)
    rows = groups.ne("test") if not include_test else groups.notna()
    if history_size is not None:
        if not 0 < history_size <= count:
            raise ValueError("Training history must fit inside the training window.")
        dates = pd.read_json(events).set_index("meeting_key").dates.str[-1].sort_values()
        rows &= ~labels.index.get_level_values("meeting_key").isin(dates.index[:count - history_size])
    splits, _ = prepare_splits(numeric.loc[rows], flags.loc[rows], labels.loc[rows], groups.loc[rows])
    records = []
    for split, (X, y) in splits.items():
        for row in podium_picks(-X.grid_position, y):
            records.append(dict(row, split=split, model="Grid"))
    for name, extra in variants.items():
        columns = ["grid_position", *extra]
        data = {key: (X[columns], y) for key, (X, y) in splits.items()}
        print(f"Train {history_size or count} races · {name} · {', '.join(columns)}", flush=True)
        for seed in SEEDS:
            if models is None:
                history, predictions = run_model(data, seed)
            else:
                history, predictions = run_race_model(data, seed, *models[name])
            if curves is not None:
                curves.append(history.assign(model=name, seed=seed, window=count, inputs=len(columns),
                                             parameters=history.attrs["parameters"],
                                             selected=history.epoch.eq(predictions[0]["best_epoch"])))
            records.extend(dict(row, model=name, seed=seed) for row in predictions)
    return pd.DataFrame(records).assign(train_races=count)
