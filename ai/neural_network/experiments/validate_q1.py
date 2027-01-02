"""Compare regularization on three chronological Q1 validation windows."""

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.neural_network.evaluation import race_results
from ai.neural_network.losses import weighted_loss
from ai.neural_network.models.mlp import Hyperparameters, build_model
from ai.neural_network.training import Q1Trainer, to_tensors
from ai.studies.reporting import record_experiment
from ai.preprocessing.q1_preprocessing import (
    ROOT, compress_profiles, load_inputs, prepare_splits, split_races,
)


def validation_windows():
    numeric, flags, labels = load_inputs(ROOT)
    for count in (10, 14, 18):
        groups = split_races(numeric.index, ROOT / "data/config/events.json", count)
        rows = groups != "test"
        splits, _ = prepare_splits(numeric.loc[rows], flags.loc[rows], labels.loc[rows], groups.loc[rows])
        reduced, pca = compress_profiles(splits)
        positions = {
            name: (X[["grid_position", "qualifying_position"]], y)
            for name, (X, y) in splits.items()
        }
        print(f"Training races: {count}, PCA components: {pca.n_components_}", flush=True)
        yield count, reduced, positions


def validate(splits, config):
    torch.manual_seed(config.seed)
    train = to_tensors(*splits["train"])
    validation = to_tensors(*splits["validation"])
    model = build_model(train[0].shape[1], config)
    trainer = Q1Trainer(model, weighted_loss(train[1]), config)
    history = trainer.fit(train, validation, verbose=False)
    best = history.loc[history["Validation"].idxmin()]
    logits, _ = trainer.evaluate(validation)
    metrics = dict(inputs=train[0].shape[1], parameters=sum(p.numel() for p in model.parameters()),
                   epoch=best.name, train_loss=best.Train, validation_loss=best.Validation,
                   gap=best.Validation - best.Train)
    for row in race_results(*splits["validation"], logits):
        if row["model"] == "mlp":
            yield dict(row, **metrics)


def main():
    torch.set_num_threads(1)
    small = Hyperparameters(hidden_sizes=(32, 16))
    results = []
    for count, reduced, positions in validation_windows():
        experiments = {
            "pca_original": (reduced, Hyperparameters()),
            "pca_small": (reduced, small),
            "pca_decay_0.001": (reduced, replace(small, weight_decay=0.001)),
            "pca_decay_0.01": (reduced, replace(small, weight_decay=0.01)),
            "positions": (positions, small),
        }
        for name, (splits, config) in experiments.items():
            for seed in range(42, 47):
                for row in validate(splits, replace(config, seed=seed)):
                    results.append(dict(row, model=name, train_races=count, seed=seed))

        for row in race_results(*positions["validation"]):
            results.append(dict(row, train_races=count))

    scores = pd.DataFrame(results)
    metrics = ["hits", "winner", "exact", "validation_loss", "gap"]
    record_experiment(
        "Regularization and two-position baseline",
        "Seeds 42–46. Training on 10, 14 and 18 races. Each four-race validation window "
        "also selects the epoch. Mean validation metrics across all three windows.",
        scores.groupby("model")[metrics].mean().sort_values("hits", ascending=False),
    )


if __name__ == "__main__":
    main()
