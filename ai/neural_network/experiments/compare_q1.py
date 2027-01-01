"""Compare full and PCA-compressed Q1 profiles on the same held-out races."""

import sys
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.neural_network.models.train_q1 import (
    Hyperparameters, Q1Trainer, build_model, record_experiment, to_tensors, weighted_loss,
)
from ai.preprocessing.q1_preprocessing import CONTEXT, FLAGS, prepare_data


def compress_profiles(splits, context=None):
    if context is None:
        context = CONTEXT + FLAGS
    train = splits["train"][0].drop(columns=context)
    pca = PCA(n_components=0.95, svd_solver="full").set_output(transform="pandas")
    pca.fit(train)
    compressed = {}
    for name, (X, y) in splits.items():
        profiles = pca.transform(X.drop(columns=context))
        compressed[name] = pd.concat([X[context], profiles], axis=1), y
    return compressed, pca


def ordered_podium(logits):
    # Relative to everyone finishing outside the podium, maximize joint log probability.
    gains = logits[:, 1:] - logits[:, :1]
    candidates = np.array(list(permutations(range(len(logits)), 3)))
    scores = gains[candidates, np.arange(3)].sum(axis=1)
    return candidates[scores.argmax()]


def race_results(X, y, logits=None):
    if not X.index.equals(y.index) or (logits is not None and logits.shape != (len(y), 4)):
        raise ValueError("Expected four scores per aligned starter.")
    for meeting, rows in X.groupby(level="meeting_key").indices.items():
        drivers = X.index.get_level_values("driver_id")[rows].to_numpy()
        labels = y.iloc[rows].to_numpy()
        podium = np.flatnonzero(labels > 0)
        actual = drivers[podium[np.argsort(labels[podium])]]
        grid = drivers[np.argsort(X["grid_position"].to_numpy()[rows])[:3]]
        predictions = {"grid": grid}
        if logits is not None:
            predictions["mlp"] = drivers[ordered_podium(logits[rows].numpy())]
        for model, picks in predictions.items():
            yield dict(meeting_key=meeting, model=model, actual=" ".join(actual),
                       predicted=" ".join(picks), winner=int(picks[0] == actual[0]),
                       hits=len(set(picks) & set(actual)), exact=int(np.array_equal(picks, actual)))


def main():
    torch.set_num_threads(1)
    full, _ = prepare_data()
    reduced, pca = compress_profiles(full)
    print(f"PCA: {pca.n_components_} components, {pca.explained_variance_ratio_.sum():.2%} variance")
    results = []
    losses = []
    for name, splits in (("full", full), ("pca", reduced)):
        train, validation, test = (to_tensors(*splits[key]) for key in ("train", "validation", "test"))
        for seed in range(42, 47):
            config = replace(Hyperparameters(), seed=seed)
            torch.manual_seed(seed)
            model = build_model(train[0].shape[1], config)
            trainer = Q1Trainer(model, weighted_loss(train[1]), config)
            history = trainer.fit(train, validation)
            best = history.loc[history["Validation"].idxmin()]
            logits, test_loss = trainer.evaluate(test)
            losses.append(dict(model=name, seed=seed, epoch=best.name, train=best.Train,
                               validation=best.Validation, gap=best.Validation - best.Train,
                               test=test_loss))
            for row in race_results(*splits["test"], logits):
                if row["model"] == "mlp":
                    results.append(dict(row, model=name, seed=seed))
                elif name == "full" and seed == 42:
                    results.append(dict(row, seed=None))

    scores = pd.DataFrame(results)
    history = pd.DataFrame(losses)
    print(history.to_string(index=False))
    summary = scores.groupby("model")[["winner", "hits", "exact"]].mean()
    record_experiment(
        "Ordered podium · full profiles and PCA",
        f"128/64, {pca.n_components_} components, seeds 42–46. "
        "18 training and 4 validation races. Test averages on the remaining races.",
        summary.join(history.groupby("model")[["gap", "test"]].mean()),
    )


if __name__ == "__main__":
    main()
