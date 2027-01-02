"""Compare full and PCA-compressed Q1 profiles on the same held-out races."""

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
from ai.preprocessing.q1_preprocessing import compress_profiles, prepare_data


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
