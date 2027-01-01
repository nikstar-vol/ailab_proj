"""Compare two network sizes on the 14 pre-race features of the Form model."""

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.neural_network.models.podium_features import ENGINEERED, podium_inputs
from ai.neural_network.models.train_q1 import Hyperparameters, Q1MLP, Q1Trainer, record_experiment, to_tensors, weighted_loss
from ai.neural_network.experiments.podium_experiments import podium_picks


# Hyperparameters
BASELINE = (32, 16)
EXPANDED = (128, 64, 32)
SEEDS = range(42, 47)
SETTINGS = Hyperparameters(max_epochs=100, patience=100, batch_size=32, learning_rate=0.001)


class PodiumEstimator(Q1MLP):
    """Two output scores for each driver: outside the podium and on the podium."""

    def __init__(self, n_observations, config):
        # Q1MLP builds self.network with Linear, ReLU and Dropout for each hidden layer.
        super().__init__(n_observations, config, num_classes=2)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def predict(self, observations):
        self.eval()
        inputs = torch.as_tensor(observations, dtype=torch.float32)
        # CrossEntropyLoss uses raw logits during training. Apply softmax only for prediction.
        return self.network(inputs).softmax(dim=-1)


class ArchitectureExperiment:
    def __init__(self, splits):
        self.data = {}
        self.labels = {}
        for split, (features, labels) in splits.items():
            self.data[split] = to_tensors(features[ENGINEERED], labels)
            self.labels[split] = labels
        self.criterion = weighted_loss(self.data["train"][1], num_classes=2)

    def run(self, hidden_sizes, seed):
        config = replace(SETTINGS, hidden_sizes=hidden_sizes, seed=seed)
        torch.manual_seed(seed)
        estimator = PodiumEstimator(len(ENGINEERED), config)
        trainer = Q1Trainer(estimator, self.criterion, config)
        name = "-".join(map(str, hidden_sizes))
        if seed == SEEDS.start:
            print(f"\n{name} · {estimator.parameter_count:,} trainable parameters")
            print(estimator.network)

        # Complete all epochs and restore the best validation weights in memory.
        history = trainer.fit(self.data["train"], self.data["validation"], verbose=False)
        best_epoch = history["Validation"].idxmin()
        print(f"Seed {seed} · best epoch {best_epoch} · loss {history.Validation.min():.4f}", flush=True)

        predictions = []
        for split, (inputs, _) in self.data.items():
            labels = self.labels[split]
            scores = pd.Series(estimator.predict(inputs)[:, 1].numpy(), index=labels.index)
            for picks in podium_picks(scores, labels):
                predictions.append(dict(picks, model=name, seed=seed, split=split,
                                        parameters=estimator.parameter_count, best_epoch=best_epoch))
        curves = history.rename_axis("epoch").reset_index().assign(model=name, seed=seed)
        return curves, predictions

    def compare(self):
        curves = []
        predictions = []
        for hidden_sizes in (BASELINE, EXPANDED):
            for seed in SEEDS:
                history, picks = self.run(hidden_sizes, seed)
                curves.append(history)
                predictions.extend(picks)
        return pd.concat(curves, ignore_index=True), pd.DataFrame(predictions)


def main():
    torch.set_num_threads(1)
    splits, _ = podium_inputs()
    experiment = ArchitectureExperiment(splits)
    _, predictions = experiment.compare()
    summary = predictions.groupby(["model", "split"], sort=False).hits.mean().unstack()
    summary["parameters"] = predictions.groupby("model").parameters.first()
    summary["median_epoch"] = predictions.groupby("model").best_epoch.median()
    record_experiment(
        "Form model architecture",
        f"{len(ENGINEERED)} inputs, seeds {SEEDS.start}–{SEEDS.stop - 1}, Adam {SETTINGS.learning_rate}, "
        f"dropout {SETTINGS.dropout}, batch {SETTINGS.batch_size}, best of {SETTINGS.max_epochs} epochs. "
        "Mean hits on 18 training, 4 validation and 28 previously examined test races.",
        summary,
    )


if __name__ == "__main__":
    main()
