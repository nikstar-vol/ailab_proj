"""Compare two network sizes on the 14 pre-race features of the Form model."""

import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.preprocessing.podium_features import ENGINEERED, podium_inputs
from ai.studies.common import SEEDS
from ai.studies.phase1 import form_comparison
from ai.studies.reporting import record_experiment


def main():
    torch.set_num_threads(1)
    splits, _ = podium_inputs()
    predictions = form_comparison(splits)
    summary = predictions.groupby(["model", "split"], sort=False).hits.mean().unstack()
    summary["parameters"] = predictions.groupby("model").parameters.first()
    summary["median_epoch"] = predictions.groupby("model").best_epoch.median()
    record_experiment(
        "Form model architecture",
        f"{len(ENGINEERED)} inputs, seeds {SEEDS.start}–{SEEDS.stop - 1}, Adam 0.001, "
        "dropout 0.3, batch 32, best of 100 epochs. "
        "Mean hits on 18 training, 4 validation and 28 previously examined test races.",
        summary,
    )


if __name__ == "__main__":
    main()
