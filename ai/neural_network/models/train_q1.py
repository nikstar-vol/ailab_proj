"""Check the Q1 classifier by default. Pass --train to train on the first 18 races."""

import argparse
import sys
from pathlib import Path

import torch

# Direct script execution puts only this folder on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.neural_network.evaluation import podium_hits
from ai.neural_network.losses import weighted_loss
from ai.neural_network.models.mlp import Hyperparameters, build_model
from ai.neural_network.training import Q1Trainer, to_tensors
from ai.preprocessing.q1_preprocessing import prepare_data
from ai.studies.reporting import record_experiment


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
