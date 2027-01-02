"""Compare Q1 regularization as a script or run regression checks via unittest."""

import json
import sys
import unittest
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.neural_network.evaluation import driver_changes, podium_hits, podium_picks, race_hit_changes, race_results
from ai.neural_network.losses import race_loss, weighted_loss
from ai.neural_network.models.mlp import Hyperparameters, build_model
from ai.neural_network.models.race import RaceScorer
from ai.neural_network.training import Q1Trainer, race_batch, to_tensors
from ai.preprocessing.podium_features import race_records
from ai.studies.reporting import record_experiment
from ai.preprocessing.q1_preprocessing import (
    CONTEXT, FLAGS, KEYS, ROOT, compress_profiles, load_inputs, load_starters, prepare_splits, split_races,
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


class SyntheticChecks(unittest.TestCase):
    def setUp(self):
        self.index = pd.MultiIndex.from_product([[1], list("ABCD")], names=KEYS)
        self.scores = pd.Series([4, 3, 2, 2], index=self.index)
        self.labels = pd.Series([1, 1, 0, 1], index=self.index)

    def test_scoring_and_ties(self):
        self.assertEqual(list(podium_picks(self.scores, self.labels)),
                         [dict(meeting_key=1, picks="A B C", podium="A B D", hits=2)])
        grid = pd.DataFrame({"grid_position": [1, 2, 3, 4]}, index=self.index)
        y = pd.Series([2, 3, 0, 1], index=self.index)
        logits = torch.eye(4)[y.to_numpy(copy=True)]
        grid_row, model_row = race_results(grid, y, logits)
        self.assertEqual((grid_row["hits"], model_row["predicted"]), (2, "D A B"))
        self.assertEqual(podium_hits(grid, y, logits).loc[1].tolist(), [3, 2])
        with self.assertRaises(ValueError):
            list(race_results(grid, self.labels))
        with self.assertRaises(ValueError):
            podium_hits(grid, y, logits.fill_(torch.nan))

    def test_invalid_podium(self):
        for values in ([2, 1, 0, 0], [1, 1, 1, None], [1, 1, 0, 0], [1, 1, 1, 1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                list(podium_picks(self.scores, pd.Series(values, index=self.index)))
        for scores in (self.scores[::-1], self.scores.astype(str),
                       self.scores.replace(4, np.inf), self.scores.replace(4, np.nan)):
            with self.assertRaises(ValueError):
                list(podium_picks(scores, self.labels))
        for driver in ("A", None):
            keys = pd.MultiIndex.from_product([[1], ["A", "B", "C", driver]], names=KEYS)
            with self.assertRaises(ValueError):
                list(podium_picks(self.scores.set_axis(keys), self.labels.set_axis(keys)))

    def test_equal_hits_with_different_drivers(self):
        rows = pd.DataFrame([dict(model="Grid", picks="A B C"), dict(model="M", picks="A C D", seed=42)])
        rows = rows.assign(window=10, meeting_key=1, split="validation", podium="A B D", hits=2)
        self.assertEqual(race_hit_changes(rows, "Grid", ["M"]).loc["M"].tolist(), [1, 0, 0, 0])
        self.assertEqual(driver_changes(rows).loc["M"].tolist(), [1, 1, 1, 0])

    def test_training_only(self):
        events = [dict(meeting_key=9 - i, dates=[f"2025-01-0{i}"]) for i in range(1, 9)]
        index = pd.MultiIndex.from_product([range(1, 9), ["A"]], names=KEYS)
        groups = split_races(index, StringIO(json.dumps(events)), 3)
        self.assertEqual(groups.tolist(), ["test"] + ["validation"] * 4 + ["train"] * 3)
        data = pd.DataFrame(1., index=index, columns=CONTEXT)
        data["speed"] = [999.] * 5 + [70, np.nan, 90]
        data["rpm"] = [-999.] * 5 + [1, 2, 3]
        flags = pd.DataFrame(0, index=index, columns=FLAGS)
        labels = pd.Series(0, index=index)
        splits, _ = prepare_splits(data, flags, labels, groups)
        np.testing.assert_allclose(splits["train"][0].speed, [-np.sqrt(1.5), 0, np.sqrt(1.5)])
        reduced, pca = compress_profiles(splits)
        self.assertEqual((pca.n_samples_, pca.n_components_), (3, 1))
        self.assertTrue(reduced["test"][0].index.equals(index[:1]))
        with self.assertRaises(ValueError):
            prepare_splits(data, flags, labels[::-1], groups)
        with self.assertRaises(FileNotFoundError):
            load_starters(ROOT / "missing-inputs")

    @torch.no_grad()
    def test_masked_races(self):
        torch.manual_seed(42)
        index = self.index.append(pd.MultiIndex.from_product([[2], list("ABCDE")], names=KEYS))
        features = pd.DataFrame({"grid_position": [1, 2, 3, 4, 1, 2, 3, 4, 5]}, index=index)
        x, y, mask, rows = race_batch(features, features.grid_position.le(3).astype(int))
        self.assertEqual(x.shape, (2, 5, 1))
        self.assertEqual(rows[mask].tolist(), list(range(9)))
        self.assertEqual(y.sum(1).tolist(), [3, 3])
        # Equal scores give log(2) per positive-negative pair, regardless of field size.
        zeros = torch.zeros_like(y).masked_fill(~mask, 50)
        self.assertAlmostEqual(race_loss(zeros, y, mask, "pair").item(), np.log(2), places=6)
        for name in ("driver", "individual", "sets", "single", "multi", "transformer"):
            with self.subTest(architecture=name):
                model = RaceScorer(1, name).eval()
                scores = model(x, mask)
                self.assertEqual(scores.shape, mask.shape)
                self.assertEqual(scores[~mask].item(), 0)
                torch.testing.assert_close(scores[0, :4], model(x[:1, :4], mask[:1, :4])[0])
                torch.testing.assert_close(scores.flip(1), model(x.flip(1), mask.flip(1)))


class ArchiveChecks(unittest.TestCase):
    def test_main_sample(self):
        data, y, laps = load_starters(ROOT / "data/derived")
        self.assertEqual((len(y), data.q1_s.count(), laps.count()), (991, 975, 974))
        records = race_records(ROOT, target=y)
        self.assertEqual(records.podium.sum(), 150)
        with self.assertRaisesRegex(ValueError, "podium positions"):
            race_records(ROOT, target=y.replace({1: 2, 2: 1}))
        events_file = ROOT / "data/config/events.json"
        events = sorted(json.loads(events_file.read_text(encoding="utf-8")), key=lambda e: e["dates"][-1])
        self.assertEqual(len(events), 50)
        codes = pd.read_csv(ROOT / "data/derived/q1.csv").set_index(KEYS).code
        for event in events:
            key = event["meeting_key"]
            positions = y.loc[key]
            podium = positions[positions.gt(0)].sort_values()
            self.assertEqual(codes.loc[key].loc[podium.index].tolist(), event["expected"]["podium"])
        for n, expected in ((10, 9), (14, 8), (18, 8)):
            groups = split_races(y.index, events_file, n)
            self.assertEqual(groups.groupby(level="meeting_key").nunique().max(), 1)
            valid = groups.eq("validation")
            for split, batch in (("train", events[:n]), ("validation", events[n:n + 4]), ("test", events[n + 4:])):
                self.assertEqual(set(y[groups.eq(split)].index.get_level_values(0)), {e["meeting_key"] for e in batch})
            picks = podium_picks(-data.grid_position[valid], y[valid].gt(0))
            self.assertEqual(sum(row["hits"] for row in picks), expected)
        self.assertEqual(groups.value_counts().to_dict(), {"train": 358, "validation": 80, "test": 553})
        later = groups.eq("test")
        picks = podium_picks(-data.grid_position[later], y[later].gt(0))
        self.assertEqual(sum(row["hits"] for row in picks), 59)


if __name__ == "__main__":
    main()
