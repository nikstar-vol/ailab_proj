"""Run 001–004 by default or select a numbered study with a command-line option."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ai.neural_network.models.podium_features import (
    ENGINEERED, POSITIONS, compact_inputs, podium_inputs, podium_tables, teammate_inputs,
)
from ai.neural_network.models.train_q1 import Hyperparameters, Q1Trainer, build_model, record_experiment, to_tensors, weighted_loss
from ai.neural_network.experiments.compare_q1 import compress_profiles
from ai.preprocessing.q1_preprocessing import CONTEXT, FLAGS, ROOT, prepare_splits, split_races

BLOCKS = {
    "006": ["gap_pct"],
    "007": ["teammate_delta"],
    "008": ["team_avg_finish"],
    "009": ["brake_share_pp", "accel_m_s2"],
}
SEEDS = range(42, 47)
RESOLUTIONS = {"017": 10, "018": 25, "019": 50, "020": 100}
PAIR_MODELS = {
    "011": ["grid_gap"],
    "012": ["grid_gap", "q1_edge"],
    "013": ["grid_gap", "form_edge"],
    "014": ["grid_gap", "q1_edge", "form_edge"],
    "015": ["grid_gap", "start_edge"],
}


def podium_picks(scores, labels):
    """Rank by the positive class score. Break ties in the original grid order."""
    if not scores.index.equals(labels.index) or not scores.notna().all():
        raise ValueError("Expected one score per starter in label order.")
    for meeting, field in scores.groupby(level="meeting_key", sort=False):
        top = field.nlargest(3).index
        actual = labels.loc[field.index]
        if len(top) != 3 or actual.sum() != 3:
            raise ValueError(f"Invalid podium for {meeting}.")
        yield dict(meeting_key=meeting, hits=int(labels.loc[top].sum()),
                   picks=" ".join(top.get_level_values("driver_id")),
                   podium=" ".join(actual[actual == 1].index.get_level_values("driver_id")))


def run_model(splits, seed):
    config = Hyperparameters(hidden_sizes=(32, 16), seed=seed, max_epochs=100, patience=100)
    torch.manual_seed(seed)
    train = to_tensors(*splits["train"])
    validation = to_tensors(*splits["validation"])
    model = build_model(train[0].shape[1], config, num_classes=2)
    trainer = Q1Trainer(model, weighted_loss(train[1], num_classes=2), config)
    # Record the full curve. fit restores the lowest validation loss before scoring.
    history = trainer.fit(train, validation, verbose=False)
    history.attrs["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history.index.name = "epoch"
    best_epoch = history.Validation.idxmin()
    predictions = []
    for split, (X, y) in splits.items():
        logits, loss = trainer.evaluate(to_tensors(X, y))
        scores = pd.Series(logits.softmax(dim=1)[:, 1].numpy(), index=y.index)
        for row in podium_picks(scores, y):
            predictions.append(dict(row, split=split, loss=loss, best_epoch=best_epoch))
    return history.reset_index(), predictions


def resolution_comparison():
    """Sample each grid directly from the original lap. Reuse 100 points for controls."""
    predictions, curves = [], []
    context = set(ENGINEERED + CONTEXT + FLAGS)
    for name, points in RESOLUTIONS.items():
        numeric, flags, labels = podium_tables(points=points)
        for count in (10, 14, 18):
            groups = split_races(labels.index, ROOT / "data/config/events.json", count)
            keep = groups.ne("test") if count < 18 else groups.notna()
            splits, _ = prepare_splits(numeric.loc[keep], flags.loc[keep], labels.loc[keep], groups.loc[keep])
            columns = splits["train"][0].columns
            raw = columns[~columns.str.startswith("relative_speed_")]
            if len(raw) != 18 + 6 * points or not context.issubset(raw):
                raise ValueError("Expected 18 context inputs and six channels per point.")
            variants = {name: raw}
            if points == 100:
                variants["016"] = columns[columns.isin(context)]
                variants["003"] = columns
                for split, (X, y) in splits.items():
                    for row in podium_picks(-X.grid_position, y):
                        predictions.append(dict(row, model="Grid", window=count, split=split))
            for model, inputs in variants.items():
                print(f"{model} · {len(inputs)} inputs · {count} training races", flush=True)
                data = {key: (X[inputs], y) for key, (X, y) in splits.items()}
                for seed in SEEDS:
                    history, rows = run_model(data, seed)
                    meta = dict(model=model, window=count, seed=seed, inputs=len(inputs),
                                parameters=history.attrs["parameters"])
                    curves.append(history.assign(**meta, selected=history.epoch.eq(rows[0]["best_epoch"])))
                    predictions.extend(dict(row, **meta) for row in rows)
    history = pd.concat(curves, ignore_index=True)
    history["gap"] = history.Validation - history.Train
    return pd.DataFrame(predictions), history


def resolution_summary(scores, history):
    """Average over the same twelve validation races for every seed."""
    val = scores.loc[scores.split.eq("validation")]
    summary = val.groupby(["model", "window"]).hits.mean().unstack().add_prefix("val_")
    summary["validation"] = val.groupby("model").hits.mean()
    summary["seed_sd"] = val.groupby(["model", "seed"]).hits.mean().groupby("model").std()
    final = scores.loc[scores.window.eq(18)]
    for split, key in (("train", "train_18"), ("test", "retro_28")):
        summary[key] = final.loc[final.split.eq(split)].groupby("model").hits.mean()
    selected = history.loc[history.selected].groupby("model")
    summary["inputs"] = selected.inputs.first()
    summary["parameters"] = selected.parameters.first()
    summary["selected_gap"] = selected.gap.mean()
    summary["gap_100"] = history.loc[history.epoch.eq(100)].groupby("model").gap.mean()
    return summary.loc[["Grid", "016", *RESOLUTIONS, "003"]]


def compact_window(tables, count, variants, *, include_test=False):
    numeric, flags, labels = tables
    groups = split_races(labels.index, ROOT / "data/config/events.json", count)
    rows = groups.ne("test") if not include_test else groups.notna()
    splits, _ = prepare_splits(numeric.loc[rows], flags.loc[rows], labels.loc[rows], groups.loc[rows])
    records = []
    for split, (X, y) in splits.items():
        for row in podium_picks(-X.grid_position, y):
            records.append(dict(row, split=split, model="Grid"))
    for name, extra in variants.items():
        columns = ["grid_position", *extra]
        data = {key: (X[columns], y) for key, (X, y) in splits.items()}
        print(f"Train {count} races · {name} · {', '.join(columns)}", flush=True)
        for seed in SEEDS:
            _, predictions = run_model(data, seed)
            records.extend(dict(row, model=name, seed=seed) for row in predictions)
    return pd.DataFrame(records).assign(train_races=count)


def select_blocks(validation):
    """Prefer more winning windows, then mean hits, then lower test number."""
    hits = validation.groupby(["train_races", "model"]).hits.mean().unstack()
    gains = hits[list(BLOCKS)].sub(hits["Grid"], axis=0)
    ranking = pd.DataFrame({"wins": gains.gt(0).sum(), "hits": hits[list(BLOCKS)].mean()})
    return ranking.sort_values(["wins", "hits"], ascending=False, kind="stable").index[:2].tolist()


def compact_comparison():
    """Select the pair before scoring any of the last 28 races."""
    tables = compact_inputs()
    variants = {"Grid MLP": [], **BLOCKS}
    windows = (10, 14, 18)
    early = pd.concat([compact_window(tables, count, variants) for count in windows])
    validation = early.loc[early.split == "validation"]
    pair = select_blocks(validation)
    combined = {"010": BLOCKS[pair[0]] + BLOCKS[pair[1]]}
    print(f"Test 010 combines {pair[0]} and {pair[1]}", flush=True)
    extra = pd.concat([compact_window(tables, count, combined) for count in windows])
    validation = pd.concat([validation, extra.loc[(extra.split == "validation") & (extra.model == "010")]],
                           ignore_index=True)
    final = compact_window(tables, 18, {**variants, **combined}, include_test=True)
    return validation, final, pair


def compact_summary(validation, final):
    windows = validation.groupby(["model", "train_races"], sort=False).hits.mean().unstack()
    summary = windows.rename(columns=lambda count: f"val_{count}")
    summary["val_mean"] = windows.mean(axis=1)
    summary["val_wins"] = windows.gt(windows.loc["Grid"]).sum(axis=1)
    summary["train"] = final.loc[final.split == "train"].groupby("model").hits.mean()
    test = final.loc[final.split == "test"].copy()
    grid = test.loc[test.model == "Grid"].set_index("meeting_key").hits
    test["delta"] = test.hits - test.meeting_key.map(grid)
    summary["test"] = test.groupby("model").hits.mean()
    summary["net_hits"] = test.groupby("model").delta.mean() * len(grid)
    summary["better"] = test.delta.gt(0).groupby(test.model).mean() * len(grid)
    summary["worse"] = test.delta.lt(0).groupby(test.model).mean() * len(grid)
    return summary


def front_probability(train, upcoming, columns):
    """Fit a single sigmoid unit on earlier races. Fixed L2, no epoch selection."""
    known = train.dropna(subset=["front_won"])
    if set(known.front_won) != {0, 1} or columns not in PAIR_MODELS.values():
        raise ValueError("Expected pre-race inputs and both outcomes in training.")
    mean = known[columns].mean()
    scale = known[columns].std(ddof=0).replace(0, 1)

    def inputs(frame):
        values = (frame[columns] - mean) / scale
        return torch.tensor(values.to_numpy(), dtype=torch.float64)

    x, future = inputs(known), inputs(upcoming)
    y = torch.tensor(known.front_won.to_numpy(), dtype=torch.float64)
    if not torch.isfinite(x).all() or not torch.isfinite(future).all():
        raise ValueError("Missing or non-finite pair features.")
    weights = torch.zeros(x.size(1), dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ weights + bias, y)
        loss = loss + 0.01 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return torch.sigmoid(future @ weights + bias).numpy()


def teammate_comparison():
    pairs = teammate_inputs()
    dates = pd.read_json(ROOT / "data/config/events.json").set_index("meeting_key").dates.str[-1].sort_values()
    meetings = pairs.index.get_level_values("meeting_key")
    if (len(dates) != 50 or dates.isna().any() or not dates.is_unique or not dates.index.is_unique
            or set(dates.index) != set(meetings)):
        raise ValueError("Expected 50 distinct dated events with teammate pairs.")
    predictions = []
    for count in range(10, len(dates), 4):
        train = pairs.loc[meetings.isin(dates.index[:count])]
        upcoming = pairs.loc[meetings.isin(dates.index[count:count + 4])]
        scores = upcoming[["front_won", "both_classified"]].copy()
        scores["window"] = count
        scores["Grid"] = 1.0
        for name, columns in PAIR_MODELS.items():
            scores[name] = front_probability(train, upcoming, columns)
        predictions.append(scores)
    return pd.concat(predictions, verify_integrity=True)


def teammate_summary(predictions):
    scored = predictions.dropna(subset=["front_won"])
    results = []
    for split, rows in [("early", scored.loc[scored.window < 22]), ("later", scored.loc[scored.window >= 22])]:
        actual = rows.front_won.eq(1)
        for name in ["Grid", *PAIR_MODELS]:
            correct = rows[name].ge(0.5).eq(actual)
            delta = correct.astype(int) - actual.astype(int)
            windows = delta.groupby(rows.window).sum()
            results.append(dict(split=split, model=name, pairs=len(rows), hits=correct.sum(),
                                accuracy=correct.mean(), gained=delta.gt(0).sum(), lost=delta.lt(0).sum(),
                                better_windows=windows.gt(0).sum(), worse_windows=windows.lt(0).sum(),
                                both_hits=correct[rows.both_classified].sum(), both_n=rows.both_classified.sum(),
                                brier=(rows[name] - rows.front_won).pow(2).mean() if name != "Grid" else None))
    return pd.DataFrame(results).set_index(["split", "model"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compact", action="store_true", help="Test small feature groups against the grid.")
    mode.add_argument("--teammates", action="store_true", help="Predict which teammate finishes ahead.")
    mode.add_argument("--resolution", action="store_true", help="Compare Q1 lap resolutions in tests 016–020.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.resolution:
        scores, history = resolution_comparison()
        record_experiment(
            "Tests 016–020 · Q1 profile resolution",
            "016 uses 18 context inputs. 017–020 add six channels at 10/25/50/100 distance points. "
            "003 repeats 020 with relative speed added. MLP 32/16, dropout 0.30, Adam 0.001, batch 32, "
            "seeds 42–46. Fit preprocessing on training races only. Four races after 10/14/18 select "
            "the lowest weighted validation loss in 100 epochs. Gap = validation minus training loss, "
            "averaged across windows and seeds. Hits out of three, seed SD over 12-race means. "
            "Last 28 races reused after 18/4. Actual starters. Input width also changes parameter count.",
            resolution_summary(scores, history),
        )
        return
    if args.teammates:
        predictions = teammate_comparison()
        record_experiment(
            "Tests 011–015 · Teammate winner",
            "011 log(1 + grid gap), 012 adds tanh of Q1 gap as % of fastest starter, "
            "013 instead adds the difference in teammate win rates over five prior starts, 014 uses both. "
            "015 adds prior front-start rates to 011 after inspecting 011–014. Both histories use the "
            "last five starts, skipping undefined comparisons. Missing Q1 edge = 0, empty history = 0.5. "
            "One sigmoid unit, zero start, LBFGS up to 50 steps, "
            "mean BCE + 0.01 times squared weights. Train-only scaling. Refit after 10 races and every four "
            "thereafter. Three early windows and seven later windows on 28 previously seen races. "
            "History advances after each race. Actual starters only. A classified driver beats an unclassified "
            "teammate. Omit pairs with neither ranked. Both columns require two positions. "
            "Gains and losses vs front starter, ties favor front. Lower Brier is better.",
            teammate_summary(predictions),
        )
        return
    if args.compact:
        validation, final, pair = compact_comparison()
        record_experiment(
            "Tests 006–010 · Additional information beyond grid position",
            "006 gap to fastest Q1 (%), 007 teammate gap (s), 008 prior five team finishes, "
            f"009 relative braking share and positive acceleration, 010 combines {' + '.join(pair)} "
            "by windows beating Grid, then mean hits, then test number. Missing values use training means. "
            "32/16, Adam 0.001, batch 32, dropout 0.30, weighted loss, seeds 42–46. "
            "Each four-race validation window after 10/14/18 races also selects the best of 100 epochs. "
            "Final 18/4/28 split reuses previously examined races and actual starters. "
            "Hits out of three, validation wins vs Grid, test net hits and better/worse race counts "
            "vs Grid averaged over seeds. Pair selection is exploratory even if neither block wins.",
            compact_summary(validation, final),
        )
        return
    full, context = podium_inputs()
    reduced, pca = compress_profiles(full, context)
    records = []
    for split, (X, y) in full.items():
        for row in podium_picks(-X.grid_position, y):
            records.append(dict(row, split=split, model="Grid", inputs=1))

    variants = {"Positions": POSITIONS, "Form": ENGINEERED, "Telemetry": None, "PCA": None}
    for name, columns in variants.items():
        splits = reduced if name == "PCA" else full
        if columns:
            splits = {key: (X[columns], y) for key, (X, y) in full.items()}
        width = splits["train"][0].shape[1]
        print(f"{name}: {width} inputs", flush=True)
        for seed in SEEDS:
            _, predictions = run_model(splits, seed)
            for row in predictions:
                records.append(dict(row, model=name, inputs=width, seed=seed))

    scores = pd.DataFrame(records)
    summary = scores.groupby(["model", "split"], sort=False).hits.mean().unstack()
    summary["inputs"] = scores.groupby("model").inputs.first()
    record_experiment(
        "Binary Q1 podium",
        f"32/16, seeds 42–46, best of 100 epochs. PCA retained {pca.n_components_} components "
        f"({pca.explained_variance_ratio_.sum():.2%}). Mean hits on 18 training, "
        "4 validation and 28 previously examined test races.",
        summary,
    )


if __name__ == "__main__":
    main()
