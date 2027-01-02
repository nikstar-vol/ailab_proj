"""Tests 001–015. Binary podium models, compact inputs and teammate comparisons."""

import pandas as pd
import torch

from ai.neural_network.evaluation import podium_picks
from ai.preprocessing.podium_features import (
    ENGINEERED, POSITIONS, compact_inputs, podium_inputs, teammate_inputs,
)
from ai.preprocessing.q1_preprocessing import ROOT, compress_profiles
from ai.studies.common import SEEDS, WINDOWS, compact_window, run_model
from ai.studies.reporting import record_experiment

BLOCKS = {
    "006": ["gap_pct"],
    "007": ["teammate_delta"],
    "008": ["team_avg_finish"],
    "009": ["brake_share_pp", "accel_m_s2"],
}
PAIR_MODELS = {
    "011": ["grid_gap"],
    "012": ["grid_gap", "q1_edge"],
    "013": ["grid_gap", "form_edge"],
    "014": ["grid_gap", "q1_edge", "form_edge"],
    "015": ["grid_gap", "start_edge"],
}


def report_binary():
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


def form_comparison(splits):
    """Repeat 002 and widen its hidden layers in 005, holding the 14 features fixed."""
    data = {key: (X[ENGINEERED], y) for key, (X, y) in splits.items()}
    predictions = []
    for sizes in ((32, 16), (128, 64, 32)):
        name = "-".join(map(str, sizes))
        for seed in SEEDS:
            history, picks = run_model(data, seed, hidden_sizes=sizes)
            parameters = history.attrs["parameters"]
            print(f"{name} · {parameters:,} parameters · seed {seed} · best epoch {picks[0]['best_epoch']}")
            predictions.extend(dict(row, model=name, seed=seed, parameters=parameters) for row in picks)
    return pd.DataFrame(predictions)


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
    early = pd.concat([compact_window(tables, count, variants) for count in WINDOWS])
    validation = early.loc[early.split == "validation"]
    pair = select_blocks(validation)
    combined = {"010": BLOCKS[pair[0]] + BLOCKS[pair[1]]}
    print(f"Test 010 combines {pair[0]} and {pair[1]}", flush=True)
    extra = pd.concat([compact_window(tables, count, combined) for count in WINDOWS])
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


def report_compact():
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


def report_teammates():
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
