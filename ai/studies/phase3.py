"""Tests 037–055. Race models, objectives, training history and pretraining."""

import numpy as np
import pandas as pd

from ai.neural_network.evaluation import driver_changes, podium_picks
from ai.neural_network.training import RACE_EPOCHS, pretrain_grid, run_race_model
from ai.preprocessing.historical_grids import historical_grids
from ai.preprocessing.podium_features import DRIVER_VARIANTS, driver_inputs
from ai.preprocessing.q1_preprocessing import ROOT, prepare_splits, split_races
from ai.studies.common import SEEDS, WINDOWS, compact_window
from ai.studies.phase2 import phase_two_reference
from ai.studies.reporting import record_experiment

ARCHITECTURES = {"042": "individual", "043": "sets", "044": "single", "045": "multi", "046": "transformer"}
OBJECTIVES = {"047": "binary", "048": "pair", "049": "list", "050": "combined"}

# Freeze each validation selection before the next comparison.
SELECTED_FEATURES = "039"
RACE_CONFIGS = {name: (SELECTED_FEATURES, arch, "weighted") for name, arch in ARCHITECTURES.items()}
SELECTED_ARCHITECTURE = "043"
LOSS_CONFIGS = {SELECTED_ARCHITECTURE: RACE_CONFIGS[SELECTED_ARCHITECTURE]}
LOSS_CONFIGS.update({name: (SELECTED_FEATURES, ARCHITECTURES[SELECTED_ARCHITECTURE], objective)
                     for name, objective in OBJECTIVES.items()})
RACE_SETTINGS = (
    "Features 039 on actual starters, training-only mean imputation and scaling, flags unchanged. "
    "Width 16, ReLU, dropout 0.30, Adam 0.001, four whole races per batch, 40 fixed epochs, seeds 42–46. "
    "Mean loss by race. Validate on four races after 10/14/18, exclude races 23–50. "
    "Hits out of three, exact unordered rate, seed SD of 12-race means, validation minus training loss. "
    "Changed trios and individual hits gained/lost versus grid per 12 races, averaged over seeds. "
    "Select by mean hits, then windows beating grid, then fewer parameters. Reused validation races."
)
FINAL_MODEL = "048"
FINAL_CONFIG = {FINAL_MODEL: LOSS_CONFIGS[FINAL_MODEL]}


def race_comparison(configs, *, windows=WINDOWS, include_test=False, history_size=None, tables=None):
    if tables is None:
        tables = driver_inputs()
    variants = {name: DRIVER_VARIANTS[features][1:] for name, (features, _, _) in configs.items()}
    models = {name: (architecture, loss) for name, (_, architecture, loss) in configs.items()}
    curves = []
    results = [compact_window(tables, n, variants, include_test=include_test and n == 18,
                              curves=curves, models=models, history_size=history_size) for n in windows]
    scores = pd.concat(results, ignore_index=True).rename(columns={"train_races": "window"})
    history = pd.concat(curves, ignore_index=True)
    history["gap"] = history.Validation - history.Train
    return scores, history


def driver_comparison(*, include_combined=True):
    """Run 037–041 or stop at 040 for the five-test notebook."""
    return race_comparison({name: (name, "driver", "weighted") for name in DRIVER_VARIANTS
                            if include_combined or name != "041"})


def driver_summary(scores, history):
    val = scores.loc[scores.split.eq("validation")]
    summary = val.groupby(["model", "window"]).hits.mean().unstack().add_prefix("val_")
    summary["validation"] = val.groupby("model").hits.mean()
    summary["seed_sd"] = val.groupby(["model", "seed"]).hits.mean().groupby("model").std()
    summary["exact_rate"] = val.hits.eq(3).groupby(val.model).mean()
    train = scores.loc[scores.split.eq("train") & scores.window.eq(18)]
    summary["train_18"] = train.groupby("model").hits.mean()
    selected = history.loc[history.selected].groupby("model")
    summary["inputs"] = selected.inputs.first()
    summary["parameters"] = selected.parameters.first()
    summary["loss_gap"] = selected.gap.mean()
    return summary.join(driver_changes(scores)).loc[["Grid", *sorted(selected.groups)]]


def choose_variant(summary):
    """Maximize mean hits, then winning windows, then prefer fewer parameters."""
    values = summary.filter(regex="^val_")
    rank = summary.drop(index="Grid").copy()
    rank["wins"] = values.gt(values.loc["Grid"]).sum(axis=1)
    return rank.sort_values(["validation", "wins", "parameters"], ascending=[False, False, True],
                            kind="stable").index[0]


def history_curve():
    tables = driver_inputs()
    labels = tables[2]
    events = pd.read_json(ROOT / "data/config/events.json").set_index("meeting_key").dates.str[-1].sort_values()
    rows = []
    for size in (6, 9, 12, 15, 18):
        scores, history = race_comparison(FINAL_CONFIG, windows=(18,), history_size=size, tables=tables)
        train = scores.loc[scores.split.eq("train") & scores.model.eq("Grid"), "meeting_key"]
        valid = scores.loc[scores.split.eq("validation") & scores.model.eq("Grid"), "meeting_key"]
        if set(train) != set(events.index[18 - size:18]) or set(valid) != set(events.index[18:22]):
            raise ValueError("History subsets must end at race 18 and validate on races 19–22.")
        y = labels.loc[labels.index.get_level_values("meeting_key").isin(train)]
        summary = driver_summary(scores, history)
        row = summary.loc[FINAL_MODEL, ["train_18", "validation", "seed_sd", "loss_gap", "net"]].to_dict()
        rows.append(dict(races=size, starts=len(y), positives=int(y.sum()), grid=summary.loc["Grid", "validation"],
                         **row))
    return pd.DataFrame(rows).set_index("races").rename(columns={"train_18": "train"})


def expanded_history(folder=ROOT / "data/derived/all_70"):
    """Use the training API's validation slot for the ten retrospective races of 052."""
    numeric, flags, labels = driver_inputs(folder=folder)
    dates = pd.read_json(folder / "events.json").set_index("meeting_key").dates.str[-1].sort_values()
    meetings = labels.index.get_level_values("meeting_key")
    if (len(dates) != 70 or not dates.index.is_unique or not dates.is_unique or dates.isna().any()
            or set(meetings) != set(dates.index)):
        raise ValueError("Expected 70 distinct dated races matching the inventory.")
    rows = []
    for size in (20, 25, 30, 35, 40, 60):
        train = meetings.isin(dates.index[60-size:60])
        valid = meetings.isin(dates.index[60:])
        keep = train | valid
        groups = pd.Series(np.where(train, "train", "validation"), index=labels.index)
        splits, _ = prepare_splits(numeric.loc[keep], flags.loc[keep], labels.loc[keep], groups.loc[keep])
        data = {key: (X[DRIVER_VARIANTS["039"]], y) for key, (X, y) in splits.items()}
        X, y = data["validation"]
        grid = list(podium_picks(-X.grid_position, y))
        predictions = [dict(row, model="Grid", split="validation") for row in grid]
        gaps = []
        for seed in SEEDS:
            history, picks = run_race_model(data, seed, "sets", "pair")
            predictions.extend(dict(row, model="048", seed=seed) for row in picks)
            gaps.append(history.Validation.iloc[-1] - history.Train.iloc[-1])
        scores = pd.DataFrame(predictions).assign(window=size)
        val = scores.loc[scores.model.eq("048") & scores.split.eq("validation")]
        changes = driver_changes(scores).loc["048"]
        rows.append(dict(races=size, starts=int(train.sum()), positives=int(labels.loc[train].sum()),
                         grid=np.mean([r["hits"] for r in grid]), train=scores.loc[scores.split.eq("train")].hits.mean(),
                         validation=val.hits.mean(), seed_sd=val.groupby("seed").hits.mean().std(),
                         exact_rate=val.hits.eq(3).mean(), loss_gap=np.mean(gaps), **changes.to_dict()))
    return pd.DataFrame(rows).set_index("races")


def pretraining_comparison():
    records = historical_grids()
    pretrained = {seed: pretrain_grid(records, seed) for seed in SEEDS}
    numeric, flags, labels = driver_inputs()
    full = DRIVER_VARIANTS["039"]
    compact = [name for name in full if name not in ("brake_share_pp", "accel_m_s2")]
    predictions, curves = [], []
    for count in WINDOWS:
        groups = split_races(labels.index, ROOT / "data/config/events.json", count)
        keep = groups.ne("test")
        splits, _ = prepare_splits(numeric.loc[keep], flags.loc[keep], labels.loc[keep], groups.loc[keep])
        for split, (X, y) in splits.items():
            for row in podium_picks(-X.grid_position, y):
                predictions.append(dict(row, model="Grid", window=count, split=split))
        for name, columns in (("048", full), ("053", full), ("054", compact), ("055", compact)):
            data = {key: (X[columns], y) for key, (X, y) in splits.items()}
            for seed in SEEDS:
                source = pretrained[seed] if name in ("053", "055") else None
                history, picks = run_race_model(data, seed, "sets", "pair", pretrained=source)
                meta = dict(model=name, seed=seed, window=count)
                predictions.extend(dict(row, **meta) for row in picks)
                curves.append(history.assign(**meta, inputs=len(columns), parameters=history.attrs["parameters"],
                                             selected=history.epoch.eq(RACE_EPOCHS)))
    history = pd.concat(curves, ignore_index=True)
    history["gap"] = history.Validation - history.Train
    return pd.DataFrame(predictions), history


def final_comparison():
    scores, _ = race_comparison(FINAL_CONFIG, include_test=True)
    reference, _ = phase_two_reference("026", include_test=True)
    scores = pd.concat([scores, reference], ignore_index=True)
    summary = {}
    for split in ("validation", "test"):
        part = scores.loc[scores.split.eq(split)]
        hits = part.groupby("model").hits
        by_seed = part.groupby(["model", "seed"]).hits.mean()
        table = hits.mean().to_frame("hits")
        table["seed_sd"] = by_seed.groupby("model").std()
        table["exact_rate"] = part.hits.eq(3).groupby(part.model).mean()
        summary["retro_28" if split == "test" else "validation_12"] = table.join(
            driver_changes(scores, split=split))
        period = "Retrospective" if split == "test" else "Validation"
        print(f"{period} hits by race, averaged across seeds")
        print(part.groupby(["window", "meeting_key", "model"]).hits.mean().unstack().to_string())
    return pd.concat(summary)


def report_races(title, settings, configs, control):
    scores, history = race_comparison(configs)
    summary = driver_summary(scores, history)
    chosen = choose_variant(summary)
    record_experiment(title, f"{settings} {RACE_SETTINGS} Selected {chosen}.", summary)
    print(f"Validation totals against {control}")
    print(driver_changes(scores, control).round(3))
    print("Validation hits by race, averaged across seeds")
    val = scores.loc[scores.split.eq("validation")]
    print(val.groupby(["window", "meeting_key", "model"]).hits.mean().unstack())
    print("Selected", chosen)


def report_driver_features():
    scores, history = driver_comparison()
    summary = driver_summary(scores, history)
    record_experiment(
        "Tests 037–041 · Driver features",
        "037 uses grid and qualifying positions, penalties, missing flags and signed Q1 gaps "
        "to fastest, third and teammate in seconds. 038 replaces gaps with percent of fastest. "
        "039 adds field-median deviations in braking share (pp) and positive speed gain per lap "
        "second (m/s²) to 037. 040 adds mean finish, podium and DNF rates over five earlier driver "
        "starts and team weekends to 037. 041 combines 038 with both blocks. Training-only mean "
        "imputation and scaling, binary flags unchanged. MLP 32/16, dropout 0.30, Adam 0.001, "
        "four races per batch, seeds 42–46. Fixed 40 epochs, weighted BCE (training negatives per "
        "positive), averaged by race. Four races after 10/14/18 score hits out of three. "
        "SD across five 12-race means. Gap = validation "
        "minus training loss. Exact rate ignores order. Changes and gains/losses against the grid "
        "are totals over 12 races averaged across seeds. Actual starters. Last 28 excluded.",
        summary,
    )
    print("Selected features", choose_variant(summary))
    print("Validation totals against 037")
    print(driver_changes(scores, "037").round(3))
    val = scores.loc[scores.split.eq("validation")]
    print("Validation hits by race, averaged across seeds")
    print(val.groupby(["window", "meeting_key", "model"]).hits.mean().unstack())


def report_race_models():
    report_races("Tests 042–046 · Race architectures",
                 "042 individual 16/16 control, 043 Deep Sets with masked mean and nonlinear head, "
                 "044/045 residual attention with 1/4 heads, 046 one Transformer block with four heads "
                 "and 32 feed-forward units. Weighted BCE with training negatives per positive.",
                 RACE_CONFIGS, "042")


def report_race_losses():
    report_races("Tests 047–050 · Deep Sets objectives",
                 "Repeat 043 weighted BCE, 047 unweighted BCE, 048 pairwise logistic, "
                 "049 listwise cross-entropy with uniform podium mass, 050 equal parts 047 and 048. "
                 "Loss gaps have different scales.", LOSS_CONFIGS, SELECTED_ARCHITECTURE)


def report_race_history():
    record_experiment(
        "Test 051 · Training history",
        "Frozen 048, features 039, Deep Sets 16/16, pairwise logistic loss by race. "
        "Last 6/9/12/15/18 races through race 18. Refit imputation and scaling within each subset. "
        "Adam 0.001, dropout 0.30, batches of four races, 40 epochs, seeds 42–46. "
        "Hits and seed SD on races 19–22, net hits versus grid over four races. Actual starters. "
        "Older seasons, circuit mix and optimizer step counts also vary. No epoch or subset selection.",
        history_curve(),
    )


def report_race_final():
    record_experiment(
        "Phase 3 · Frozen comparison",
        "048 uses 039 features and Deep Sets 16/16 with pairwise logistic loss, four races per batch, "
        "40 fixed epochs. Repeat 026 with training-only 80% profile PCA and 32/16 MLP, batch 32, "
        "minimum weighted validation loss over 100 epochs. Both use training-only preprocessing, "
        "Adam 0.001, dropout 0.30 and seeds 42–46. Validation on four races after 10/14/18. "
        "Retrospective races 23–50 use models trained on 1–18. Mean hits, SD across seed means, "
        "exact unordered rate, changed trios and individual gains/losses per split averaged over seeds. "
        "Actual starters, reused races and different training schedules limit interpretation.",
        final_comparison(),
    )


def report_expanded_history():
    record_experiment(
        "Test 052 · Expanded training history",
        "Frozen 048 with features 039, Deep Sets 16/16, pairwise logistic loss, Adam 0.001, "
        "dropout 0.30, four races per batch, 40 fixed epochs and seeds 42–46. "
        "Train on the last 20/25/30/35/40/60 races through race 60. Fit means and scales on each "
        "training subset. Evaluate on the same ten previously examined races 61–70. "
        "Mean hits out of three, exact unordered rate, seed SD, retrospective minus training loss "
        "and individual correct drivers gained/lost against grid averaged over seeds. "
        "Season mix and optimizer steps also vary.",
        expanded_history().rename(columns={"validation": "retro_10"}),
    )


def report_pretraining():
    scores, history = pretraining_comparison()
    summary = driver_summary(scores, history)
    record_experiment(
        "Tests 053–055 · Historical grid pretraining",
        "Repeat 048 with 039 inputs. 053 pretrains on 2022 grids, 054 removes braking and acceleration "
        "from 048, 055 pretrains with the same reduced inputs at fine-tuning. Shared Deep Sets encoder, "
        "equal pairwise podium and binary DNF losses during pretraining, pairwise loss thereafter. "
        "Adam 0.001, dropout 0.30, batches of four races, 40 epochs per stage, seeds 42–46. "
        "Scale on each training set only. Train on the first 10/14/18 original races and evaluate "
        "on the next four. Reused validation races. Changes against grid over 12 races per seed.",
        summary,
    )
    val = scores.loc[scores.split.eq("validation")]
    print(val.groupby(["window", "meeting_key", "model"]).hits.mean().unstack())
    print("Paired changes against 048")
    print(driver_changes(scores, "048"))
