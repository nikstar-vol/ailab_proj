"""Podium selection rules and comparisons with the starting grid."""

from itertools import permutations

import numpy as np
import pandas as pd


def _check_starters(index, labels):
    if (labels.empty or not index.equals(labels.index) or not index.is_unique
            or index.names != labels.index.names or index.names != ["meeting_key", "driver_id"]
            or index.to_frame(index=False).isna().any().any()):
        raise ValueError("Expected aligned, unique (meeting_key, driver_id) starter keys.")


def _check_ordered(X, y, logits):
    _check_starters(X.index, y)
    if logits is not None and (logits.shape != (len(y), 4) or not logits.isfinite().all()):
        raise ValueError("Expected four finite scores per aligned starter.")
    if not y.isin([0, 1, 2, 3]).all():
        raise ValueError("Expected podium positions 1–3 or class 0.")
    for position in (1, 2, 3):
        if not y.eq(position).groupby(level="meeting_key").sum().eq(1).all():
            raise ValueError(f"Expected exactly one P{position} per race.")


def ordered_podium(logits):
    # Relative to everyone finishing outside the podium, maximize joint log probability.
    gains = logits[:, 1:] - logits[:, :1]
    candidates = np.array(list(permutations(range(len(logits)), 3)))
    scores = gains[candidates, np.arange(3)].sum(axis=1)
    return candidates[scores.argmax()]


def race_results(X, y, logits=None):
    _check_ordered(X, y, logits)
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


def podium_hits(X_val, y_val, logits):
    # Count correct drivers, regardless of their order on the podium.
    _check_ordered(X_val, y_val, logits)
    results = pd.DataFrame(index=X_val.index)
    results["score"] = logits.softmax(dim=1)[:, 1:].sum(dim=1).numpy()
    results["grid"] = X_val["grid_position"]
    results["podium"] = y_val > 0

    hits = []
    for meeting, race in results.groupby("meeting_key"):
        mlp_hits = race.nlargest(3, "score")["podium"].sum()
        grid_hits = race.nsmallest(3, "grid")["podium"].sum()
        hits.append((meeting, mlp_hits, grid_hits))
    return pd.DataFrame(hits, columns=["Race", "MLP hits", "Grid hits"]).set_index("Race")


def podium_picks(scores, labels):
    """Rank by the positive class score. Break ties in the input order (grid order in the inventory)."""
    _check_starters(scores.index, labels)
    if not pd.api.types.is_numeric_dtype(scores) or scores.isna().any() or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per starter.")
    if not labels.isin([0, 1]).all():
        raise ValueError("Expected binary podium labels (0 or 1).")
    counts = labels.eq(1).groupby(level="meeting_key").sum()
    invalid = counts.index[counts.ne(3)]
    if len(invalid):
        raise ValueError(f"Expected three podium finishers for {invalid[0]}.")
    for meeting, field in scores.groupby(level="meeting_key", sort=False):
        top = field.nlargest(3).index
        actual = labels.loc[field.index]
        yield dict(meeting_key=meeting, hits=int(labels.loc[top].eq(1).sum()),
                   picks=" ".join(top.get_level_values("driver_id")),
                   podium=" ".join(actual[actual == 1].index.get_level_values("driver_id")))


def driver_changes(scores, reference="Grid", split="validation"):
    """Count individual correct selections added and removed, even in a draw."""
    val = scores.loc[scores.split.eq(split)]
    keys = ["window", "meeting_key"] if reference == "Grid" else ["window", "meeting_key", "seed"]
    base = val.loc[val.model.eq(reference), keys + ["hits", "picks"]]
    paired = val.loc[val.model.ne("Grid")].merge(
        base, on=keys, how="left", suffixes=("", "_ref"), validate="many_to_one")
    if paired.hits_ref.isna().any():
        raise ValueError("Missing reference prediction for a race.")
    actual = paired.podium.str.split().map(set)
    picks = paired.picks.str.split().map(set)
    ref = paired.picks_ref.str.split().map(set)
    paired["changed"] = picks != ref
    paired["gained"] = [len((a - b) & p) for a, b, p in zip(picks, ref, actual)]
    paired["lost"] = [len((b - a) & p) for a, b, p in zip(picks, ref, actual)]
    paired["net"] = paired.hits - paired.hits_ref
    if not paired.net.eq(paired.gained - paired.lost).all():
        raise ValueError("Paired hits disagree with podium membership.")
    totals = paired.groupby(["model", "seed"])[["changed", "gained", "lost", "net"]].sum()
    return totals.groupby("model").mean()


def race_hit_changes(rows, reference, models):
    """Phase 2 counts the net hit change per race before summing gains and losses."""
    keys = ["meeting_key"] if reference == "Grid" else ["meeting_key", "seed"]
    base = rows.loc[rows.model.eq(reference), keys + ["picks", "hits"]]
    paired = rows.loc[rows.model.isin(models)].merge(
        base, on=keys, how="left", suffixes=("", "_ref"), validate="many_to_one")
    if paired.hits_ref.isna().any():
        raise ValueError("Missing reference prediction for a race.")
    delta = paired.hits - paired.hits_ref
    paired["changed"] = paired.picks.str.split().map(set) != paired.picks_ref.str.split().map(set)
    paired["gained"] = delta.clip(lower=0)
    paired["lost"] = -delta.clip(upper=0)
    paired["net"] = delta
    totals = paired.groupby(["model", "seed"])[["changed", "gained", "lost", "net"]].sum()
    return totals.groupby("model").mean()
