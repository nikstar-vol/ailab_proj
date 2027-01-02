"""Pre-race Q1 features and rolling form for podium and teammate experiments."""

import json

import numpy as np
import pandas as pd

from ai.preprocessing.q1_preprocessing import (
    CONTEXT, FLAGS, GRID, KEYS, ROOT, load_inputs, load_starters, prepare_splits, split_races,
)

POSITIONS = ["grid_position", "qualifying_position"]
FORM = ["driver_avg_finish", "driver_podium_rate", "driver_dnf_rate", "team_avg_finish"]
ENGINEERED = POSITIONS + [
    "q1_position", "q1_delta", "grid_penalty", "back_of_grid", "teammate_delta",
    "q1_missing", "teammate_missing", "history_missing",
] + FORM

START_FEATURES = POSITIONS + ["grid_penalty", "back_of_grid", "q1_missing", "teammate_missing", "profile_missing"]
GAPS = ["q1_delta", "third_delta", "teammate_delta"]
RELATIVE_GAPS = [name + "_pct" for name in GAPS]
LAP_SUMMARIES = ["brake_share_pp", "accel_m_s2"]
RECENT_FORM = FORM + ["team_podium_rate", "team_dnf_rate", "history_missing", "team_history_missing"]
DRIVER_VARIANTS = {
    "037": START_FEATURES + GAPS,
    "038": START_FEATURES + RELATIVE_GAPS,
    "039": START_FEATURES + GAPS + LAP_SUMMARIES,
    "040": START_FEATURES + GAPS + RECENT_FORM,
    "041": START_FEATURES + RELATIVE_GAPS + LAP_SUMMARIES + RECENT_FORM,
}


def race_records(root, *, target=None):
    """Read race outcomes in date order for labels and strictly lagged histories."""
    events = json.loads((root / "data/config/events.json").read_text(encoding="utf-8"))
    identities = json.loads((root / "data/config/drivers.json").read_text(encoding="utf-8"))
    # Meeting keys and driver codes refer to the starting-grid notes linked in docs/session.md.
    penalties = json.loads((root / "data/config/grid_penalties.json").read_text(encoding="utf-8"))
    rows = []
    for event in sorted(events, key=lambda e: e["dates"][-1]):
        meeting = event["meeting_key"]
        file = root / event["path"] / f"{event['stem']}_overview.json"
        overview = json.loads(file.read_text(encoding="utf-8"))
        drops = penalties[str(meeting)]
        entries = overview["drivers"]
        roster = entries + overview.get("non_starters", [])
        if overview["event"]["meeting_key"] != meeting or not set(drops) <= {d["driver"]["code"] for d in roster}:
            raise ValueError(f"Check the roster and grid penalties for {meeting}.")
        for entry in entries:
            driver, result = entry["driver"], entry["result"]
            drop = drops.get(driver["code"], 0)
            if drop != "back" and (type(drop) is not int or drop < 0):
                raise ValueError(f"Invalid grid penalty for {meeting}.")
            if type(result["dnf"]) is not bool:
                raise ValueError(f"Missing retirement status for {meeting}.")
            finish = result["finish_position"]
            position = finish if finish in (1, 2, 3) else 0
            if result["target"] != position:
                raise ValueError(f"Podium label disagrees with classification for {meeting}, {driver['code']}.")
            rows.append(dict(
                meeting_key=meeting, driver_id=identities[driver["name"]], team=driver["team"],
                grid_penalty=0 if drop == "back" else drop, back_of_grid=int(drop == "back"),
                finish=finish, dnf=int(result["dnf"]), podium=int(position > 0), position=position,
            ))
    records = pd.DataFrame(rows).set_index(KEYS)
    if not records.index.is_unique:
        raise ValueError("Duplicate starter in the overview files.")
    expected = records.pop("position")
    if target is not None:
        if set(records.index) != set(target.index) or not expected.eq(target.reindex(records.index)).all():
            raise ValueError("Starter keys or podium positions disagree with the overview files.")
    return records


def previous_five(values):
    return values.shift(1).rolling(5, min_periods=1).mean()


def form_features(records, *, team_rates=False):
    # Shift once per driver start and once per team weekend, before joining either teammate.
    driver = records.groupby(level="driver_id")[["finish", "podium", "dnf"]].transform(previous_five)
    driver.columns = FORM[:3]
    columns = ["finish", "podium", "dnf"] if team_rates else ["finish"]
    team = records.groupby(["meeting_key", "team"], sort=False)[columns].mean()
    prior = team.groupby(level="team", sort=False).transform(previous_five)
    keys = pd.MultiIndex.from_arrays([records.index.get_level_values("meeting_key"), records["team"]])
    driver["team_avg_finish"] = prior["finish"].reindex(keys).to_numpy()
    if team_rates:
        for key in ("podium", "dnf"):
            driver[f"team_{key}_rate"] = prior[key].reindex(keys).to_numpy()
    return driver


def race_features(numeric, records):
    lap = numeric["q1_s"]
    field = lap.groupby(level="meeting_key")
    teammates = lap.groupby(["meeting_key", records["team"]])
    if teammates.size().max() > 2:
        raise ValueError("Expected at most two starters per team.")
    data = records[["grid_penalty", "back_of_grid"]].copy()
    data["q1_position"] = field.rank(method="min")
    data["q1_delta"] = lap - field.transform("min")
    data["teammate_delta"] = 2 * lap - teammates.transform("sum", min_count=2)
    speed = numeric.filter(regex=r"^speed_\d+$")
    mean = speed.groupby(level="meeting_key").transform("mean")
    relative = (100 * (speed / mean - 1)).add_prefix("relative_")
    return pd.concat([data, relative], axis=1)


def podium_tables(root=ROOT, *, points=len(GRID), team_rates=False):
    numeric, flags, target = load_inputs(root, points)
    records = race_records(root, target=target)
    form = form_features(records, team_rates=team_rates).reindex(target.index)
    race = race_features(numeric, records.loc[target.index])
    flags["teammate_missing"] = race.teammate_delta.isna().astype(int)
    flags["history_missing"] = form.driver_podium_rate.isna().astype(int)
    numeric = pd.concat([numeric, form, race], axis=1)
    return numeric, flags, target.gt(0).astype(int)


def lap_summaries(numeric):
    """Deviations from the field median at the same meeting."""
    lap = numeric["q1_s"]
    # The profile is sampled in distance. Divide summed positive speed changes by lap time.
    speed = numeric.filter(regex=r"^speed_\d+$")
    gain = speed.diff(axis=1).clip(lower=0).sum(axis=1, min_count=1)
    braking = numeric.filter(regex=r"^brake_on_\d+$").mean(axis=1)
    summaries = pd.DataFrame(index=numeric.index)
    for key, values in [("brake_share_pp", 100 * braking), ("accel_m_s2", gain / 3.6 / lap)]:
        summaries[key] = values - values.groupby(level="meeting_key").transform("median")
    return summaries


def compact_inputs(root=ROOT):
    """Add small, circuit-relative summaries of the official best Q1 lap."""
    numeric, flags, labels = podium_tables(root)
    lap = numeric["q1_s"]
    fastest = lap.groupby(level="meeting_key").transform("min")
    if lap.dropna().le(0).any() or numeric.grid_position.isna().any():
        raise ValueError("Expected positive Q1 times and complete grid positions.")
    numeric["gap_pct"] = 100 * numeric.q1_delta / fastest
    numeric[LAP_SUMMARIES] = lap_summaries(numeric)
    columns = CONTEXT + ["gap_pct", "teammate_delta", "team_avg_finish"] + LAP_SUMMARIES
    return numeric[columns], flags, labels


def driver_inputs(root=ROOT, *, folder=None):
    """Build the five driver feature sets or the fixed 039 inputs from the expanded inventory."""
    if folder is None:
        numeric, flags, labels = podium_tables(root, team_rates=True)
    else:
        numeric, flags, target = load_inputs(root, folder=folder)
        inventory = pd.read_csv(folder / "q1.csv").set_index(KEYS)
        penalties = json.loads((root / "data/config/grid_penalties.json").read_text(encoding="utf-8"))
        drops = [penalties[str(k)].get(code, 0) for k, code in zip(inventory.index.get_level_values(0), inventory.code)]
        records = inventory[["team"]].copy()
        records["grid_penalty"] = [0 if value == "back" else value for value in drops]
        records["back_of_grid"] = [int(value == "back") for value in drops]
        numeric = pd.concat([numeric, race_features(numeric, records)], axis=1)
        flags["teammate_missing"] = numeric.teammate_delta.isna().astype(int)
        labels = target.gt(0).astype(int)
    lap = numeric.q1_s
    field = lap.groupby(level="meeting_key")
    grid = numeric.grid_position
    if (field.count().lt(3).any() or lap.dropna().le(0).any() or not np.isfinite(grid).all()
            or grid.le(0).any() or grid.groupby(level="meeting_key").nunique().ne(field.size()).any()):
        raise ValueError("Expected complete grids and at least three valid positive Q1 times per race.")
    # Ties occupy separate slots. Faster starters have a negative gap to third.
    numeric["third_delta"] = lap - field.transform(lambda times: times.nsmallest(3).iloc[-1])
    fastest = field.transform("min")
    numeric[RELATIVE_GAPS] = numeric[GAPS].div(fastest, axis=0) * 100
    numeric[LAP_SUMMARIES] = lap_summaries(numeric)
    flags["back_of_grid"] = numeric.back_of_grid
    if folder is not None:
        return numeric[CONTEXT + ["grid_penalty"] + GAPS + LAP_SUMMARIES], flags, labels
    flags["team_history_missing"] = numeric.team_podium_rate.isna().astype(int)
    columns = CONTEXT + ["grid_penalty"] + GAPS + RELATIVE_GAPS + LAP_SUMMARIES
    columns += [key for key in RECENT_FORM if key not in flags]
    return numeric[columns], flags, labels


def teammate_features(starters):
    """Start with chronological starter rows. Represent each pair by its front starter."""
    grid, lap, finish = starters.grid_position, starters.q1_s, starters.finish
    if (not starters.index.is_unique or starters.team.isna().any() or grid.isna().any()
            or grid.le(0).any() or lap.dropna().le(0).any() or finish.dropna().le(0).any()):
        raise ValueError("Invalid starter, team, grid position, Q1 time or classification.")
    groups = ["meeting_key", "team"]
    teams = starters.groupby(groups, sort=False)
    size = teams.grid_position.transform("size")
    if (size.gt(2).any() or teams.grid_position.transform("nunique").ne(size).any()
            or teams.finish.transform("nunique").ne(teams.finish.transform("count")).any()):
        raise ValueError("Expected distinct positions within each team of one or two starters.")

    # An official position beats no position. Two unclassified drivers have no label.
    valid = size.eq(2) & teams.finish.transform("count").gt(0)
    win = finish.eq(teams.finish.transform("min")).astype(float).where(valid)
    front = grid.eq(teams.grid_position.transform("min")) & size.eq(2)
    features = pd.DataFrame(index=starters.index)
    features["grid_gap"] = np.log1p(teams.grid_position.transform("max") - grid)
    # A missing comparison gives neither teammate an advantage.
    lap_delta = teams.q1_s.transform("sum", min_count=2) - 2 * lap
    fastest = lap.groupby(level="meeting_key").transform("min")
    features["q1_edge"] = np.tanh(100 * lap_delta / fastest).fillna(0)
    for key, outcome in [("form_edge", win), ("start_edge", front.astype(float).where(size.eq(2)))]:
        history = outcome.groupby(level="driver_id").transform(previous_five).fillna(0.5)
        features[key] = 2 * history - history.groupby(["meeting_key", starters.team]).transform("sum")
    features["front_won"] = win
    features["both_classified"] = teams.finish.transform("count").eq(2)
    return features.loc[front]


def teammate_inputs(root=ROOT):
    features, target, _ = load_starters(root / "data/derived")
    records = race_records(root, target=target)
    return teammate_features(records.join(features[["grid_position", "q1_s"]], how="left"))


def podium_inputs(root=ROOT):
    numeric, flags, labels = podium_tables(root)
    groups = split_races(labels.index, root / "data/config/events.json")
    splits, _ = prepare_splits(numeric, flags, labels, groups)
    context = list(dict.fromkeys(ENGINEERED + CONTEXT + FLAGS))
    return splits, context
