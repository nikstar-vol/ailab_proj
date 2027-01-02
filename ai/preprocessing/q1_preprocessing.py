"""Prepare Q1 features in memory using the same race split as notebook 02."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["meeting_key", "driver_id"]
CONTEXT = ["grid_position", "qualifying_position", "q1_s", "q1_min_speed_kmh", "q1_max_speed_kmh"]
FLAGS = ["q1_missing", "profile_missing"]
GRID = np.linspace(0, 1, 100)
CHANNELS = ["speed", "rpm", "throttle", "n_gear", "brake_on", "drs_12_or_14"]


def distance_m(time: np.ndarray, speed_kmh: np.ndarray) -> np.ndarray:
    """Integrate speeds in km/h over elapsed seconds using the trapezoidal rule."""
    speed = speed_kmh / 3.6
    dt = np.diff(time)
    if len(time) < 2 or not (dt > 0).all() or not (speed > 0).all():
        raise ValueError("Expected increasing times and positive speeds on a Q1 lap.")
    steps = (speed[:-1] + speed[1:]) / 2 * dt
    return np.r_[0, steps.cumsum()]


def resample(profile: dict, points: int = len(GRID)) -> np.ndarray:
    """Return six channel rows sampled at equal fractions of the lap distance."""
    if not isinstance(points, int) or points < 2:
        raise ValueError("A lap needs at least two distance points.")
    grid = np.linspace(0, 1, points)
    car = pd.DataFrame(profile["telemetry"]).copy()
    time = car["t_s"].to_numpy()
    speed = car["speed"].to_numpy()
    duration = profile["window"]["duration_s"]

    distance = distance_m(time, speed)
    if time[0] < 0 or time[-1] > duration:
        raise ValueError("Telemetry outside the Q1 lap window.")
    distance += time[0] * speed[0] / 3.6
    total = distance[-1] + (duration - time[-1]) * speed[-1] / 3.6
    position = distance / total
    previous = np.searchsorted(position, grid, side="right") - 1
    previous = previous.clip(min=0)

    car["throttle"] = car["throttle"].clip(0, 100)
    car["brake_on"] = car["brake"] > 0
    car["drs_12_or_14"] = car["drs"].isin([12, 14])
    continuous = [np.interp(grid, position, car[name]) for name in CHANNELS[:3]]
    states = car[CHANNELS[3:]].to_numpy(dtype=float)[previous].T
    return np.vstack(continuous + [states])


def load_starters(folder: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Align the four local tables in inventory order before selecting features."""
    required = ("q1.csv", "features.csv", "targets.csv", "q1_samples.jsonl")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing local inputs in {folder}: {', '.join(missing)}. See docs/reproduction.md.")
    inventory = pd.read_csv(folder / "q1.csv").set_index(KEYS)
    features = pd.read_csv(folder / "features.csv").set_index(KEYS)
    targets = pd.read_csv(folder / "targets.csv").set_index(KEYS)
    samples = pd.read_json(folder / "q1_samples.jsonl", lines=True).set_index(KEYS)

    starters = inventory.index
    if starters.to_frame(index=False).isna().any().any():
        raise ValueError("Missing starter key.")
    for table in (inventory, features, targets, samples):
        if not table.index.is_unique or set(table.index) != set(starters):
            raise ValueError("Expected the same unique starter keys in all four files.")

    df = features.loc[starters].copy()
    y = targets.loc[starters, "target"].copy()
    laps = samples.loc[starters, "profile"].copy()
    df["profile_missing"] = laps.isna().astype(int)

    for column in ("grid_position", "qualifying_position", "q1_s"):
        if not df[column].equals(inventory[column]):
            raise ValueError(f"{column} disagrees with the inventory.")
    grid = df["grid_position"]
    if (not np.isfinite(grid).all() or grid.le(0).any()
            or grid.groupby(level="meeting_key").diff().le(0).any()):
        raise ValueError("Expected positive, strictly increasing grid positions within each race.")
    if not laps.notna().equals(inventory["telemetry_count"].gt(0)):
        raise ValueError("Q1 profiles disagree with the inventory.")
    if not df["q1_missing"].equals(samples.loc[starters, "q1_missing"]):
        raise ValueError("Q1 missing flags disagree with the sample records.")
    if not df["q1_missing"].equals(df["q1_s"].isna().astype(int)):
        raise ValueError("Q1 missing flags disagree with official times.")
    podium = pd.crosstab(y.index.get_level_values("meeting_key"), y).reindex(columns=[1, 2, 3])
    if not y.isin([0, 1, 2, 3]).all() or not podium.eq(1).all().all():
        raise ValueError("Expected exactly one P1, P2 and P3 per race.")
    return df, y, laps


def split_races(starters: pd.MultiIndex, events_file: Path, train_races: int = 18) -> pd.Series:
    """Assign each whole race by date, reserving four events for validation."""
    events = pd.read_json(events_file).set_index("meeting_key")
    dates = pd.to_datetime(events["dates"].str[-1]).sort_values()
    meetings = starters.get_level_values("meeting_key")
    if not dates.index.is_unique or dates.isna().any() or set(dates.index) != set(meetings):
        raise ValueError("Race dates must cover exactly the starter events.")
    validation_end = train_races + 4
    if not 0 < train_races or len(dates) <= validation_end:
        raise ValueError("Expected training races, four validation races and a later test set.")
    if any(dates.iloc[i - 1] == dates.iloc[i] for i in (train_races, validation_end)):
        raise ValueError("Expected three chronological splits with distinct race dates.")

    split = pd.Series("test", index=dates.index)
    split.iloc[:train_races] = "train"
    split.iloc[train_races:validation_end] = "validation"
    return split.reindex(meetings).set_axis(starters)


def load_inputs(root, points=len(GRID), *, folder=None):
    df, y, laps = load_starters(root / "data/derived" if folder is None else folder)

    columns = [f"{name}_{i:03d}" for name in CHANNELS for i in range(points)]
    profiles = pd.DataFrame(np.nan, index=df.index, columns=columns)
    available = laps.dropna()
    if available.empty:
        raise ValueError("No Q1 profiles available.")
    profiles.loc[available.index] = np.stack([resample(lap, points).ravel() for lap in available])
    if not np.isfinite(profiles.loc[available.index]).all().all():
        raise ValueError("Non-finite telemetry in a recorded profile.")

    numeric = pd.concat([df[CONTEXT], profiles], axis=1)
    return numeric, df[FLAGS], y


def prepare_splits(numeric, flags, y, groups):
    """Estimate all preprocessing parameters from this window's training starters."""
    if not all(numeric.index.equals(table.index) for table in (flags, y, groups)):
        raise ValueError("Features, flags, labels and split assignments must share starter order.")
    train = numeric.loc[groups == "train"]
    if train.isna().all().any():
        raise ValueError("Cannot calculate a training mean for an entirely missing feature.")

    # A missing value between 70 and 90 becomes 80, then zero after centering.
    preprocessor = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
    ).set_output(transform="pandas")
    preprocessor.fit(train)
    scaled = preprocessor.transform(numeric)

    # Keep missingness flags unscaled and preserve the feature order for checkpoints.
    X = pd.concat([scaled[CONTEXT], flags, scaled.drop(columns=CONTEXT)], axis=1)
    if not X.index.equals(y.index) or not np.isfinite(X).all().all():
        raise ValueError("Invalid model inputs or misaligned labels.")

    splits = {}
    for name in groups.unique():
        rows = groups == name
        splits[name] = X.loc[rows], y.loc[rows]
    return splits, preprocessor


def compress_profiles(splits, context=None):
    """Fit PCA on the training profile only and keep context columns separate."""
    if context is None:
        context = CONTEXT + FLAGS
    train = splits["train"][0].drop(columns=context)
    pca = PCA(n_components=0.95, svd_solver="full").set_output(transform="pandas")
    pca.fit(train)
    compressed = {}
    for name, (X, y) in splits.items():
        profiles = pca.transform(X.drop(columns=context))
        compressed[name] = pd.concat([X[context], profiles], axis=1), y
    return compressed, pca


def prepare_data(root=ROOT):
    numeric, flags, y = load_inputs(root)
    groups = split_races(numeric.index, root / "data/config/events.json")
    return prepare_splits(numeric, flags, y, groups)


if __name__ == "__main__":
    splits, _ = prepare_data()
    for name, (X, y) in splits.items():
        print(name, X.shape, y.shape)
