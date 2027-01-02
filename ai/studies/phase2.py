"""Tests 016–036. Profile resolution, PCA, capacity and representation analysis."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.random_projection import GaussianRandomProjection

from ai.neural_network.evaluation import podium_picks
from ai.preprocessing.podium_features import ENGINEERED, podium_tables
from ai.preprocessing.q1_preprocessing import CONTEXT, FLAGS, ROOT, compress_profiles, prepare_splits, split_races
from ai.studies.common import SEEDS, WINDOWS, run_model
from ai.studies.reporting import record_experiment

RESOLUTIONS = {"017": 10, "018": 25, "019": 50, "020": 100}
MATCHED_RESOLUTIONS = {"022": 10, "023": 25, "024": 50, "025": 100}
# With 16 units in layer two, (inputs + 17) * width + 50 targets 12,115 parameters.
MATCHED_WIDTHS = {"021": 345, "022": 127, "023": 65, "024": 36, "025": 19}
PCA_TARGETS = {"026": .80, "027": .90, "028": .95}
RANDOM_CONTROLS = {"029": "026", "030": "028"}
CAPACITY = {"020": (32, 16), "031": (8,), "032": (128, 64), "033": (32, 16)}
# Test 036 uses the same 618 inputs as 020. Including biases:
# 619 * 256 + 257 * 160 + 161 * 2 = 199,906 trainable parameters.
LARGE_HIDDEN = (256, 160)


def resolution_comparison(*, matched=False):
    """Sample each grid directly from the original lap. Reuse 100 points for controls."""
    predictions, curves = [], []
    context = set(ENGINEERED + CONTEXT + FLAGS)
    resolutions = MATCHED_RESOLUTIONS if matched else RESOLUTIONS
    for name, points in resolutions.items():
        numeric, flags, labels = podium_tables(points=points)
        for count in WINDOWS:
            groups = split_races(labels.index, ROOT / "data/config/events.json", count)
            keep = groups.ne("test") if count < 18 else groups.notna()
            splits, _ = prepare_splits(numeric.loc[keep], flags.loc[keep], labels.loc[keep], groups.loc[keep])
            columns = splits["train"][0].columns
            raw = columns[~columns.str.startswith("relative_speed_")]
            if len(raw) != 18 + 6 * points or not context.issubset(raw):
                raise ValueError("Expected 18 context inputs and six channels per point.")
            variants = {name: raw}
            if points == 100:
                variants["021" if matched else "016"] = columns[columns.isin(context)]
                if not matched:
                    variants["003"] = columns
                for split, (X, y) in splits.items():
                    for row in podium_picks(-X.grid_position, y):
                        predictions.append(dict(row, model="Grid", window=count, split=split))
            for model, inputs in variants.items():
                width = MATCHED_WIDTHS[model] if matched else 32
                print(f"{model} · {len(inputs)} inputs · {width}/16 hidden · {count} training races", flush=True)
                data = {key: (X[inputs], y) for key, (X, y) in splits.items()}
                for seed in SEEDS:
                    history, rows = run_model(data, seed, hidden_sizes=(width, 16))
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
    if "036" in summary.index:
        return summary.loc[["Grid", "036"]]
    if "031" in summary.index:
        return summary.loc[["Grid", *CAPACITY]]
    if "026" in summary.index:
        # The retained width varies with the training window.
        sizes = history.groupby(["model", "window"]).inputs.first().unstack() - 18
        summary = summary.drop(columns=["inputs", "parameters"]).join(sizes.add_prefix("k_"))
        return summary.loc[["Grid", "020", *PCA_TARGETS, *RANDOM_CONTROLS]]
    if "021" in summary.index:
        return summary.loc[["Grid", *MATCHED_WIDTHS]]
    return summary.loc[["Grid", "016", *RESOLUTIONS, "003"]]


def profile_windows():
    """Keep the exact input order of 020 and prepare each window independently."""
    numeric, flags, labels = podium_tables(points=100)
    for count in WINDOWS:
        groups = split_races(labels.index, ROOT / "data/config/events.json", count)
        keep = groups.ne("test") if count < 18 else groups.notna()
        splits, _ = prepare_splits(numeric.loc[keep], flags.loc[keep], labels.loc[keep], groups.loc[keep])
        columns = splits["train"][0].columns
        raw = columns[~columns.str.startswith("relative_speed_")]
        context = raw[raw.isin(ENGINEERED + CONTEXT + FLAGS)].tolist()
        if len(raw) != 618 or len(context) != 18:
            raise ValueError("Expected 18 context features and 600 profile readings.")
        yield count, splits, raw, context


def projection_variants(full, context):
    """Use prefixes of one training PCA and match random widths in each window."""
    yield "020", full, None
    compressed, pca = compress_profiles(full, context)
    variance = pca.explained_variance_ratio_.cumsum()
    if not np.isfinite(variance).all() or variance[-1] < .95:
        raise ValueError("Expected finite profile variance and at least 95% coverage.")
    widths = {}
    for name, target in PCA_TARGETS.items():
        width = int(variance.searchsorted(target)) + 1
        widths[name] = width
        data = {s: (X.iloc[:, :len(context) + width], y) for s, (X, y) in compressed.items()}
        yield name, data, variance[width - 1]
    for name, reference in RANDOM_CONTROLS.items():
        projection = GaussianRandomProjection(n_components=widths[reference], random_state=42)
        projection.fit(full["train"][0].drop(columns=context))
        data = {}
        for split, (X, y) in full.items():
            values = projection.transform(X.drop(columns=context))
            profile = pd.DataFrame(values, index=X.index).add_prefix("rp_")
            data[split] = pd.concat([X[context], profile], axis=1), y
        yield name, data, None


def capacity_variants(splits, raw, architectures=CAPACITY):
    relative = ["relative_" + col if col.startswith("speed_") else col for col in raw]
    if sum(col.startswith("relative_speed_") for col in relative) != 100:
        raise ValueError("Expected 100 speed readings to replace.")
    for name in architectures:
        columns = relative if name == "033" else raw
        yield name, {s: (X[columns], y) for s, (X, y) in splits.items()}, None


def profile_metadata(data):
    """Labels and identities for descriptive analysis only, after feature selection."""
    events = json.loads((ROOT / "data/config/events.json").read_text(encoding="utf-8"))
    years = {e["meeting_key"]: e["year"] for e in events}
    circuits = {e["meeting_key"]: Path(e["path"]).name for e in events}
    parts = []
    for split in ("train", "test"):
        X, y = data[split]
        valid = X.index[X.profile_missing.eq(0)]
        keys = valid.get_level_values("meeting_key")
        parts.append(pd.DataFrame(dict(year=keys.map(years), circuit=keys.map(circuits),
                                       driver=valid.get_level_values("driver_id"), split=split,
                                       podium=y.loc[valid]), index=valid))
    return pd.concat(parts)


def distance_groups(meta):
    """Compare each 2025 starter to three disjoint groups of 2024 training starters."""
    ref = meta.loc[meta.year.eq(2024) & meta.split.eq("train")]
    anchors = meta.loc[meta.year.eq(2025) & meta.split.eq("test")]
    circuit = anchors.circuit.to_numpy()[:, None] == ref.circuit.to_numpy()
    driver = anchors.driver.to_numpy()[:, None] == ref.driver.to_numpy()
    masks = {"circuit": circuit & ~driver, "driver": driver & ~circuit, "neither": ~driver & ~circuit}
    keep = np.logical_and.reduce([mask.any(axis=1) for mask in masks.values()])
    if not keep.any():
        raise ValueError("No complete cross-season comparisons.")
    return anchors.loc[keep], ref, {key: mask[keep] for key, mask in masks.items()}


def distance_means(values, groups):
    anchors, ref, masks = groups
    distances = euclidean_distances(values.loc[anchors.index], values.loc[ref.index])
    # Equal weight for each anchor, regardless of the number of eligible references.
    means = {key: distances.mean(axis=1, where=mask).mean() for key, mask in masks.items()}
    if not np.isfinite(list(means.values())).all() or means["neither"] <= 0:
        raise ValueError("Invalid distance baseline.")
    return dict(anchors=len(anchors), circuits=anchors.circuit.nunique(), references=len(ref),
                circuit_ratio=means["circuit"] / means["neither"],
                driver_ratio=means["driver"] / means["neither"])


def profile_plane(values, meta):
    """Use identical coordinates for both colorings. Exclude imputed laps."""
    pca = PCA(n_components=2, svd_solver="full").fit(values.loc[meta.index[meta.split.eq("train")]])
    plane = meta.copy()
    plane[["pc1", "pc2"]] = pca.transform(values.loc[meta.index])
    plane.attrs["variance"] = float(pca.explained_variance_ratio_.sum())
    return plane


def profile_comparison(*, project, architectures=CAPACITY):
    predictions, curves, distances, planes = [], [], [], {}
    for count, splits, raw, context in profile_windows():
        full = {s: (X[raw], y) for s, (X, y) in splits.items()}
        for split, (X, y) in full.items():
            for row in podium_picks(-X.grid_position, y):
                predictions.append(dict(row, model="Grid", window=count, split=split))
        variants = projection_variants(full, context) if project else capacity_variants(splits, raw, architectures)
        for name, data, retained in variants:
            inputs = data["train"][0].shape[1]
            print(f"{name} · {inputs} inputs · {count} training races", flush=True)
            inspect = not project and count == 18 and name in ("020", "033")
            if inspect:
                info = profile_metadata(data)
                groups = distance_groups(info)
                profiles = pd.concat([data[s][0].drop(columns=context) for s in ("train", "test")])
                planes[name] = profile_plane(profiles, info)
                distances.append(dict(model=name, layer="034_input", **distance_means(profiles, groups)))
            for seed in SEEDS:
                layers = [] if inspect else None
                history, rows = run_model(data, seed, hidden_sizes=architectures.get(name, (32, 16)),
                                          activations=layers, verbose=name == "036")
                if inspect:
                    for i, values in enumerate(layers, start=1):
                        distances.append(dict(model=name, layer=f"035_relu{i}", seed=seed,
                                              **distance_means(values, groups)))
                meta = dict(model=name, window=count, seed=seed, inputs=inputs,
                            parameters=history.attrs["parameters"])
                curves.append(history.assign(**meta, retained=np.nan if retained is None else retained,
                                             selected=history.epoch.eq(rows[0]["best_epoch"])))
                predictions.extend(dict(row, **meta) for row in rows)
    history = pd.concat(curves, ignore_index=True)
    history["gap"] = history.Validation - history.Train
    return pd.DataFrame(predictions), history, pd.DataFrame(distances), planes


def phase_two_reference(name, *, include_test=False):
    """Replay 036 for the milestone notebook or 026 for the frozen comparison."""
    if name not in ("026", "036"):
        raise ValueError("Expected Phase 2 reference 026 or 036.")
    records, curves = [], []
    for count, splits, raw, context in profile_windows():
        data = {s: (X[raw], y) for s, (X, y) in splits.items() if include_test or s != "test"}
        if name == "026":
            data = next(d for key, d, _ in projection_variants(data, context) if key == name)
        for seed in SEEDS:
            history, predictions = run_model(data, seed, hidden_sizes=LARGE_HIDDEN if name == "036" else (32, 16))
            meta = dict(model=name, seed=seed, window=count, inputs=data["train"][0].shape[1],
                        parameters=history.attrs["parameters"])
            curves.append(history.assign(**meta, selected=history.epoch.eq(predictions[0]["best_epoch"])))
            records.extend(dict(row, **meta) for row in predictions)
    history = pd.concat(curves, ignore_index=True)
    history["gap"] = history.Validation - history.Train
    return pd.DataFrame(records), history


def report_resolution():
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


def report_matched():
    scores, history = resolution_comparison(matched=True)
    record_experiment(
        "Tests 021–025 · Q1 resolution at similar parameter counts",
        "021 uses 18 context inputs. 022–025 add six channels at 10/25/50/100 points. "
        "First hidden widths 345/127/65/36/19, second width 16. Width changes how much the "
        "first layer compresses the inputs. Dropout 0.30, Adam 0.001, batch 32, seeds 42–46. "
        "Train-only imputation and scaling, no PCA. The four races after 10/14/18 select the "
        "minimum weighted validation loss over 100 epochs and also supply validation hits. "
        "Hits out of three, seed SD over 12-race means. Loss gap = validation minus training, "
        "averaged over windows and seeds. Actual starters. Last 28 races retrospective after 18/4.",
        resolution_summary(scores, history),
    )


def report_projection():
    scores, history, _, _ = profile_comparison(project=True)
    record_experiment(
        "Tests 026–030 · Compress the 100-point Q1 profile",
        "Repeat 020 with 18 context inputs and 600 profile values. Fit imputation, scaling and PCA "
        "on training races only. Keep context outside projections. 026/027/028 retain 80/90/95% "
        "variance. 029/030 use Gaussian projections matching 026/028 widths (k by window), "
        "one matrix per width, seed 42. No post-scaling. MLP 32/16, dropout 0.30, Adam 0.001, "
        "batch 32, seeds 42–46. Four races after 10/14/18 select minimum weighted validation loss "
        "over 100 epochs and measure hits out of three. SD across five 12-race means. "
        "Gap = validation minus training loss. Actual starters. Last 28 retrospective after 18/4.",
        resolution_summary(scores, history),
    )


def report_representation():
    scores, history, distances, _ = profile_comparison(project=False)
    record_experiment(
        "Tests 031–033 · Capacity and relative speed",
        "Repeat 020 (32/16), 031 (8), 032 (128/64) on 18 context and 600 Q1 readings. "
        "033 replaces 100 speeds by percent deviations from field means (32/16). "
        "Training-only imputation and scaling, dropout 0.30, Adam 0.001, batch 32, seeds 42–46. "
        "Four races after 10/14/18 select minimum weighted validation loss over 100 epochs "
        "and measure hits out of three. SD across five 12-race means. Gap = validation minus "
        "training loss. Actual starters. Last 28 races retrospective after 18/4.",
        resolution_summary(scores, history),
    )
    record_experiment(
        "Tests 034–035 · Circuit and driver distances",
        "034 uses 600 standardized readings. 035 uses each selected ReLU of 020 and 033 "
        "including context, averaged over seeds 42–46. Compare usable 2025 retrospective laps "
        "with 2024 training laps. Mean Euclidean distance for same circuit only or same driver "
        "only divided by the mean for neither. Equal weight per anchor with all groups present. "
        "Descriptive only. Team, weather and circuit conditions can affect these ratios.",
        distances.groupby(["model", "layer"]).mean().drop(columns="seed"),
    )


def report_large():
    scores, history, _, _ = profile_comparison(project=False, architectures={"036": LARGE_HIDDEN})
    record_experiment(
        "Test 036 · Large Q1 MLP",
        f"Same 618 inputs as 020. Hidden layers {LARGE_HIDDEN}, dropout 0.30, Adam 0.001, "
        "batch 32, seeds 42–46. Training-only imputation and scaling, no PCA. Four races after "
        "10/14/18 select minimum weighted validation loss over 100 epochs and measure hits out "
        "of three. SD across five 12-race means. Gap = validation minus training loss. "
        "Actual starters. Last 28 races retrospective after 18/4.",
        resolution_summary(scores, history),
    )
