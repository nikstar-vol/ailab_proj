# Predicting the Formula 1 podium

**Phase 3 is complete.** The selected Deep Sets model trailed the starting grid on 12 validation races and tied it on 28 previously examined races. See the [final comparison and commands for tests 037–051](docs/phase-3-research-plan.md) for the feature, architecture, ranking and training history studies.

**Test 052** extended the training history to 60 races. On the same ten previously examined races, the model averaged 2.120 correct picks out of three and the grid averaged 2.200. See the [expanded history study](docs/phase-3-research-plan.md#expanded-training-history).

**Tests 053–055** compared pretraining on 2022 grids with training from scratch. Both pretrained models matched the grid at 2.083 hits per race on 12 validation races. See the [results and local input requirements](docs/phase-3-research-plan.md#pretraining-on-historical-starting-grids).

## Phase 2 · MLP overfitting on qualifying telemetry

**Phase 2 is complete.** Across 12 validation races, the starting grid averaged 2.083 correct podium picks out of three. The best multilayer perceptron (MLP) averaged 1.950 after PCA retained 80% of the training profile variance. Training covered only 10–18 races.

[Main findings](docs/conclusions-and-observations/README.md) · [Logbook for tests 016–036](docs/conclusions-and-observations/phase-2-logbook.md) · [Phase 2 research plan](docs/ailab_research_plan.md)

## Lap resolution

The [comparison notebook](ai/neural_network/experiments/tests_016_020.ipynb) plots loss by epoch, the validation–training loss gap, podium hits and variation across five seeds. It uses the same 18 context features for all five models. Each additional point on the best official Q1 lap adds six values. The three highest scores earn one hit per correct driver, regardless of order.

| Model | Inputs | Validation hits · 12 races | Seed SD | Retrospective hits · 28 races |
|---|---:|---:|---:|---:|
| Starting grid | 1 | 2.083 | — | 2.107 |
| 016 · Context only | 18 | 1.883 | 0.112 | 2.064 |
| 017 · 10 points | 78 | 1.817 | 0.137 | 1.814 |
| 018 · 25 points | 168 | 1.817 | 0.137 | 1.836 |
| 019 · 50 points | 318 | 1.600 | 0.137 | 1.829 |
| 020 · 100 points | 618 | 1.617 | 0.240 | 1.714 |

The 10- and 25-point profiles each gained 0.20 validation hits per race over the 100-point profile. Neither beat context alone on average. The advantage over 100 points persisted at [similar parameter counts](ai/neural_network/experiments/tests_021_025.ipynb). The same validation races selected epochs, and the last 28 races were examined before this study.

## Local inputs

Phase 2 reads a fixed local sample. Training requires `features.csv`, `targets.csv`, `q1.csv` and `q1_samples.jsonl` in `data/derived/`. The resolution and Form studies also read `*_overview.json` under `data/events/` for previous results. The tracked registries in `data/config/` define race dates and driver identities. The download and dataset-building tools have been retired. A fresh clone requires the local tables and overviews to run these experiments.

## Current status

The original sample covers **50 Grands Prix** and 28 drivers. Each row represents one driver who started a race. Of 991 starts, 975 have an official Q1 time and 974 have usable telemetry. George Russell's Miami 2025 lap has a valid time but the car feed contains only zeros.

| Season | Grands Prix | Starts | Best Q1 laps with telemetry |
|---|---:|---:|---:|
| 2023 · Bahrain and Abu Dhabi | 2 | 40 | 39 |
| 2024 · Full season | 24 | 476 | 469 |
| 2025 · Full season | 24 | 475 | 466 |
| **Total** | **50** | **991** | **974** |

All 50 events have Q1 results and final race classifications. For Baku 2025 the FIA records give lap finish timestamps only to whole seconds. Check the [coverage by event](docs/session.md#weekend-coverage) for timing limitations and incomplete sessions. [Notebook 02](ai/preprocessing/notebooks/02_q1_profiles.ipynb) resamples Q1 profiles at 100 points per lap in memory. [Notebook 03](ai/neural_network/models/03_q1_mlp.ipynb) builds a PyTorch classifier with training disabled by default.

## Neural network experiments

Run from the repository root with NumPy, pandas, scikit-learn, Matplotlib and PyTorch. Check the inputs and model in memory with

```sh
python ai/preprocessing/q1_preprocessing.py
python ai/neural_network/models/train_q1.py
```

| Experiment | Command |
|---|---|
| Lap resolution · 016–020 and repeat 003 | `python ai/neural_network/experiments/podium_experiments.py --resolution` |
| Similar parameter counts · 021–025 | `python ai/neural_network/experiments/podium_experiments.py --matched` |
| PCA and random projections · 026–030 | `python ai/neural_network/experiments/podium_experiments.py --projection` |
| Capacity and representations · 031–035 | `python ai/neural_network/experiments/podium_experiments.py --representation` |
| Large MLP with terminal loss charts · 036 | `python ai/neural_network/experiments/podium_experiments.py --large` |
| Ordered podium with raw and PCA profiles | `python ai/neural_network/experiments/compare_q1.py` |
| Regularization across three time windows | `python ai/neural_network/experiments/validate_q1.py` |
| Binary classification with four feature sets | `python ai/neural_network/experiments/podium_experiments.py` |
| Compare 32/16 and 128/64/32 on 14 features | `python ai/neural_network/models/podium_architecture.py` |
| Compact podium features | `python ai/neural_network/experiments/podium_experiments.py --compact` |
| Teammate winner | `python ai/neural_network/experiments/podium_experiments.py --teammates` |

Run the scripts from the repository root with the four derived tables and local race overviews available. Each training command appends settings, evaluation splits and aggregate metrics to the [experiment log](docs/experiments.md). Count each new model or hypothesis once. Seeds, time windows and repeat runs share its test number.

Each group of five tests shares a notebook. [Tests 001–005](ai/neural_network/experiments/tests_001_005.ipynb) compare feature sets, PCA and network sizes using archived local CSVs. [Tests 006–010](ai/neural_network/experiments/tests_006_010.ipynb) compare compact podium features. [Tests 011–015](ai/neural_network/experiments/tests_011_015.ipynb) predict teammate results. From 006 onward the notebooks recompute their plots in memory without adding log entries.

### Saved comparisons and weights

![Correct picks relative to the starting grid for tests 001–015](ai/neural_network/experiments/tests_001_015.png)

The same 28 Grands Prix appear in both panels. The podium task counts three picks per race. The teammate task counts one pick per eligible pair. The PNGs open without the local dataset or a Python environment.

| Experiment | Figures | PyTorch weights |
|---|---|---|
| Ordered podium | [Profile comparison and 100 epochs](ai/neural_network/experiments/comparison/q1_profiles.png) | [Full](ai/neural_network/experiments/weights/q1_full.pt), [PCA](ai/neural_network/experiments/weights/q1_pca.pt), [PCA at epochs 10 and 100](ai/neural_network/experiments/weights/q1_pca_100.pt), [Validation](ai/neural_network/experiments/weights/q1_validation.pt) |
| 001–005 | [Hits](ai/neural_network/experiments/podium/tests_001_004_hits.png), [loss](ai/neural_network/experiments/podium/tests_001_004_loss.png), [PCA](ai/neural_network/experiments/podium/tests_001_004_pca.png), [Abu Dhabi picks](ai/neural_network/experiments/podium/tests_001_004_picks.png), [capacity](ai/neural_network/experiments/podium/tests_005_capacity.png), [original loss chart](ai/neural_network/experiments/architecture/2026-12-31_09-40-07/loss.png) | [25 selected models](ai/neural_network/experiments/weights/tests_001_005.pt) |
| 006–010 | [Validation windows](ai/neural_network/experiments/podium/tests_006_010_windows.png), [test hits and changed calls](ai/neural_network/experiments/podium/tests_006_010_hits.png) | [90 models including grid controls](ai/neural_network/experiments/weights/tests_006_010.pt) |
| 011–015 | [Changed calls and Brier score](ai/neural_network/experiments/tests_011_015_teammates.png) | [50 sigmoid fits](ai/neural_network/experiments/weights/tests_011_015.pt) |

**Provenance.** `q1_full.pt`, `q1_pca.pt` and `q1_pca_100.pt` are original checkpoints. The validation and numbered bundles were regenerated with code from `4cc2a70`. The restored validation and 001–005 models matched the archived picks and selected epochs. Tests 006–015 reproduced the reported aggregate results. These reruns use the same races and do not provide independent evidence of generalization.

**Load a model without training.** Run from the repository root. Test 007 with seed 42 selected 60 of 84 podium drivers in its test split.

```python
from pathlib import Path
import torch
from ai.neural_network.models.train_q1 import Hyperparameters, build_model

folder = Path("ai/neural_network/experiments/weights")
bundle = torch.load(folder / "tests_006_010.pt", map_location="cpu", weights_only=True)
window = bundle["windows"][18]
entry = window["models"]["007"]
run = entry["runs"][42]
model = build_model(len(entry["columns"]), Hyperparameters(**run["config"]), entry["num_classes"])
model.load_state_dict(run["state_dict"])
model.eval()
print(entry["columns"], run["epoch"], run["scored_split"], run["hits"])
```

The window key counts past training races. For the MLP bundles, fill the ordered `numeric` inputs using `imputation`, then subtract `mean` and divide by `scale`. Leave flags unscaled. For PCA entries, center `profile_columns` by `pca_mean` and multiply by the transpose of `components`. Select `entry["columns"]` in order. Teammate entries store their own columns, mean, scale, weight and bias for each four-race window. Recomputing scores requires local inputs.

## Documentation

- [ML data preparation guide](ai/preprocessing/ml-data-preparation.md) — an example of missing-value handling, exploratory checks and the F1 train/validation/test workflow
- [Preprocessing guide](ai/preprocessing/README.md) — telemetry fields, timestamps and sample laps
- [Research notes](docs/session.md) — verified coverage, missing data and next steps
- [Original experiment plan](ai/neural_network/F1_MLP_PCA_Session.md) and [driver card design](ai/preprocessing/F1_Driver_Card.md) — proposed features and model comparisons
