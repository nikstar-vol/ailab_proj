# Formula 1 podium prediction with Q1 telemetry

Can a driver’s best lap in the first qualifying session (Q1) improve a podium prediction based on the starting grid? This project also asks whether principal component analysis (PCA) reduces overfitting in a multilayer perceptron (MLP) trained on lap profiles.

## How the data flows

Cloning this repository gives you the code, event list and documentation. The race data comes separately from [OpenF1](https://openf1.org/docs/) and stays on your machine.

```mermaid
flowchart TD
    GH["GitHub<br/>Code and event list"] -->|git clone| CODE
    F1["OpenF1 API<br/>Timing, telemetry and results"] -->|Download JSON| RAW

    subgraph LOCAL["On your computer"]
        CODE["data/pipeline/ and data/config/"] --> ASSEMBLE["Assemble each race weekend"]
        RAW[("Raw session files")] --> ASSEMBLE
        ASSEMBLE --> EVENTS[("Local exports<br/>data/events/")]
        EVENTS -->|Verify and build offline| BUILD["One record per driver<br/>for each race they started"]
        BUILD --> Q1["Best official Q1 lap<br/>q1.csv and q1_samples.jsonl"]
        BUILD --> X["Pre-race inputs<br/>features.csv"]
        BUILD --> Y["Race outcome<br/>targets.csv"]
    end

    classDef source fill:#e0e7ff,stroke:#6366f1,color:#1e1b4b
    classDef input fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef outcome fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    class GH,F1 source
    class Q1,X input
    class Y outcome
```

For example, in Abu Dhabi in 2023, Max Verstappen’s best Q1 lap took **84.160 seconds**. The pipeline keeps the full lap profile and records the lap time, speed range and starting position in `features.csv`. His race result goes into a separate file, `targets.csv`, so the model can be evaluated without giving it the answer.

All four outputs live in `data/derived/`. Downloading and assembling race weekends are separate steps. Once the exports are in place, you can rebuild the tables offline with `node data/pipeline/run.cjs all`.

## Current status

The local dataset covers **50 Grands Prix** and 28 drivers. Each row represents one driver who started a race. Of 991 starts, 975 have an official Q1 time and 974 have usable telemetry. George Russell's Miami 2025 lap has a valid time but the car feed contains only zeros.

| Season | Grands Prix | Starts | Best Q1 laps with telemetry |
|---|---:|---:|---:|
| 2023 · Bahrain and Abu Dhabi | 2 | 40 | 39 |
| 2024 · Full season | 24 | 476 | 469 |
| 2025 · Full season | 24 | 475 | 466 |
| **Total** | **50** | **991** | **974** |

All 50 events have Q1 results and final race classifications. For Baku 2025 the FIA records give lap finish timestamps only to whole seconds. Check the [coverage by event](docs/session.md#weekend-coverage) for timing limitations and incomplete sessions. [Notebook 02](ai/preprocessing/notebooks/02_q1_profiles.ipynb) resamples Q1 profiles at 100 points per lap in memory. [Notebook 03](ai/neural_network/ии/03_q1_mlp.ipynb) builds a PyTorch classifier with training disabled by default.

## Repository layout

```text
AIlab/
├── data/
│   ├── config/           Event definitions and persistent driver IDs
│   ├── pipeline/         OpenF1 downloads, assembly and verification
│   ├── events/           Local exports by season and circuit
│   ├── derived/          Q1 samples, features and labels
│   ├── tests/            Dataset checks and regression tests
│   └── archive/          Original example and local season snapshots
├── ai/
│   ├── preprocessing/    Feature preparation and exploration
│   │   ├── input/        Local copies for manual experiments
│   │   ├── notebooks/    Exploration (01) and lap profiles (02)
│   │   └── output/       Local snapshots and plots
│   └── neural_network/   PyTorch classifier, notebook 03 and training script
└── docs/                 Shared research notes
```

## Getting started

Run commands from the project root. The data pipeline uses **Node.js 24** with built-in modules only. Git includes the code and registries. Event exports, derived tables and experiment snapshots stay local.

To check the feature and label rules without downloading data, run

```sh
node --test --test-name-pattern="outcomes" data/tests/pipeline.test.cjs
```

With the [local event exports](data/README.md) in place, run the full pipeline.

```sh
node data/pipeline/run.cjs all
```

Once the four tables are in `data/derived/`, use Python with NumPy, pandas, scikit-learn and PyTorch to check preprocessing and the classifier. Both commands work in memory. Training is off by default.

```sh
python ai/preprocessing/q1_preprocessing.py
python ai/neural_network/ии/train_q1.py
```

## Neural network experiments

| Experiment | Command |
|---|---|
| Ordered podium with raw and PCA profiles | `python ai/neural_network/тесты/compare_q1.py` |
| Regularization across three time windows | `python ai/neural_network/тесты/validate_q1.py` |
| Binary classification with four feature sets | `python ai/neural_network/тесты/podium_experiments.py` |
| Compare 32/16 and 128/64/32 on 14 features | `python ai/neural_network/ии/podium_architecture.py` |
| Compact podium features | `python ai/neural_network/тесты/podium_experiments.py --compact` |
| Teammate winner | `python ai/neural_network/тесты/podium_experiments.py --teammates` |

Run the scripts from the repository root with the four derived tables and local race overviews available. Each training command appends settings, evaluation splits and aggregate metrics to the [experiment log](docs/experiments.md). Count each new model or hypothesis once. Seeds, time windows and repeat runs share its test number.

Each group of five tests shares a notebook. [Tests 001–005](ai/neural_network/тесты/tests_001_005.ipynb) compare feature sets, PCA and network sizes using archived local CSVs. [Tests 006–010](ai/neural_network/тесты/tests_006_010.ipynb) compare compact podium features. [Tests 011–015](ai/neural_network/тесты/tests_011_015.ipynb) predict teammate results. The last two notebooks recompute their plots in memory without adding log entries.

### Saved comparisons and weights

![Correct picks relative to the starting grid for tests 001–015](ai/neural_network/тесты/tests_001_015.png)

The same 28 Grands Prix appear in both panels. The podium task counts three picks per race. The teammate task counts one pick per eligible pair. The PNGs open without the local dataset or a Python environment.

| Experiment | Figures | PyTorch weights |
|---|---|---|
| Ordered podium | [Profile comparison and 100 epochs](ai/neural_network/тесты/comparison/q1_profiles.png) | [Full](ai/neural_network/тесты/weights/q1_full.pt), [PCA](ai/neural_network/тесты/weights/q1_pca.pt), [PCA at epochs 10 and 100](ai/neural_network/тесты/weights/q1_pca_100.pt), [Validation](ai/neural_network/тесты/weights/q1_validation.pt) |
| 001–005 | [Hits](ai/neural_network/тесты/podium/tests_001_004_hits.png), [loss](ai/neural_network/тесты/podium/tests_001_004_loss.png), [PCA](ai/neural_network/тесты/podium/tests_001_004_pca.png), [Abu Dhabi picks](ai/neural_network/тесты/podium/tests_001_004_picks.png), [capacity](ai/neural_network/тесты/podium/tests_005_capacity.png), [original loss chart](ai/neural_network/тесты/architecture/2026-12-31_09-40-07/loss.png) | [25 selected models](ai/neural_network/тесты/weights/tests_001_005.pt) |
| 006–010 | [Validation windows](ai/neural_network/тесты/podium/tests_006_010_windows.png), [test hits and changed calls](ai/neural_network/тесты/podium/tests_006_010_hits.png) | [90 models including grid controls](ai/neural_network/тесты/weights/tests_006_010.pt) |
| 011–015 | [Changed calls and Brier score](ai/neural_network/тесты/tests_011_015_teammates.png) | [50 sigmoid fits](ai/neural_network/тесты/weights/tests_011_015.pt) |

**Provenance.** `q1_full.pt`, `q1_pca.pt` and `q1_pca_100.pt` are original checkpoints. The validation and numbered bundles were regenerated with code from `4cc2a70`. The restored validation and 001–005 models matched the archived picks and selected epochs. Tests 006–015 reproduced the reported aggregate results. These reruns use the same races and do not provide independent evidence of generalization.

**Load a model without training.** Run from the repository root. Test 007 with seed 42 selected 60 of 84 podium drivers in its test split.

```python
from pathlib import Path
import torch
from ai.neural_network.ии.train_q1 import Hyperparameters, build_model

folder = Path("ai/neural_network/тесты/weights")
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

- [Pipeline guide](data/README.md) — required files, commands and output schemas
- [ML data preparation guide](ai/preprocessing/ml-data-preparation.md) — an example of missing-value handling, exploratory checks and the F1 train/validation/test workflow
- [Preprocessing guide](ai/preprocessing/README.md) — telemetry fields, timestamps and sample laps
- [Research notes](docs/session.md) — verified coverage, missing data and next steps
- [Original experiment plan](ai/neural_network/F1_MLP_PCA_Session.md) and [driver card design](ai/preprocessing/F1_Driver_Card.md) — proposed features and model comparisons
