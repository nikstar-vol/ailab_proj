# Formula 1 podium prediction with Q1 telemetry

Can a driver’s best lap in the first qualifying session (Q1) improve a podium prediction based on the starting grid? This project also asks whether principal component analysis (PCA) reduces overfitting in a multilayer perceptron (MLP) trained on lap profiles.

## How the data flows

Cloning this repository gives you the code, event list and documentation. The race data comes separately from [OpenF1](https://openf1.org/docs/) and stays on your machine.

```mermaid
flowchart TD
    GH["GitHub<br/>Code and event list"] -->|git clone| CODE
    F1["OpenF1 API<br/>Timing, telemetry and results"] -->|Download JSON| RAW

    subgraph LOCAL["On your computer"]
        CODE["pipeline/ and config/"] --> ASSEMBLE["Assemble each race weekend"]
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

All four outputs live in `data/derived/`. Downloading and assembling race weekends are separate steps. Once the exports are in place, you can rebuild the tables offline with `node pipeline/run.cjs all`.

## Current status

The local dataset covers **28 Grands Prix** and 28 drivers. Each row represents one driver who started a race. Eight starters had no official Q1 time and remain in the dataset with a missing profile.

| Season | Grands Prix | Starts | Best Q1 laps with telemetry |
|---|---:|---:|---:|
| 2023 · Bahrain and Abu Dhabi | 2 | 40 | 39 |
| 2024 · Full season | 24 | 476 | 469 |
| 2025 · Japan and Abu Dhabi | 2 | 40 | 40 |
| **Total** | **28** | **556** | **548** |

All 28 qualifying sessions and races are available. In 2024, 23 practice, sprint qualifying or sprint sessions have incomplete streams. See the [coverage by event](docs/session.md#weekend-coverage) for details. Distance resampling and model training are still planned.

## Repository layout

```text
ailab_proj/
├── config/          Event definitions and persistent driver IDs
├── data/
│   ├── events/      Local exports by season and circuit
│   └── derived/     Q1 samples, features and labels
├── pipeline/        Data collection, assembly and verification
├── preprocessing/   Independent workspace for manual experiments
├── tests/           Dataset checks and regression tests
├── docs/            Research notes and experiment designs
└── archive/         Original single-driver example script
```

## Getting started

Use **Node.js 24**. No package installation is required. The dataset stays local, so a fresh clone contains only the folder structure under `data/`.

To check the feature and label rules without downloading data, run

```sh
node --test --test-name-pattern="outcomes" tests/pipeline.test.cjs
```

With the [local event exports](docs/pipeline.md) in place, run the full pipeline from the repository root.

```sh
node pipeline/run.cjs all
```

## Documentation

- [Pipeline guide](docs/pipeline.md) — required files, commands and output schemas
- [ML data preparation guide](docs/ml-data-preparation.md) — an example of missing-value handling, exploratory checks and the F1 train/validation/test workflow
- [Preprocessing guide](preprocessing/README.md) — telemetry fields, timestamps and sample laps
- [Research notes](docs/session.md) — verified coverage, missing data and next steps
- [Original experiment plan](docs/F1_MLP_PCA_Session.md) and [driver card design](docs/F1_Driver_Card.md) — proposed features and model comparisons
