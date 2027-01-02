# Formula 1 podium prediction with MLPs and PCA

**How do podium predictions change when a multilayer perceptron receives a full qualifying lap or a compressed version of the same lap?**

The project began with this comparison. Early models fitted training races well and struggled on later events. The study then examined input dimensionality, network capacity and overfitting. Across 55 numbered tests, **no neural network consistently beat picking the first three starters on the grid**.

**Logbooks** · [Phase 1 (001–015)](docs/conclusions-and-observations/phase-1-logbook.md) · [Phase 2 (016–036)](docs/conclusions-and-observations/phase-2-logbook.md) · [Phase 3 (037–055)](docs/conclusions-and-observations/phase-3-logbook.md)

[Findings](docs/conclusions-and-observations/overall.md) · [ML pipeline](#ml-pipeline) · [Notebook guide](docs/notebooks.md) · [Figures and weights](results/README.md) · [Reproduction](docs/reproduction.md)

## What changed with PCA?

In the first comparison, the network assigned three distinct drivers to P1, P2 and P3. Retaining 95% of training profile variance reduced the input from 607 to 72 values. Mean correct drivers on 28 races rose from 1.250 to 1.579. The grid scored 2.107. In the example on the right, validation loss reached its minimum at epoch 10 while training loss kept falling.

![Early ordered podium comparison, regularization controls and the 100-epoch PCA loss curve](results/figures/q1_profiles.png)

*The left panel shows the original test period, which later became retrospective. The middle panel uses three validation windows. The right panel follows one initialization.*

## Main results

The numbered podium studies selected three drivers **in any order**. Picking A, B and C when B, C and D finish on the podium earns two hits. The table reports mean hits per race out of three. Neural results average five seeds.

| Method | Training, 18 races | Validation, 12 races | Retrospective, 28 races |
|---|---:|---:|---:|
| First three starters | 2.167 | **2.083** | **2.107** |
| 016 · MLP, context alone | 2.389 | 1.883 | 2.064 |
| 020 · MLP, full Q1 profile | 2.911 | 1.617 | 1.714 |
| 026 · Phase 2 leader, MLP with 80% PCA | 2.356 | 1.950 | 2.043 |
| 048 · Selected for the Phase 3 comparison, Deep Sets | 2.189 | 2.033 | **2.107** |
| 053 and 055 · Pretrained Deep Sets, each | — | **2.083** | — |

The [pretraining follow-ups](docs/conclusions-and-observations/phase-3-logbook.md#053055--can-historical-grids-make-the-lap-summaries-more-useful) matched the grid on validation. Across 12 races and five seeds, 055 repeated all 60 grid trios. Test 053 changed one trio without changing its hit count. Dashes indicate training scores omitted here and retrospective races excluded from those runs.

The 0.083 extra validation hits per race for 048 over 026 reflect changes in inputs, architecture, loss, batching and epoch selection. [Tests 042–046](docs/conclusions-and-observations/phase-3-logbook.md#042046--does-field-context-change-the-ranking) compared architectures with the same inputs and objective.

The training column uses the largest window. Validation covers the next four races after 10, 14 and 18 training races. These races guided model selection and, for the MLPs, epoch selection. The 28 later races had already been examined. Five seeds measure training variability on those same events. **Independent generalization remains untested.** The [archive](results/README.md) lacks the original weights for 026 and 048.

| Study | Main question | Evidence |
|---|---|---|
| [001–015 · Initial models](docs/conclusions-and-observations/phase-1-logbook.md) | Which information adds to the grid? | Detailed telemetry increased training hits. The one extra retrospective hit in 007 came from Las Vegas 2025. Tests 011–015 addressed a separate teammate task. |
| [016–036 · MLPs and PCA](docs/conclusions-and-observations/phase-2-logbook.md) | How do resolution, projection and capacity affect overfitting? | 026 beat the full profile in all three windows. Increasing capacity to 199,906 parameters gave 2.944 training hits and 1.567 validation hits. |
| [037–055 · Extensions](docs/conclusions-and-observations/phase-3-logbook.md) | Can joint scoring, ranking or more history help? | Deep Sets led the architecture comparison against individual, attention and Transformer models. Both pretrained models matched the grid on validation. |

## ML pipeline

How much of a qualifying lap does the MLP need? In the [Phase 2 comparison](docs/conclusions-and-observations/phase-2-logbook.md), six channels sampled at 100 points along the lap give **600 readings per driver**. All three models keep the same 18 context features. Only the lap profile changes.

```mermaid
flowchart TD
    CTX["<b>Pre-race context</b><br/>Grid, qualifying, form"] --> SPLIT
    LAP["<b>Best official Q1 lap</b><br/>6 channels × 100 points"] --> SPLIT
    SPLIT["<b>Split races by date</b><br/>Train on 18 · Validate on 4"]

    SPLIT --> BASE["<b>016 · Context only</b><br/>18 inputs"]
    SPLIT --> FULL["<b>020 · Full profile</b><br/>18 + 600 = 618 inputs"]
    SPLIT --> PCA["<b>026 · PCA profile</b><br/>18 + 13 = 31 inputs"]

    BASE --> MLP
    FULL --> MLP
    PCA --> MLP
    MLP["<b>One MLP per variant</b><br/>Hidden layers · 32 and 16"]
    MLP --> PICKS(["<b>Pick the top 3 drivers</b><br/>by score in each race"])
    PICKS --> HITS["<b>Podium hits per race</b><br/>MLP vs. grid top 3"]

    classDef source fill:#e0e7ff,stroke:#6366f1,color:#1e1b4b
    classDef process fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef variant fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef prediction fill:#134e4a,stroke:#0f766e,color:#ffffff
    classDef outcome fill:#ffedd5,stroke:#ea580c,color:#7c2d12
    class CTX,LAP source
    class SPLIT,MLP process
    class BASE,FULL,PCA variant
    class PICKS prediction
    class HITS outcome
```

The diagram shows the largest training window. To retain at least 80% of the variance in the lap profiles, test 026 needed **8, 11 and 13 components** after training on 10, 14 and 18 races, respectively. Each window used only its training races to fit imputation, scaling and PCA. [Preprocessing notes](ai/preprocessing/README.md#reproducing-the-lap-and-penalty-features) explain lap timing uncertainty and how penalty scaling differed between phases.

## Local inputs

The main sample covers **50 Grands Prix** from 2023–2025, including Bahrain and Abu Dhabi 2023 and both full subsequent seasons. It contains 991 starts by 28 drivers, 975 official Q1 times and 974 usable profiles. [OpenF1](https://openf1.org/docs/) supplied telemetry. [Event notes and source links](docs/session.md#weekend-coverage) document official Formula 1 classifications, grids, qualifying times and FIA timing exceptions.

One row represents an actual starter. Late withdrawals can change the field after grid publication. The pipeline aligns each official best Q1 lap by distance, keeps missingness indicators and separates previous form from current results. It fits imputation, scaling and PCA on training races only. Identifiers stay out of the network.

Training requires four local tables in `data/derived/`. The numbered studies also use local event overviews, with separate inputs for 052 and historical pretraining. The collection pipeline has been retired. [Dataset requirements](docs/reproduction.md#local-files) describe each case.

## Getting started

**Read without installing anything.** Open the [research findings](docs/conclusions-and-observations/overall.md), [original experiment log](docs/experiments.md) or [saved comparisons](results/README.md). The numbered notebooks open in reading mode.

**Run locally.** Use a fresh environment with CPython 3.15.2, the version checked here. From the repository root, after [activating the environment](docs/reproduction.md#environment), run the following with the main tables available. These commands leave the weights unchanged.

```sh
python -m pip install -r requirements.txt
python ai/preprocessing/q1_preprocessing.py
python ai/neural_network/models/train_q1.py
```

The [reproduction guide](docs/reproduction.md) separates checks, checkpoint loading and commands that train models.

## Repository map

| Location | Contents |
|---|---|
| [data/config](data/config/) | Event and driver registries, grid penalties. Data tables and raw exports stay local. |
| [ai/preprocessing](ai/preprocessing/) | [Lap preparation](ai/preprocessing/q1_preprocessing.py), [feature engineering](ai/preprocessing/podium_features.py), [exploration](ai/preprocessing/notebooks/) and a separate manual workspace |
| [ai/neural_network](ai/neural_network/) | [MLP](ai/neural_network/models/mlp.py), [race architectures](ai/neural_network/models/race.py), [training](ai/neural_network/training.py), [losses](ai/neural_network/losses.py) and [evaluation](ai/neural_network/evaluation.py) |
| [ai/studies](ai/studies/) | Implementations by phase, shared run settings and logging |
| [Experiments](ai/neural_network/experiments/) | Numbered notebooks and original command entry points |
| [docs](docs/) | [Metric definitions](docs/metrics.md), [overall findings](docs/conclusions-and-observations/overall.md), [historical proposals](docs/history/) and [Phase 3 conclusion](docs/conclusions-and-observations/phase-3.md) |
| [results](results/) | Existing figures, checkpoint provenance and loading examples |
