# Inspecting and reproducing the F1 study

[Findings](conclusions-and-observations/overall.md) · [Notebook inventory](notebooks.md) · [Archived models](../results/README.md) · [Technical log](experiments.md)

## Read the results

A clone includes the 55 numbered studies, the preliminary comparisons in the [session notes](session.md), eleven PNG figures and seven PyTorch bundles. GitHub can display the Markdown, notebooks and figures without a Python environment. The [loading example](../results/README.md) restores a network on CPU without local race files. Recomputing a prediction requires the matching inputs and preprocessing.

## Environment

The checked environment used CPython 3.15.2 on Windows, NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.10.0, Matplotlib 3.11.2 and PyTorch 2.15.0+cu132 on CPU. The [requirements](../requirements.txt) pin the public versions of direct dependencies. The PyTorch build suffix is platform-specific. No GPU is used by the study code. Availability of wheels on other platforms and exact numerical agreement across builds have not been verified.

From the repository root, create a fresh environment with a Python executable for that version. Choose the activation command for your shell.

```sh
python -m venv .venv
```

| Shell | Activation |
|---|---|
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| bash or zsh | `source .venv/bin/activate` |

```sh
python -m pip install -r requirements.txt
python -m pip check
```

For notebooks use a Jupyter host with this environment as the kernel. The local viewer used JupyterLab 4.7.0 and ipykernel 7.4.0. These are optional for command-line work. If needed, install them in the environment with `python -m pip install jupyterlab==4.7.0 ipykernel==7.4.0` and start `python -m jupyterlab` from the root.

## Local files

The collection code was retired. Reproduction depends on the original local exports. There is no automatic download or substitute data. Keep the existing directories and names. Never replace the independent manual snapshots with a different sample.

| Task | Files required in addition to the tracked code and configuration |
|---|---|
| Preparation, notebook 02, notebook 03 and ordered comparisons | `data/derived/features.csv`, `targets.csv`, `q1.csv`, `q1_samples.jsonl` in the same directory |
| 001–051 and the frozen comparison | Main tables plus 50 `data/events/<year>/<event>/<stem>_overview.json` files. Use each registry entry's `path` and `stem`. |
| 052 alone | Four tables with the same names in `data/derived/all_70/` plus that folder's `events.json`. The inventory supplies teams and grid positions. Additional 2023 driver JSON files are unnecessary. |
| 053–055 comparison | Main tables and overviews plus 22 pairs of `<meeting_key>_starting-grid.json` and `<meeting_key>_race-result.json` under `data/events/2022/`. See the [2022 schema](phase-3-research-plan.md#pretraining-on-historical-starting-grids). |
| Exploratory notebooks 01 | `ai/preprocessing/output/q1_combined.jsonl`, a separate 991-row snapshot containing targets |
| Plot regeneration for 001–005 | Under `ai/neural_network/experiments/`, use `podium/2026-12-31_09-30-48/` with `curves.csv`, `predictions.csv`, `pca.csv` and `architecture/2026-12-31_09-40-07/curves.csv`. The training scripts no longer export these files. |

The 50-event registry supplies dates. Driver identities and penalties are in [data/config](../data/config/). The main tables share the key `(meeting_key, driver_id)`. The inventory fixes row order, including grid order for ties. Keep that order. Class 0 means outside the podium. Classes 1–3 come from the final classification. Raw telemetry, archives and the 60-row manual input snapshot stay local. [Field definitions](../ai/preprocessing/README.md) explain the units and missing profiles.

## Check without training

Run these commands from the repository root. The first needs only the Python dependencies. The second includes the same checks and also requires the main four tables and 50 overviews.

```sh
python -m unittest -v ai.neural_network.experiments.validate_q1.SyntheticChecks
python -m unittest -v ai.neural_network.experiments.validate_q1
```

The synthetic cases cover invalid labels and keys, ties, both gain conventions, split dates, training-only imputation, scaling and PCA, masked scoring and pairwise loss. The archive check compares starter labels with the classifications and event registry. Expect 991 starts, 975 official Q1 times, 974 profiles and grid totals of 9 + 8 + 8 hits on validation and 59 on the retrospective 28 races. Neither command trains models or writes to the experiment log. Running `validate_q1.py` directly starts training.

For individual checks of the input and model entry points, run the following commands.

```sh
python ai/preprocessing/q1_preprocessing.py
python ai/neural_network/models/train_q1.py
python ai/neural_network/experiments/podium_experiments.py --help
```

The first command prepares the original 607 inputs. Expect 358 training, 80 validation and 553 retrospective rows. The second runs a synthetic 4 × 4 output check after loading the inputs. The help command only lists options. To check saved weights without these inputs, use the [CPU example](../results/README.md).

## Reproduce through training

**Every command below trains models and appends aggregate measurements to `docs/experiments.md`.** Use a separate working copy with the matching local inputs to preserve the historical log. Commands keep new weights and predictions in memory. No command restores the original random environment across machines.

Preliminary studies used a four-class classifier. The optional training demonstration ranks summed podium probabilities. The comparison and validation scripts optimize the order of three distinct drivers.

```sh
python ai/neural_network/models/train_q1.py --train
python ai/neural_network/experiments/compare_q1.py
python ai/neural_network/experiments/validate_q1.py
```

For numbered tests use `python ai/neural_network/experiments/podium_experiments.py` followed by one option below. For example, `python ai/neural_network/experiments/podium_experiments.py --projection` repeats 020 and runs 026–030.

| Tests | Option or separate command |
|---|---|
| 001–004 | No option |
| 005 with 002 | `python ai/neural_network/models/podium_architecture.py` |
| 006–010 | `--compact` |
| 011–015 | `--teammates` |
| 016–020 with 003 | `--resolution` |
| 021–025 | `--matched` |
| 026–030 | `--projection` |
| 031–035 | `--representation` |
| 036 | `--large` |
| 037–041 | `--driver-features` |
| 042–046 | `--race-models` |
| 047–050 with 043 | `--race-losses` |
| 051 | `--race-history` |
| Frozen 026, 048 and grid | `--race-final` |
| 052 | `--expanded-history` |
| 053–055 with 048 | `--pretraining` |

The [numbered notebooks](notebooks.md) recompute in memory when explicitly enabled and do not append results. The first notebook reads historical CSVs. The 100-epoch ordered diagnostic is preserved in an existing figure and checkpoint. There is no dedicated CLI for it. The exact command paths in the original technical log reflect the repository at the time of recording.

## Verification scope

CPU checks covered the two local inventories, chronological windows, input dimensions, training-only projections, masked model outputs and the saved state dictionaries. Restoring the full and compressed ordered networks reproduced the archived selections for all 28 later races and five seeds. For 001–005, restored models matched the archived driver selections across all splits. These checks reuse existing weights. They do not establish that fresh training on another machine will produce identical weights or that performance transfers to new events.
