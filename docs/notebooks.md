# Notebook guide

[Main findings](conclusions-and-observations/overall.md) · [Reproduction](reproduction.md) · [Figures](../results/README.md)

The eleven numbered notebooks default to reading mode. Their Markdown contains the recorded interpretations. Running every cell with the default switches leaves the dataset, weights and log unchanged. To regenerate figures, use the switch in the first code cell and run from the top. Start Jupyter from the repository root.

## Preparation and exploration

| Notebook | Inputs and behavior |
|---|---|
| [01 · Exploration](../ai/preprocessing/notebooks/01_q1_exploration.ipynb) | Local combined snapshot and event registry. PCA on six lap summaries, separate from profile PCA. |
| [01 · Visual examples](../ai/preprocessing/notebooks/01_q1_visuals_simple.ipynb) | Same snapshot. Descriptive plots of grid position, pace and engine speed. |
| [01 · Manual work](../ai/preprocessing/notebooks/01_q1_exploration_manual.ipynb) | Original user workspace. Includes package installation cells. Skip these when using an existing environment. |
| [02 · Profiles](../ai/preprocessing/notebooks/02_q1_profiles.ipynb) | Four main tables and event dates. Demonstrates alignment, interpolation and scaling in memory. |
| [03 · MLP](../ai/neural_network/models/03_q1_mlp.ipynb) | Same inputs via the Python preparation module. Synthetic check by default. The optional run fits a four-class model. |

The empty Untitled notebook belongs to the manual workspace and has no role in the study.

## Numbered comparisons

| Tests | Topic | When explicitly enabled |
|---|---|---|
| [001–005](../ai/neural_network/experiments/tests_001_005.ipynb) | Binary inputs and Form capacity | Reads archived CSVs only |
| [006–010](../ai/neural_network/experiments/tests_006_010.ipynb) | Compact features | Fits MLPs and selects a pair of blocks |
| [011–015](../ai/neural_network/experiments/tests_011_015.ipynb) | Teammate results | Fits 50 sigmoid models |
| [016–020](../ai/neural_network/experiments/tests_016_020.ipynb) | Resolution | 90 fits including 003 |
| [021–025](../ai/neural_network/experiments/tests_021_025.ipynb) | Similar parameter counts | 75 fits |
| [026–030](../ai/neural_network/experiments/tests_026_030.ipynb) | PCA and random projections | 90 fits |
| [031–035](../ai/neural_network/experiments/tests_031_035.ipynb) | Capacity and representations | 60 fits and distance analyses |
| [036–040](../ai/neural_network/experiments/tests_036_040.ipynb) | Phase boundary | Repeats 036 and fits four compact models across windows and seeds |
| [041–045](../ai/neural_network/experiments/tests_041_045.ipynb) | Combined inputs and race architectures | 75 fits |
| [046–050](../ai/neural_network/experiments/tests_046_050.ipynb) | Transformer and objectives | 90 fits including 043 |
| [051–055](../ai/neural_network/experiments/tests_051_055.ipynb) | History and pretraining | Also requires the 70-race snapshot and 2022 tables |

## Proposed final analysis notebook

A single reading notebook could accompany the university submission. Start with the original ordered comparison and its saved loss curve. Then show the fixed-context MLP comparisons, the two ways to count substitutions, and the retrospective comparison with the grid. End with the limits of the evidence. Use only archived figures and log aggregates with links to their sources. Keep training and local data access out of this overview. The [synthesis](conclusions-and-observations/overall.md) currently serves that purpose.
