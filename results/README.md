# Archived figures and weights

[Research findings](../docs/conclusions-and-observations/overall.md) · [Reproduction guide](../docs/reproduction.md) · [Technical log](../docs/experiments.md)

This archive covers the preliminary ordered task and tests 001–015. Later studies survive as aggregate results and notebook interpretations. There are no saved checkpoints for 026 or 048. Retraining can check whether the reported pattern repeats. It cannot recover the original per-race decisions with certainty.

For a future study that needs exact replay, plan preservation before training. A replay package would need the selected weights per seed and window, feature order, fitted preprocessing, split identifiers, code revision, environment and reference predictions. The current scripts keep new runs in memory and append only aggregate measurements.

![Correct picks relative to the starting grid for tests 001–015](figures/tests_001_015.png)

The same 28 Grands Prix appear in both panels. The podium task counts three picks per race. The teammate task counts one pick per eligible pair. The PNGs open without the local dataset or a Python environment.

| Experiment | Figures | PyTorch weights |
|---|---|---|
| Ordered podium | [Profile comparison and 100 epochs](figures/q1_profiles.png) | [Full](weights/q1_full.pt), [PCA](weights/q1_pca.pt), [PCA at epochs 10 and 100](weights/q1_pca_100.pt), [Validation](weights/q1_validation.pt) |
| 001–005 | [Hits](figures/tests_001_004_hits.png), [loss](figures/tests_001_004_loss.png), [PCA](figures/tests_001_004_pca.png), [Abu Dhabi picks](figures/tests_001_004_picks.png), [capacity](figures/tests_005_capacity.png), [original loss chart](figures/tests_005_original_loss.png) | [25 selected models](weights/tests_001_005.pt) |
| 006–010 | [Validation windows](figures/tests_006_010_windows.png), [test hits and changed calls](figures/tests_006_010_hits.png) | [90 models including grid controls](weights/tests_006_010.pt) |
| 011–015 | [Changed calls and Brier score](figures/tests_011_015_teammates.png) | [50 sigmoid fits](weights/tests_011_015.pt) |

**Provenance.** `q1_full.pt`, `q1_pca.pt` and `q1_pca_100.pt` are original checkpoints. The validation and numbered bundles were regenerated with code from `4cc2a70`. The restored validation and 001–005 models matched the archived picks and selected epochs. Tests 006–015 reproduced the reported aggregate results. These reruns use the same races and do not provide independent evidence of generalization.

**Load a model without training.** Run from the repository root. Test 007 with seed 42 selected 60 of 84 podium drivers in the 28 retrospective races.

```python
from pathlib import Path
import torch
from ai.neural_network.models.mlp import Hyperparameters, build_model

folder = Path("results/weights")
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


## Checkpoint formats

Always load trusted local files on CPU with the restricted weights loader shown above. Keep the feature order and the preprocessing parameters specific to the chosen window.

| Files | Layout |
|---|---|
| Full and PCA ordered models | Five state dictionaries in `weights`, keyed by seed. For PCA, the original column list describes the full input. The network consumes seven context and flag columns plus the projected profile. |
| PCA at 100 epochs | One seed. Select `best_weights` or `final_weights` and use the matching epoch field. |
| Validation and 001–010 bundles | Select the training window, model and seed as above. Each run has its own configuration and state dictionary. |
| 011–015 bundle | Each window holds one sigmoid fit per variant. Standardize the ordered inputs with that entry's mean and scale, then apply the stored linear weights and bias followed by a sigmoid. |

The two loss plots for 005 preserve the original rendering and the later comparison. The figure labels retain the historical term *test* for the final 28 races.
