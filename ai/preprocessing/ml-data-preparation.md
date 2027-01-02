# ML data preparation pipeline

This guide summarizes an external classroom lesson (`1_ML_Pipeline.ipynb`, outside this repository) and applies it to the F1 podium prediction project. Start with the [existing local tables](../../README.md#local-inputs). The steps below describe how to turn those tables into model inputs and aligned labels for each split.

## A four-row example

Suppose we want to predict whether a student will pass an exam. The notebook removes one study time to demonstrate how to handle a missing value.

| Age | Hours studied | Passed |
|---:|---:|---:|
| 22 | 2 | 0 |
| 24 | missing | 1 |
| 21 | 1 | 0 |
| 26 | 5 | 1 |

Treat these four rows as training data. The observed study times have mean `(2 + 1 + 5) / 3 = 8/3 ≈ 2.67` hours. Fill the missing entry in that column only. If a validation row also lacks study time, reuse the training mean.

The feature matrix `X` has shape `(4, 2)` with columns `age` and `hours_studied`. The label vector `y = [0, 1, 0, 1]` has shape `(4,)`. After imputation, the second row of `X` is `[24, 8/3]` and its label is still `1`. Filtering or sorting just one of the two arrays can silently break this pairing.

## From a question to a deployed model

| Stage | Decision or check |
|---|---|
| 1. Define the goal | Specify the prediction time, the target, whether the task is classification or regression, and how to measure success. |
| 2. Collect and split | Check source reliability and coverage. Reserve separate training, validation and test sets. |
| 3. Understand the data | Inspect training rows, distributions, relationships, missing values and class balance. Investigate unusual observations. |
| 4. Prepare inputs | Resolve duplicates and inconsistent units. Separate features from labels, handle missing values, encode categories and scale numerical columns. Consider dimensionality reduction. |
| 5. Train | Start with a baseline. Fit candidate models on training data and use validation results to tune them. |
| 6. Evaluate | Review errors by class or range on validation data. Once the choices are fixed, report the chosen metrics on the held-out test set. |
| 7. Deploy and monitor | Track input quality and performance as new outcomes arrive. Reassess the model when conditions change. |

The notebook demonstrates data handling and exploration. It outlines training, evaluation and deployment as later stages.

## What to inspect before training

| Question | Practical check |
|---|---|
| Does each column mean what we expect? | Use pandas `head()`, `info()` and `describe()` to review rows, types, counts and ranges. Count missing entries per column with `isna().sum()`. |
| Are the arrays ready? | Check NumPy `shape` and `dtype`. For a two-dimensional array, `X[:, 1]` selects the second feature for every sample. A vectorized operation such as `scores / 100` rescales the whole array. |
| Are there outliers or rare classes? | Plot a histogram of each numerical feature and count labels. Check extreme values against the source before deciding how to handle them. |
| Do features separate the classes? | Draw a Matplotlib scatter plot and color points by label. Look for overlap, clusters and suspiciously perfect separation. |
| Could a feature reveal the answer? | Inspect pairwise correlations with `corr()` and a heatmap. Verify when each feature becomes available, even if its correlation is weak. |

In the notebook's second example, a score of 70 or higher identifies every passing student in the eight rows. An exam score would leak the outcome in a **pre-exam** forecast. The prediction time determines whether a feature is usable.

## Applying the workflow to F1

1. **Set the cutoff.** Predict the podium after the grid is published and before the race starts. Compare a grid-only baseline with models that also use Q1. Choose metrics such as winner accuracy, the number of correct podium picks and exact top-three order.
2. **Align the rows.** Match `features.csv` to `targets.csv` one-to-one on `(meeting_key, driver_id)`. Check both key sets against the starter list before joining. Keep the keys for verification and event grouping. Exclude them from `X`. Use `target` for `y`, with 1–3 for podium positions and 0 for all other starters.
3. **Split by race.** Assign whole Grands Prix to training, validation and test in chronological order. Check that each race appears in exactly one split. Randomly splitting drivers could put teammates and rivals from the same weekend on both sides of the evaluation.
4. **Inspect training events.** Check grid positions, official best Q1 times in seconds and speeds in km/h. Use `q1.csv` and `q1_samples.jsonl` to investigate gaps. Keep starters without an official Q1 lap, preserve `q1_missing` and leave the source fields missing. Exclude race results, points and race telemetry from inputs.
5. **Fit preprocessing on training events only.** Choose a missing-value strategy for the experiment. Fit any imputer, encoder, scaler and optional PCA on training rows. Apply those same fitted transformations to validation and test rows. Keep the original exports unchanged.
6. **Check the handoff.** For each split, verify that `X.shape[0] == len(y)`, that the ordered keys agree row by row and that all splits use the same feature order. Record split membership, feature names and fitted transformations with the experiment.

See the [research notes](../../docs/session.md) for current coverage and open questions. The [manual preprocessing workspace](README.md) stays separate from automated builds.
