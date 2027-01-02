# Q1 preprocessing

[Notebook 02](notebooks/02_q1_profiles.ipynb) and [q1_preprocessing.py](q1_preprocessing.py) read the four tables in `data/derived/` and the race dates in `data/config/events.json`. They prepare the inputs in memory. [Notebook 03](../neural_network/models/03_q1_mlp.ipynb) uses the same Python preprocessing as [train_q1.py](../neural_network/models/train_q1.py). Neither route requires the manual snapshots.

## Manual experiments

The input snapshots stay outside Git. Copy `q1.csv` and `q1_samples.jsonl` from `data/derived/` into `ai/preprocessing/input/` to initialize the workspace. Keep existing snapshots if you want to reproduce an earlier experiment.

**Start with `q1.csv`.** Find the row for `1226` and `max_verstappen`. Then open `q1_samples.jsonl` and find the object with the same `meeting_key` and `driver_id`. The CSV describes the lap. The JSONL file contains its samples.

| Folder | Purpose |
|---|---|
| [input/](input/) | Independent copies of both Q1 files. Keep them as a starting point for repeatable experiments |
| [notebooks/](notebooks/) | Exploration and profile preparation in notebooks 01 and 02 |
| `output/` | Your processed tables, plots and intermediate files |

The two Q1 input files exclude race labels. For all 50 Grands Prix, use the [four files in `data/derived/`](../../README.md#local-inputs). They cover 991 starts, 975 official Q1 times and 974 usable profiles.

The local exploration files in `output/` are separate snapshots. `q1_combined.jsonl` has one row per start. `q1_exploration.csv` contains 309,220 telemetry samples and 17 rows for missing profiles. Both include `target`. Keep it out of model inputs and group samples by `(meeting_key, driver_id)` before building driver cards. These files stay local.

Use `q1_missing` to check for an official time and check `profile` separately before reading telemetry. At Miami 2025, Russell recorded 87.014 s, but all 332 car readings were zero. The raw event retains them. The derived row has the flag `zeroed_telemetry`, blank speed fields and a null profile. In Baku 2025, `fia_finish_whole_second` marks 19 profiles whose finish timestamps have whole-second precision.

Use `meeting_key` to group the CSV by event. The `grand_prix` column is blank for all 6,028 rows of Abu Dhabi 2023 (`meeting_key = 1226`).

## Explore all 50 Grands Prix

Open [01_q1_exploration.ipynb](notebooks/01_q1_exploration.ipynb) and run all cells with a Jupyter kernel that has NumPy, pandas and Matplotlib. The notebook reads the local `output/q1_combined.jsonl` snapshot and the event registry. It checks coverage, compares Q1 pace with podium results and projects six telemetry summaries onto two principal components. The first 18 races determine the scaling and PCA directions, the next four form the validation set and the remaining 28 are [retrospective](../../docs/metrics.md#splits-and-uncertainty) because earlier work already examined them.

## Reproducing the lap and penalty features

**Penalty scale.** With one positive flag in 358 starts, standardization maps 1 to √357 ≈ 18.894 and 0 to −1/√357 ≈ −0.053. This is how [Phase 2](podium_features.py) encoded `back_of_grid` in the 18-race training window. Neither shorter training window contained a positive example. Phase 3's `driver_inputs` passes the flag through as 0 or 1. Preserve the original encoding when repeating a study. Its effect on hits has not been isolated.

**Timing.** A 90.2 s window for a 90.0 s official lap gives `window_delta_ms = (90.2 − 90.0) × 1000 = +200`. [Resampling](q1_preprocessing.py) integrates speed over the recorded window and expresses each sample's position as a fraction of that distance. The [acceleration summary](podium_features.py) divides positive speed increments in m/s by the official lap time. Replacing one duration with the other can move the distance points or leave samples outside the window.

Of 974 usable laps, 309 differed by more than 100 ms in absolute time and 22 by more than 500 ms. The largest discrepancy was −1.890 s for Hamilton in Hungary 2025. For a sensitivity check on those 22 laps, keep the recorded start, end at the official duration, discard later samples and extend the last speed over any remaining gap. Resample both versions at 100 points. The median across laps of the mean absolute speed difference was 10.76 km/h. The median number of points with a different brake state was 7 of 100. This tests one possible boundary change. It cannot identify the true boundaries or quantify a change in prediction accuracy. The published runs used the original windows.

## What has already been done

The inventory contains each starter’s best official Q1 lap where one was available. Samples are grouped by lap and retain the original timestamps and sensor codes. Missing values have not been imputed. The streams have not been resampled by distance or standardized.

The original `input/` snapshot covers only the three Abu Dhabi events with meeting keys `1226` (2023), `1252` (2024) and `1276` (2025). Each file has 60 records, including 59 available profiles. The profiles contain 18,545 car samples and 19,073 location records.

## Reading the files

**CSV** uses UTF-8, commas between fields and a decimal point. `q1_s` is the official time in seconds, `q1_lap` is the lap number and `max_gap_s` is the largest gap in car telemetry, including gaps at the window boundaries. `flags` lists quality issues. Resolve `file` relative to the AIlab project root. The linked driver file contains the entire weekend, including the race result.

**JSONL** stores one complete JSON object per line without an enclosing array. Join it to the CSV using `meeting_key` and `driver_id`. Row order can change.

| Field | Meaning |
|---|---|
| `q1_missing` | 1 if the driver has no official Q1 time, otherwise 0 |
| `profile.window` | Start and end in UTC, method used to determine the boundary and duration in seconds |
| `profile.telemetry` | Car samples with `speed` in km/h, `rpm` in revolutions per minute, selected gear in `n_gear` and raw `throttle`, `brake` and `drs` values |
| `profile.location` | Separate array of `x`, `y` and `z` coordinates on the original OpenF1 scale |
| `date` and `t_s` | UTC timestamp and elapsed seconds from the start of the lap window in each stream |

## Reference cases for your code

| Driver at Abu Dhabi 2023 | Q1 lap | Time (s) | Car samples | Location records |
|---|---:|---:|---:|---:|
| `max_verstappen` | 2 | 84.160 | 326 | 323 |
| `sergio_perez` | 5 | 84.209 | 319 | 331 |
| `logan_sargeant` | — | — | — | — |

- Verstappen’s first car sample arrived at 0.119 s and his first location sample at 0.287 s. Align the streams by timestamp. His 84.155 s window is 5 ms shorter than his official lap time.
- Sargeant has `q1_missing = 1` and `profile = null`. Check for this case before reading the arrays. Zero speed would imply a stationary car.
- In the Abu Dhabi snapshot, `brake` takes values 0, 100 and 104, and `drs` takes values 8, 10, 12 and 14. The full 50-event sample also includes DRS codes 9 and 11. At Abu Dhabi, Russell has one sample with throttle or brake above 100 in 2024. Antonelli has four in 2025. The automated pipeline clips throttle to 100 and marks positive brake codes as active. The local source remains unchanged.
- Race control deleted and later reinstated Pérez’s 83.559 s lap in 2024. The CSV records `reinstated = 1`.

For podium prediction, use only information available before the race starts. To reproduce lap selection yourself, start with the 2023 event overview (`data/events/2023/abu_dhabi/Abu_Dhabi_2023_overview.json`). The [research notes](../../docs/session.md) explain the event exports.
