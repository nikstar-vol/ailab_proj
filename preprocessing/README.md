# Read this before preprocessing Q1 data

The input snapshots stay outside Git. On a fresh checkout, first obtain the local event exports and run `node pipeline/run.cjs build` from the project root. Copy `q1.csv` and `q1_samples.jsonl` from `data/derived/` into `preprocessing/input/` to initialize the workspace. Keep existing snapshots if you want to reproduce an earlier experiment.

**Start with `q1.csv`.** Find the row for `1226` and `max_verstappen`. Then open `q1_samples.jsonl` and find the object with the same `meeting_key` and `driver_id`. The CSV describes the lap. The JSONL file contains its samples.

| Folder | Purpose |
|---|---|
| [input/](input/) | Independent copies of both Q1 files. Keep them as a starting point for repeatable experiments |
| `src/` | Your scripts or notebooks. Choose any programming language and libraries |
| `output/` | Your processed tables, plots and intermediate files |

The main pipeline leaves this workspace untouched. Rebuilding the project will not refresh these copies. The two Q1 input files exclude race labels. For all 28 Grands Prix, use the [four files in `data/derived/`](../docs/pipeline.md#outputs-in-dataderived). They cover 556 starts and 548 Q1 profiles.

The current local exploration files in `output/` are separate snapshots. `q1_combined.jsonl` has one row per start. `q1_exploration.csv` contains 176,210 telemetry samples and eight rows for missing profiles. Both include `target`. Keep it out of model inputs and group samples by `(meeting_key, driver_id)` before building driver cards. These files stay local and the pipeline does not generate them.

Use `meeting_key` to group the CSV by event. The `grand_prix` column is blank for all 6,028 rows of Abu Dhabi 2023 (`meeting_key = 1226`).

## Explore all 28 Grands Prix

Open [01_q1_exploration.ipynb](src/01_q1_exploration.ipynb) and run all cells with a Jupyter kernel that has NumPy, pandas and Matplotlib. The notebook reads the local `output/q1_combined.jsonl` snapshot and the event registry. It checks coverage, compares Q1 pace with podium results and projects six telemetry summaries onto two principal components. The plots appear in the notebook. The first 18 races determine the scaling and PCA directions.

## What has already been done

The pipeline selected each starter’s best official Q1 lap where one was available. Samples are grouped by lap and retain the original timestamps and sensor codes. Missing values have not been imputed. The streams have not been resampled by distance or standardized.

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
- In the Abu Dhabi snapshot, `brake` takes values 0, 100 and 104, and `drs` takes values 8, 10, 12 and 14. The full 28-event sample also includes DRS codes 9 and 11. At Abu Dhabi, Russell has one sample with throttle or brake above 100 in 2024. Antonelli has four in 2025. Decide how to handle code 104 before converting these channels.
- Race control deleted and later reinstated Pérez’s 83.559 s lap in 2024. The CSV records `reinstated = 1`.

For podium prediction, use only information available before the race starts. To reproduce lap selection yourself, start with the 2023 event overview (`data/events/2023/abu_dhabi/Abu_Dhabi_2023_overview.json`). The [research notes](../docs/session.md) explain the event exports.
