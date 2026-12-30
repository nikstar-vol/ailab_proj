# Local data and pipeline guide

The [project overview](../README.md) describes the research questions. This guide covers the local files and commands used to reproduce the dataset in the [event registry](config/events.json).

## Required files

Use Node.js 24 from the repository root. Git preserves the directory layout with empty `.gitkeep` files. Event exports, raw downloads, derived tables and manual preprocessing snapshots stay local.

For each entry in the [event registry](config/events.json), place the assembled export under its `path`. The `stem` field supplies the filename prefix. For example, the 2023 folder should contain the following files.

```text
data/events/2023/abu_dhabi/
├── Abu_Dhabi_2023_overview.json
├── Abu_Dhabi_2023_full.json
├── drivers/
├── quality.json
└── raw/
```

Repeat this layout for each event with its own filenames. The build reads the overview, driver files and qualifying race control messages. Full verification also needs the full event JSON and original downloads. Abu Dhabi 2023 requires its existing local export.

## Run the pipeline

All four commands work offline without installing packages. With the local exports in place, use this command to verify all registered weekends, regenerate the derived files and run the tests.

```sh
node data/pipeline/run.cjs all
```

| Command | Action | Files written |
|---|---|---|
| `node data/pipeline/run.cjs check` | Recompute outputs in memory, compare them with saved files and run tests | None |
| `node data/pipeline/run.cjs build` | Generate the four derived files from local driver records and run tests | `data/derived/` |
| `node data/pipeline/run.cjs verify` | Check full event JSON files, driver files and original samples one event at a time | None |
| `node data/pipeline/run.cjs all` | Run `verify` followed by `build` | `data/derived/` |

A failure returns a nonzero exit code. Full verification compares each sample with the [OpenF1](https://openf1.org/docs/) downloads. It runs each weekend in a separate Node.js process with a 7,000 MiB heap limit. Downloading and assembling event exports are separate maintenance tasks.

## Outputs in `data/derived/`

Open the Q1 inventory (`data/derived/q1.csv`) to find a driver, lap time, lap number and path to the full driver file. Join tables on **`meeting_key` and `driver_id` together**. Keep these identifiers out of the model inputs.

| File | Contents |
|---|---|
| `q1.csv` | Driver and team, tyre compound, sample counts, quality flags, window duration error in milliseconds and file path relative to the project root |
| `features.csv` | Grid position, qualifying position, Q1 missing indicator, Q1 time in seconds, minimum and maximum speed in km/h |
| `targets.csv` | Official podium positions 1, 2 and 3, with 0 for every other starter |
| `q1_samples.jsonl` | One JSON object per start. Each available `profile` contains the lap window, car telemetry and independently timed location samples |

For example, look up `1226` and `max_verstappen`. Verstappen completed lap 2 in 84.160 s in Q1 in 2023. The lap has 326 car samples and 323 location records. Match the two streams by UTC timestamp.

Logan Sargeant had no official Q1 time at Abu Dhabi 2023. His qualifying position, lap time and speed fields are blank, `q1_missing = 1` and `profile = null`. The files also preserve raw code 104 for George Russell in 2024 and Kimi Antonelli in 2025 at Abu Dhabi. The independent `ai/preprocessing/input/` snapshot still covers the three Abu Dhabi events.

## How the pipeline builds each row

1. Process events in [registry order](config/events.json). Read the `drivers` array in each overview and exclude `fp1_only_drivers`. Resolve each name through the [driver registry](config/drivers.json). Review new spellings before assigning an ID.
2. Select the qualifying lap where `segment === "Q1"` and `matches_official_best === true`. Check the official time, qualifying phase, UTC boundaries, samples, deletions and reinstatements. A repeated start of the same phase keeps its number. Q1 ends at the first Q2 start even after a restart in Q1 (Bahrain 2023) or Q2 (Japan 2025). If two laps match, the build stops unless the registry lists the exact lap numbers in `q1_ties`. For an approved tie, use the earlier lap and preserve both in the export.
3. Build pre-race features and labels separately. The prediction cutoff falls after publication of the grid and before the race starts. Exclude the current race result, points, race telemetry and full-weekend summaries from the features.
4. Check that each output has the same unique keys and that the feature columns match the approved list.

## Adding another event

Create a folder under `data/events/<year>/<event>/` and register a unique `meeting_key`. Check session formats, starter counts, grid penalties, pit-lane starts, non-starters and official classifications. Extend the adapter and regression tests for any new formats.

Qualifying and the race are mandatory. Read completed laps from the official classification because the timing feed can have gaps. The other sessions are either three practices or one practice, sprint qualifying and a sprint. The downloader can resume sessions listed in `pending_sessions`. Assembly and verification skip them while they remain on that list. Once both streams are complete, update the registry and expected totals, then reassemble and verify the event.

The published grid position remains the feature for a pit-lane starter. Where the final grid differs from OpenF1, `openf1_grid` records the source order after removing any `post_qualifying_withdrawals`. The assembler checks the roster against the final `grid`. The overview stores withdrawals and DNS entries in `non_starters` and FP1 substitutes in `fp1_only_drivers`. Only `drivers` contributes rows to the four outputs.

**Baku 2025.** OpenF1 returned no lap list for qualifying session `9900`. The local file `raw/9900_fia_q1.json` contains a `q1` object keyed by car number. For each valid final Q1 result, take `time` and `end_local` from the FIA [session classification](https://www.fia.com/sites/default/files/2025_17_aze_f1_q0_timing_qualifyingsessionprovisionalclassification_v01.pdf) and `lap` and `sectors` from the [sector analysis](https://www.fia.com/sites/default/files/2025_17_aze_f1_q0_timing_qualifyingsessionsectoranalysis_v01.pdf). Exclude Ocon's [disqualified result](https://www.formula1.com/en/results/2025/races/1269/azerbaijan/qualifying). The adapter checks the sum of all three sectors against the official duration, converts the local finish time from UTC+4 and subtracts the duration to estimate the start. The `fia_finish_whole_second` flag identifies all 19 windows. The lap durations have millisecond precision, but the finish timestamp has only whole-second precision. Review these windows before precise alignment. Samples outside the selected windows stay in `outside_laps`.

Use meeting keys with the [downloader](pipeline/openf1/download.cjs) and [assembler](pipeline/openf1/assemble.cjs). The following example downloads missing batches for Bahrain 2023, Italy 2024 and Japan 2025, then rebuilds and verifies Bahrain only. Assembly overwrites the selected event's exports. Follow the [OpenF1 download rules](../AGENTS.md#3-dataset-rules).

```sh
node data/pipeline/openf1/download.cjs 1141 1244 1256
node --max-old-space-size=7000 data/pipeline/openf1/assemble.cjs 1141
node --max-old-space-size=7000 data/pipeline/openf1/verify.cjs 1141
```

After a timeout, rerun the download with a smaller batch size, for example `node data/pipeline/openf1/download.cjs 1141 1244 1256 --batch-size=3`. The downloader checks the saved ranges against the session roster and requests only uncovered drivers. Race and sprint batches contain at most five drivers. Other sessions allow up to ten. The option limits telemetry and location requests only.

Run one downloader. The `--workers` option accepts 1 to 5 workers and defaults to 3. They share a 2.2-second minimum interval between requests and a common pause after HTTP 429. HTTP 413 and size-related 422 responses split a batch in half. For a single driver, the downloader splits the UTC range into adjacent intervals with exclusive upper bounds.

Abu Dhabi 2024 and 2025 use meeting keys `1252` and `1276`. The [Abu Dhabi 2023 scripts](pipeline/openf1/legacy2023/) handle a different raw layout with overlapping batch and individual files. The archived Verstappen example in `data/archive/AbuDhabi_2023_VER/` is already in that export. The separate `data/archive/season_2024/` snapshot also stays outside the build.

For Bahrain 2023, OpenF1 returned no pit records for any session. A driver session with `pit_events_available = false` has unknown pit activity. The flag `estimated_start_first_motion` marks an untimed first out lap whose window starts at the first moving telemetry sample because both the timing start and pit exit are unavailable.

The next proposed experiment compares distance grids of 50, 100 and 200 points. For evaluation on unseen races, split whole events chronologically. Fit imputation, scaling and PCA on training events only.
