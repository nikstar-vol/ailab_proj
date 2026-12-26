# Formula 1 research notes · Abu Dhabi 2023–2025

**Manual preprocessing.** The [independent workspace](../preprocessing/README.md) is reserved for the user’s own preprocessing code. Only the Q1 inventory and samples were copied into `preprocessing/input/`. Scripts belong in `src/` and results in `output/` within that workspace. The main pipeline leaves these copies unchanged.

**Current status.** We verified three weekends at Yas Marina and built baseline driver features (`data/derived/features.csv`), targets (`data/derived/targets.csv`), the Q1 inventory (`data/derived/q1.csv`) and Q1 samples (`data/derived/q1_samples.jsonl`). All four files share 60 keys. We found telemetry for 59 official best Q1 laps. Logan Sargeant had no official time in 2023. His row has `q1_missing = 1`, empty time and speed fields and a `null` profile. Interpolation, PCA and MLP training are still pending.

**Project migration.** The event exports moved to `data/events/`, the initial Verstappen experiment to `archive/` and the scripts to `pipeline/`. Checksums of the four data collections matched before and after the move, covering 491 files excluding scripts. All 60 rows of the original Q1 inventory retained their values. Paths changed and `driver_id` was added. A subsequent English translation updated the explanatory text in the exports and generators. See the [pipeline guide](pipeline.md) for commands and output schemas.

## Weekend coverage

| Event overview | Laps | Car samples | Location records | Official best Q1 laps | Car samples per best Q1 lap |
|---|---:|---:|---:|---:|---:|
| 2023 | 2,625 | 2,123,827 | 2,186,302 | 19 | 312–326 |
| 2024 | 2,614 | 2,095,973 | 2,161,855 | 20 | 307–324 |
| 2025 | 2,884 | 2,064,500 | 2,109,480 | 20 | 299–323 |
| **Total** | **8,123** | **6,284,300** | **6,457,637** | **59** | **299–326** |

Each weekend includes FP1, FP2, FP3, qualifying and the race. Totals include FP1-only participants and samples outside lap windows. The Q1 inventory covers race starters only. Its `file` field is relative to the project root. `q1_lap` is the qualifying lap number. `window_delta_ms` is the window duration minus the official lap time in milliseconds.

The Q1 inventory excludes race results. All four files use the composite key `(meeting_key, driver_id)`. The [driver registry](../config/drivers.json) has 27 persistent local IDs. For example, Hamilton retains the same ID at Mercedes and Ferrari.

For both 2024 and 2025, we checked all 100 driver-session pairs per event. We compared individual drivers with the full JSON and both sample streams with the [OpenF1](https://openf1.org/docs/) downloads. Every included lap in those two weekends has both streams. We checked starting positions, Q1 times, race classifications and lap counts against official Formula 1 records.

| Year | Grid | Qualifying | Race |
|---|---|---|---|
| 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1252/abu-dhabi/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1252/abu-dhabi/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1252/abu-dhabi/race-result) |
| 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/race-result) |

The [event registry](../config/events.json) stores reference values and session keys.

- **Pérez, 2024.** Race control deleted and later reinstated his 83.559 s Q1 time. The CSV marks `reinstated = 1`. He started the race and retired on lap 1 with zero completed laps. His target is 0 and his race samples are in `outside_laps`. The incomplete laps of Pérez, Bottas, Colapinto and Lawson remain in `excluded_lap_records`.
- **Russell, 2024, and Antonelli, 2025.** Code 104 appeared in throttle or brake on their best Q1 laps, in one and four samples respectively. Both laps carry the `raw_control_over_100` flag. The original values are intact. Decide how to handle them before interpolation.
- **Additional numbers, 2024.** The FP2, FP3 and race batches contained 283 car samples and 272 location records for numbers outside the corresponding session rosters. All measured channels were zero. These rows remain in `raw/` only.

### Reproduce the checks

Run `node pipeline/run.cjs check` from the project root to check derived outputs without writing files. Run `node pipeline/run.cjs all` to verify the event exports, regenerate derived files and test them. Both commands work offline. Full verification uses a separate process for each event.

The [downloader](../pipeline/openf1/download.cjs) and [assembler](../pipeline/openf1/assemble.cjs) cover Abu Dhabi 2024 and 2025. They run separately. Assembly overwrites the event exports. The 2023 event has its own scripts.

## Research questions

1. **Telemetry and pace.** How do braking, acceleration and cornering relate to lap time? Start with Verstappen and Pérez at the same circuit. Account for tyre compound, tyre age, session and flags. These observations alone cannot separate driver effects from car setup.
2. **Podium prediction.** Once the starting grid is published, predict three distinct drivers in P1–P3 order. Does telemetry improve on the starting grid baseline? Does PCA reduce MLP overfitting?

Use Abu Dhabi 2023 to validate the processing steps and compare results at the same circuit in 2024 and 2025. The current collection covers only Yas Marina. The **2026 season is out of scope**. Telemetry availability for 2018–2022 remains unconfirmed. Retain drivers regardless of team strength or starting position.

## Abu Dhabi 2023

### Data files

| File or folder | Contents |
|---|---|
| Driver overview (`Abu_Dhabi_2023_overview.json`) | Start here for results, data volumes and gaps in about 59 KB |
| Full JSON (`Abu_Dhabi_2023_full.json`) | 468,062,130 bytes uncompressed. The `drivers` array lists 20 drivers in grid order. The `fp1_only_drivers` array lists 10 additional FP1 participants |
| [Driver files](../data/events/2023/abu_dhabi/drivers/) | Inspect one driver at a time, for example Verstappen (`01_VER.json`), Pérez (`09_PER.json`) or Sargeant (`20_SAR.json`) |
| [API responses](../data/events/2023/abu_dhabi/raw/) | OpenF1 data by session, batch and driver. Concatenating batch files and extracted individual records would double-count samples |
| Lap quality details (`quality.json`) | Session, driver number, lap, flags, window end method, sample count and maximum gap in seconds |

Use `data/events/2023/abu_dhabi` for analysis. The original sample in `archive/AbuDhabi_2023_VER` is already part of the combined dataset.

### Verification results

[OpenF1](https://openf1.org/docs/) supplied the data for Yas Marina, 24–26 November 2023, round 22, `meeting_key = 1226`. We checked the order against the official [starting grid](https://www.formula1.com/en/results/2023/races/1226/abu-dhabi/starting-grid) and [race classification](https://www.formula1.com/en/results/2023/races/1226/abu-dhabi/race-result).

| Session | Session key | Laps | All car samples | Inside lap windows |
|---|---:|---:|---:|---:|
| FP1 | 9190 | 489 | 354,640 | 204,005 |
| FP2 | 9191 | 318 | 354,187 | 132,174 |
| FP3 | 9192 | 398 | 363,620 | 165,454 |
| Qualifying | 9193 | 263 | 351,700 | 109,689 |
| Race | 9197 | 1,157 | 699,680 | 395,420 |
| **Total** | | **2,625** | **2,123,827** | **1,006,742** |

The verifier compared the full JSON with individual driver files and checked 2,123,827 car samples and 2,186,302 location records against downloads. The `outside_laps` arrays preserve 1,117,085 car samples, including periods of inactivity.

- **Daniel Ricciardo, FP2, laps 1–4.** Neither stream has samples in the selected windows. Both arrays are empty. Samples after the red flag were kept outside lap 4.
- **Lap boundaries.** The `window` and `flags` fields describe estimated boundaries and gaps. The `excluded_lap_records` array preserves timing records beyond the official lap count.
- **Q1.** For 19 drivers, exactly one lap matched their official best time. Each lap had 312–326 car samples and no quality flags. Sargeant had no official time. Taking the fastest raw time could select a deleted lap.

### Inspect one lap

In the full JSON, `drivers[0].sessions.qualifying.laps[1]` points to Verstappen’s second qualifying lap. In a driver file, start at `sessions`. His best Q1 lap took 84.160 s and had 326 samples. Pérez set his best time on lap 5 in 84.209 s with 319 samples.

The `timing` object contains lap and sector times. The `compound` field identifies the tyre. The `telemetry` array contains speed, engine speed, throttle, brake, gear and DRS. The `location` array has independent timestamps. Align the streams by UTC time. The full file stores weather and race control messages under `shared_sessions`.

## Next research steps

1. Use the Q1 inventory. Selection already checks `segment === "Q1"` and `matches_official_best === true`. Keep Sargeant’s missing values and `q1_missing = 1`. The imputation strategy remains open.
2. Test the method on Verstappen and Pérez. Integrate speed over time, normalize distance and compare the original curves with 50-, 100- and 200-point grids. Check brake and DRS codes, unusual throttle values and preservation of braking zones.
3. Compare profiles with baseline features. Verstappen’s 2023 row includes grid and qualifying positions, Q1 time of 84.160 s and speeds from 66 to 331 km/h. A candidate profile uses 200 points × 6 channels = 1,200 values plus context. The resolution is provisional.
4. Prevent leakage. Use only pre-start information. Assign `target` values 1–3 to podium finishers and 0 to all other starters. The 2023 reference order is VER, LEC, RUS. Exclude the current race data, final points and full-weekend summaries.
5. After validating the method at Yas Marina, add other tracks. Split whole events chronologically. Fit imputation, standardization and PCA on training events only. Compare the grid baseline with MLPs using context alone, engineered features, the full profile and PCA of the same profile. Measure winner accuracy, correct podium picks and exact P1–P3 order.

Three races at one track support checks across seasons. Evaluating performance at other circuits requires more events.

### Verify 2023 separately

From the project root, run the local verifier without downloading data again.

```powershell
node --max-old-space-size=7000 .\pipeline\openf1\legacy2023\verify.cjs
```

Expect 100 driver-session pairs, 2,625 laps and four empty windows for car 3 in session 9191. The [splitter](../pipeline/openf1/legacy2023/split.cjs), [assembler](../pipeline/openf1/legacy2023/assemble.cjs) and [verifier](../pipeline/openf1/legacy2023/verify.cjs) are specific to this weekend. A general downloader for other events remains future work.
