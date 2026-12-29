# Formula 1 research notes · 2023–2025

**Manual preprocessing.** The [independent workspace](../preprocessing/README.md) is reserved for the user’s own preprocessing code. The Q1 inventory and samples in `preprocessing/input/` are a snapshot of the 60 Abu Dhabi entries. The main pipeline leaves these copies unchanged. Use `data/derived/` for the expanded sample.

**Current status.** The four files in `data/derived/` cover 556 starts across 28 Grands Prix. The 548 official best Q1 laps contain 176,210 car samples. Eight starters had no official Q1 time, including Logan Sargeant in Abu Dhabi 2023. Their rows have `q1_missing = 1`, empty time and speed fields and a `null` profile. Distance resampling, PCA on full profiles and MLP training are still pending.

**Exploratory PCA.** The [Q1 notebook](../preprocessing/src/01_q1_exploration.ipynb) uses six lap summaries and fits scaling and PCA on 351 profiles from the first 18 races. The next four races supply 79 profiles and the last six supply 118. The first two components explain 76.5% of training variance. Differences between race means account for 95.7% of the variation in this plane. After subtracting each race mean and fitting again, the first two components explain 55.4% of the remaining training variance. The podium groups overlap in both views. These descriptive results use the actual starter roster. Check late withdrawals against the forecast cutoff before evaluating predictions.

**Project migration.** The event exports moved to `data/events/`, the initial Verstappen experiment to `archive/` and the scripts to `pipeline/`. Checksums of the four data collections matched before and after the move, covering 491 files excluding scripts. All 60 rows of the original Q1 inventory retained their values. Paths changed and `driver_id` was added. A subsequent English translation updated the explanatory text in the exports and generators. See the [pipeline guide](pipeline.md) for commands and output schemas.

## Weekend coverage

| Event (meeting key) | Laps | Car samples | Location records | Official best Q1 laps | Car samples per best Q1 lap |
|---|---:|---:|---:|---:|---:|
| Bahrain 2023 (1141) | 2,555 | 2,255,560 | 2,296,740 | 20 | 345–359 |
| Abu Dhabi 2023 (1226) | 2,625 | 2,123,827 | 2,186,302 | 19 | 312–326 |
| Bahrain 2024 (1229) | 2,666 | 2,170,000 | 2,214,860 | 20 | 335–353 |
| Saudi Arabia 2024 (1230) | 2,495 | 2,155,378 | 2,233,818 | 19 | 325–345 |
| Australia 2024 (1231) | 2,673 | 2,033,424 | 2,085,956 | 19 | 285–302 |
| Japan 2024 (1232) | 1,982 | 2,270,900 | 2,314,480 | 20 | 329–354 |
| China 2024 (1233) | 2,361 | 2,171,420 | 2,208,560 | 20 | 341–365 |
| Miami 2024 (1234) | 2,465 | 2,010,760 | 2,050,700 | 20 | 322–341 |
| Emilia Romagna 2024 (1235) | 2,316 | 1,683,920 | 1,727,160 | 19 | 278–299 |
| Monaco 2024 (1236) | 2,831 | 1,974,520 | 2,017,960 | 18 | 258–280 |
| Canada 2024 (1237) | 2,841 | 1,921,520 | 1,986,560 | 20 | 261–278 |
| Spain 2024 (1238) | 3,049 | 2,095,300 | 2,164,080 | 20 | 272–285 |
| Austria 2024 (1239) | 2,519 | 1,592,869 | 1,544,296 | 20 | 234–253 |
| Great Britain 2024 (1240) | 2,702 | 2,111,919 | 2,175,662 | 19 | 336–365 |
| Hungary 2024 (1241) | 2,986 | 2,197,860 | 2,277,267 | 20 | 283–305 |
| Belgium 2024 (1242) | 1,274 | 1,311,000 | 1,354,620 | 20 | 432–449 |
| Netherlands 2024 (1243) | 2,681 | 2,114,834 | 2,156,778 | 18 | 260–282 |
| Italy 2024 (1244) | 2,553 | 1,998,160 | 2,080,520 | 20 | 291–312 |
| Azerbaijan 2024 (1245) | 1,267 | 1,009,760 | 1,040,340 | 19 | 382–402 |
| Singapore 2024 (1246) | 1,453 | 1,138,875 | 1,169,454 | 20 | 329–343 |
| United States 2024 (1247) | 1,340 | 1,053,024 | 1,069,034 | 20 | 344–362 |
| Mexico 2024 (1248) | 2,884 | 2,312,402 | 2,362,708 | 20 | 286–312 |
| Brazil 2024 (1249) | 1,528 | 1,381,040 | 1,420,060 | 18 | 329–350 |
| Las Vegas 2024 (1250) | 1,285 | 1,088,360 | 1,118,860 | 20 | 341–361 |
| Qatar 2024 (1251) | 1,313 | 1,041,522 | 1,057,778 | 20 | 295–323 |
| Abu Dhabi 2024 (1252) | 2,614 | 2,095,973 | 2,161,855 | 20 | 307–324 |
| Japan 2025 (1256) | 2,409 | 2,016,880 | 2,068,680 | 20 | 314–339 |
| Abu Dhabi 2025 (1276) | 2,884 | 2,064,500 | 2,109,480 | 20 | 299–323 |
| **Total** | **64,551** | **51,395,507** | **52,654,568** | **548** | **234–449** |

The 2024 season covers all 24 qualifying sessions and races, with 476 starts and 469 profiles. The archive includes 97 of 120 sessions. The registry lists 23 incomplete practice and sprint sessions under `pending_sessions`. Totals include FP1-only participants, non-starters and samples outside lap windows. The Q1 inventory covers race starters only. Its `file` field is relative to the project root. `q1_lap` is the qualifying lap number. `window_delta_ms` is the window duration minus the official lap time in milliseconds.

The Q1 inventory excludes race results. All four files use the composite key `(meeting_key, driver_id)`. The [driver registry](../config/drivers.json) has 28 persistent local IDs. Jack Doohan retains the same ID with car 61 in Abu Dhabi 2024 and car 7 in Japan 2025. Nyck de Vries joins the sample in Bahrain 2023.

The exports cover 2,337 driver-session pairs. Australia has 97 because Sargeant withdrew after FP2. We compared individual drivers with the full JSON and both sample streams with the [OpenF1](https://openf1.org/docs/) downloads. The [event registry](../config/events.json) stores session keys and reference values for starting positions, Q1 times, race classifications and lap counts. The following official Formula 1 records cover the standard adapter. Abu Dhabi 2023 has a separate section below.

| Event | Grid | Qualifying | Race |
|---|---|---|---|
| Bahrain 2023 | [Starting grid](https://www.formula1.com/en/results/2023/races/1141/bahrain/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2023/races/1141/bahrain/qualifying) | [Classification](https://www.formula1.com/en/results/2023/races/1141/bahrain/race-result) |
| Bahrain 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1229/bahrain/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1229/bahrain/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1229/bahrain/race-result) |
| Saudi Arabia 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1230/saudi-arabia/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1230/saudi-arabia/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1230/saudi-arabia/race-result) |
| Australia 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1231/australia/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1231/australia/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1231/australia/race-result) |
| Japan 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1232/japan/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1232/japan/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1232/japan/race-result) |
| China 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1233/china/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1233/china/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1233/china/race-result) |
| Miami 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1234/miami/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1234/miami/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1234/miami/race-result) |
| Emilia Romagna 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1235/emilia-romagna/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1235/emilia-romagna/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1235/emilia-romagna/race-result) |
| Monaco 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1236/monaco/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1236/monaco/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1236/monaco/race-result) |
| Canada 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1237/canada/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1237/canada/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1237/canada/race-result) |
| Spain 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1238/spain/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1238/spain/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1238/spain/race-result) |
| Austria 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1239/austria/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1239/austria/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1239/austria/race-result) |
| Great Britain 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1240/great-britain/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1240/great-britain/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1240/great-britain/race-result) |
| Hungary 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1241/hungary/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1241/hungary/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1241/hungary/race-result) |
| Belgium 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1242/belgium/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1242/belgium/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1242/belgium/race-result) |
| Netherlands 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1243/netherlands/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1243/netherlands/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1243/netherlands/race-result) |
| Italy 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1244/italy/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1244/italy/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1244/italy/race-result) |
| Azerbaijan 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1245/azerbaijan/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1245/azerbaijan/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1245/azerbaijan/race-result) |
| Singapore 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1246/singapore/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1246/singapore/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1246/singapore/race-result) |
| United States 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1247/united-states/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1247/united-states/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1247/united-states/race-result) |
| Mexico 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1248/mexico/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1248/mexico/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1248/mexico/race-result) |
| Brazil 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1249/brazil/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1249/brazil/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1249/brazil/race-result) |
| Las Vegas 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1250/las-vegas/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1250/las-vegas/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1250/las-vegas/race-result) |
| Qatar 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1251/qatar/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1251/qatar/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1251/qatar/race-result) |
| Abu Dhabi 2024 | [Starting grid](https://www.formula1.com/en/results/2024/races/1252/abu-dhabi/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2024/races/1252/abu-dhabi/qualifying) | [Classification](https://www.formula1.com/en/results/2024/races/1252/abu-dhabi/race-result) |
| Japan 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1256/japan/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1256/japan/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1256/japan/race-result) |
| Abu Dhabi 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/race-result) |

### New circuits

- **Bahrain 2023.** OpenF1 returned HTTP 404 for `pit` in all five sessions. The overview lists these session keys in `unavailable_pit_sessions`. Treat `pit_events_available = false` as missing data. Five untimed first out laps lack both a timing start and a pit exit. The flag `estimated_start_first_motion` marks an estimate from the first moving sample after the session opened. These laps belong to Albon in FP1, Stroll and Bottas in FP2, Norris in FP3 and Tsunoda in qualifying. None is a selected best Q1 lap.
- **Australia 2024.** Sargeant withdrew after FP2. Albon appears in the FP2 roster with no classification or lap records. His samples remain in `outside_laps`. Sainz's FP1 timing feed skips laps 3 and 4 and contains conflicting times for laps 1, 2 and 5. The three ambiguous records remain in `excluded_lap_records`. The 18 windows for laps 6–23 retain their original numbers.
- **Canada 2024.** Doohan replaced Ocon for FP1. Russell's best Q1 lap includes two brake readings of 104 and one throttle reading of 104 in those same two samples. The raw values are preserved.
- **Great Britain 2024.** Gasly qualified but did not start. His session data and Sargeant's Australian practice data are in `non_starters`. Neither entry has a target. Hadjar, Colapinto, Bearman and Doohan appear in `fp1_only_drivers`.
- **Pit-lane starts.** The grid feature uses the published position for Zhou in Australia, Bottas and Zhou in Canada and Pérez in Great Britain. The first lap has no recorded start for Zhou in Australia or Pérez in Great Britain. The assembler uses the race control start for those two windows and marks them `start_from_race_control`.
- **Italy 2024 and Japan 2025.** Antonelli in Monza and Hirakawa in Suzuka appear only in FP1 for these events. Each weekend contributes 20 race starters to the derived files. In Japan, Sainz qualified 12th and started 15th. Both positions are preserved.
- **Spain, Hungary and Mexico 2024.** Each event contributes 20 official Q1 profiles. Albon, Gasly and Ocon started from the pit lane respectively. Their first race windows use the race control start. Albon has no FP2 classification or lap records in Mexico. His samples remain in `outside_laps`.
- **Netherlands 2024.** The event is included in the dataset. OpenF1 reports zero qualifying laps for Albon after disqualification despite 18 timing records. Sargeant has no qualifying classification.
- **2024 qualifying exclusions.** Zhou in Saudi Arabia and Sargeant in Imola had no official Q1 time. Hülkenberg and Magnussen in Monaco, Albon in the Netherlands and Gasly in Azerbaijan were disqualified from qualifying. Sargeant did not participate in qualifying in the Netherlands. These seven starters have null profiles.
- **Austria 2024.** The FP1 location feed has no samples in 87 lap windows. The registry records the affected windows and the verifier checks the raw streams. The sprint remains pending.
- **Brazil 2024.** Albon and Stroll did not start. Hülkenberg started and was disqualified. His target is zero and the 31 timing records remain in `excluded_lap_records`.
- **Japan 2024.** Reversed timestamps for laps 1 and 2 after the red flag leave 36 ambiguous timing records outside the lap windows. The FP2 classification is missing for seven drivers.
- **Qualifying restarts.** The first Q2 start closes the Q1 window. For example, race control recorded Q1, Q1, Q2, Q3 in Bahrain 2023 and Great Britain 2024, and Q1, Q2, Q2, Q3 in Japan 2025. Hungary 2024 recorded Q1, Q1, Q2, Q3, Q3.

### Abu Dhabi 2024 and 2025

- **Pérez, 2024.** Race control deleted and later reinstated his 83.559 s Q1 time. The CSV marks `reinstated = 1`. He started the race and retired on lap 1 with zero completed laps. His target is 0 and his race samples are in `outside_laps`. The incomplete laps of Pérez, Bottas, Colapinto and Lawson remain in `excluded_lap_records`.
- **Russell, 2024, and Antonelli, 2025.** Code 104 appeared in throttle or brake on their best Q1 laps, in one and four samples respectively. Both laps carry the `raw_control_over_100` flag. The original values are intact. Decide how to handle them before interpolation.
- **Additional numbers, 2024.** The FP2, FP3 and race batches contained 283 car samples and 272 location records for numbers outside the corresponding session rosters. All measured channels were zero. These rows remain in `raw/` only.

### Reproduce the checks

Run `node pipeline/run.cjs check` from the project root to check derived outputs without writing files. Run `node pipeline/run.cjs all` to verify the event exports, regenerate derived files and test them. Both commands work offline. Full verification uses a separate process for each event.

The [downloader](../pipeline/openf1/download.cjs) and [assembler](../pipeline/openf1/assemble.cjs) accept meeting keys. They run separately. Assembly overwrites the selected event's exports. Abu Dhabi 2023 has its own scripts.

## Research questions

1. **Telemetry and pace.** How do braking, acceleration and cornering relate to lap time? Start with Verstappen and Pérez at the same circuit. Account for tyre compound, tyre age, session and flags. These observations alone cannot separate driver effects from car setup.
2. **Podium prediction.** Once the starting grid is published, predict three distinct drivers in P1–P3 order. Does telemetry improve on the starting grid baseline? Does PCA reduce MLP overfitting?

Use Abu Dhabi 2023 to validate the processing steps and compare results at the same circuit in 2024 and 2025. Use Sakhir, Monza and Suzuka to check how those steps handle different lap lengths and track layouts. The **2026 season is out of scope**. Telemetry availability for 2018–2022 remains unconfirmed. Retain drivers regardless of team strength or starting position.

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
3. Compare profiles with baseline features. Verstappen’s Abu Dhabi 2023 row includes grid and qualifying positions, Q1 time of 84.160 s and speeds from 66 to 331 km/h. A candidate profile uses 200 points × 6 channels = 1,200 values plus context. The resolution is provisional.
4. Prevent leakage. Use only pre-start information. Assign `target` values 1–3 to podium finishers and 0 to all other starters. The Abu Dhabi 2023 reference order is VER, LEC, RUS. Exclude the current race data, final points and full-weekend summaries.
5. Split whole events chronologically. Fit imputation, standardization and PCA on training events only. Compare the grid baseline with MLPs using context alone, engineered features, the full profile and PCA of the same profile. Measure winner accuracy, correct podium picks and exact P1–P3 order.

Twenty-eight races yield 28 winners and 84 podium labels. Three of the events took place at Yas Marina. This sample supports pipeline checks but is too small for a reliable estimate of generalization.

### Verify Abu Dhabi 2023 separately

From the project root, run the local verifier without downloading data again.

```powershell
node --max-old-space-size=7000 .\pipeline\openf1\legacy2023\verify.cjs
```

Expect 100 driver-session pairs, 2,625 laps and four empty windows for car 3 in session 9191. The [splitter](../pipeline/openf1/legacy2023/split.cjs), [assembler](../pipeline/openf1/legacy2023/assemble.cjs) and [verifier](../pipeline/openf1/legacy2023/verify.cjs) are specific to this weekend.
