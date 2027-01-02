# Formula 1 research notes · 2023–2025

> Historical notes. The study closed after test 055. See the [final synthesis](conclusions-and-observations/overall.md) and [reproduction guide](reproduction.md). The final 28 races called “test” or “held out” below are [retrospective](metrics.md#splits-and-uncertainty).

**Manual preprocessing.** The [independent workspace](../ai/preprocessing/README.md) is reserved for the user’s own preprocessing code. The Q1 inventory and samples in `ai/preprocessing/input/` are a snapshot of the 60 Abu Dhabi entries. Use `data/derived/` for the expanded sample.

**Current status.** The four files in `data/derived/` cover 991 starts across 50 Grands Prix. There are 975 official best Q1 times and 974 usable profiles with 309,220 car samples and 315,879 location records. Sixteen starters had no official Q1 time. One further car feed was entirely zero. The local notebook snapshots in `ai/preprocessing/output/` cover the same starts.

## Phase 2 · Lap resolution

The [research plan](ailab_research_plan.md) and [tests 016–020](../ai/neural_network/experiments/tests_016_020.ipynb) focus on overfitting with high-dimensional inputs. The local inputs are fixed. The archive coverage and source checks below document how the sample was assembled.

Across 12 validation races, the 10- and 25-point profiles tied at 1.817 hits per race. Each beat the 100-point profile in all three windows. The 18-feature context control led the five networks at 1.883. The starting grid scored 2.083. The [results table](conclusions-and-observations/phase-2-logbook.md) separates the 28 previously examined races from validation.

## Form model capacity

The [architecture experiment](../ai/neural_network/models/podium_architecture.py) increased the hidden layers from 32/16 to 128/64/32 on the same 14 Form features. Both networks used seeds 42–46, Adam at 0.001, batches of 32 and dropout of 0.30. Training continued for 100 epochs. Each run used the lowest validation loss to select the weights for scoring.

| Hidden layers | Parameters | Median selected epoch | Train hits | Validation hits | Test hits |
|---|---:|---:|---:|---:|---:|
| 32/16 | 1,042 | 48 | 2.300 | 2.000 | 2.021 |
| 128/64/32 | 12,322 | 19 | 2.344 | 2.050 | 2.043 |

Across five runs on the same 28 test races the larger network gained three correct picks in total. It scored higher for three seeds, tied for one and scored lower for one. By epoch 100 the larger network had lower mean training loss (0.120 versus 0.158) and higher mean validation loss (0.583 versus 0.241). The learning curves show earlier overfitting with the larger network. Four validation races and repeated use of these test races limit the conclusions.

## Binary podium experiments

[Tests 001–005](../ai/neural_network/experiments/tests_001_005.ipynb) summarize the [binary experiments](../ai/neural_network/experiments/podium_experiments.py) and the wider Form network. The four MLPs predict podium membership. Each race contributes three picks ranked by positive class score. Equal scores follow grid order. A correct pick counts once, regardless of finish position. Class weighting makes the scores unsuitable as calibrated probabilities.

The [feature builder](../ai/preprocessing/podium_features.py) uses actual starters and official best Q1 laps. Q1 rank and the gap to the fastest lap use available starter times. The teammate gap is the driver's time minus the teammate's time in seconds. Missing teammates and missing profiles stay in the sample. The [penalty registry](../data/config/grid_penalties.json) encodes the published grid drops from the Formula 1 starting-grid notes linked in the race tables below. Each meeting maps driver codes to the sum of explicit place penalties or `back` for a back-of-grid order. Empty entries mean no such penalty was listed. Pit-lane starts and qualifying disqualifications are separate rulings. For example, the [Abu Dhabi 2024 grid](https://www.formula1.com/en/results/2024/races/1252/abu-dhabi/starting-grid) records a ten-place penalty for Leclerc.

Form uses up to five earlier starts per driver in the archive. It includes mean classified finish, podium rate and retirement rate from the overview DNF field. Team form averages the last five available race means under the recorded team name. Missing finishes are skipped in means. A new driver has missing history until the next start. Histories advance after each race, including past test races, with no refitting. The archive has only two 2023 races. Late withdrawals can change field-relative inputs and the set of eligible drivers.

The telemetry models add Q1 time, speed range, a missing-profile flag and 700 profile values. Six channels at 100 distances supply 600 values. Each of 100 relative speeds is `100 × (driver speed / field mean speed − 1)` at that point. Training races alone supply imputation means, scales and PCA. The first 94 components retain 95.06% of the standardized profile variance.

| Inputs | Width | Training hits | Validation hits | Test hits |
|---|---:|---:|---:|---:|
| Grid reference | 1 | 2.17 | 2.00 | 2.11 |
| Grid and qualifying positions | 2 | 2.17 | 2.00 | 2.11 |
| Positions, Q1 comparisons, penalties and form | 14 | 2.30 | 2.00 | 2.02 |
| Form and telemetry | 718 | 2.96 | 1.90 | 1.69 |
| Form and PCA telemetry | 112 | 2.83 | 1.80 | 1.74 |

These are mean hits out of three on 18 training, four validation and 28 test races. Each seed uses the epoch with the lowest validation loss. The test races appeared in earlier experiments. The telemetry models show overfitting. Training losses approached zero while validation losses increased after the early minimum. The two-position model tracked the grid. Its small loss gap alone cannot establish underfitting. See the [experiment log](experiments.md) for run settings and local outputs.

## Regularization and validation

[The validation script](../ai/neural_network/experiments/validate_q1.py) uses the first 10, 14 and 18 races for training, each followed by four validation races. The three validation windows cover 12 distinct races. Each training window supplies its own imputation means, scales and PCA fit. The 95% variance threshold retained 54, 62 and 65 components. The last 28 races were reserved for the earlier comparison below.

Each configuration ran with seeds 42–46, 30% dropout and early stopping on weighted validation loss. The two-position MLP uses grid and qualifying positions. The smaller PCA models use two hidden layers of 32 and 16 neurons. The decay runs use AdamW. The other MLPs use Adam.

| Method | Podium picks out of 3 | Correct winner | Validation loss | Validation minus training loss |
|---|---:|---:|---:|---:|
| Grid | 2.083 | 25.0% | — | — |
| Two positions | 2.083 | 25.0% | 0.985 | 0.026 |
| Original PCA MLP | 1.333 | 15.0% | 1.397 | 0.300 |
| Smaller PCA MLP | 0.983 | 13.3% | 1.436 | 0.207 |
| Smaller PCA MLP, decay 0.001 | 0.983 | 13.3% | 1.436 | 0.207 |
| Smaller PCA MLP, decay 0.01 | 0.983 | 13.3% | 1.436 | 0.206 |

The two-position MLP picked the same three drivers as the grid in all 60 predictions and the same order in 58. No method matched the exact podium order. The smaller PCA network narrowed the average loss gap while validation loss rose and podium hits fell. Both decay settings gave the same aggregate hit rate as the smaller network with Adam. These validation scores guide model selection. The same four races in each window also determine the stopping epoch.

## Full profiles and PCA

[The comparison script](../ai/neural_network/experiments/compare_q1.py) trained both MLPs on 18 races (358 starts) and selected the lowest weighted cross-entropy on four validation races (80 starts). The test covers 28 races (553 starts). PCA fitted on the training profiles retained 95.03% of their variance in 65 components. Both models used the same seven context and missingness features. Each used five seeds (42–46), the same hidden layers, dropout, optimizer and early stopping.

For each race, the script selects three distinct drivers in P1–P3 order. It maximizes the sum of the three position logits minus the corresponding outside-podium logits. The grid baseline takes the first three starters in grid order. The table averages the MLP scores across seeds on the same 28 races.

| Method | Inputs | Correct winner | Podium picks out of 3 | Exact order | Test loss |
|---|---:|---:|---:|---:|---:|
| Grid | 1 | 64.29% | 2.107 | 14.29% | — |
| Full MLP | 607 | 17.86% | 1.250 | 1.43% | 1.397 |
| PCA MLP | 72 | 22.86% | 1.579 | 0.71% | 1.370 |

PCA improved the mean number of correct picks by 0.329 per race. The grid led all three prediction metrics. The mean validation minus training loss at the selected epoch rose from 0.196 to 0.452 with PCA. The smaller test loss came with a wider generalization gap. The four validation races limit the precision of this comparison.

The evaluation uses actual starters. The event registry includes withdrawals and drivers who did not start. A forecast at grid publication would require checking which withdrawals were known then. All 50 podium orders matched the event registry. Reloading the ten sets of weights reproduced the saved predictions and test losses.

**Profile preprocessing.** [Notebook 02](../ai/preprocessing/notebooks/02_q1_profiles.ipynb) samples six car channels at 100 evenly spaced fractions of lap distance. This first experiment keeps 358 training, 80 validation and 553 test starts across 18, 4 and 28 races. Each row has 600 profile values and seven context and missingness features. Training rows supply the fill means and scales. Separate flags distinguish a missing Q1 time from missing telemetry. The notebook works on in-memory copies and leaves the exports and snapshots unchanged.

**MLP architecture.** [Notebook 03](../ai/neural_network/models/03_q1_mlp.ipynb) uses 607 inputs, two hidden layers with 128 and 64 neurons, ReLU, 30% dropout after each activation and four output logits. The default run checks a synthetic batch and leaves the initial weights unchanged. The optional training code uses Adam, class weights from the training split and early stopping on validation loss.

**Exploratory PCA.** The [Q1 notebook](../ai/preprocessing/notebooks/01_q1_exploration.ipynb) uses six lap summaries and fits scaling and PCA on 351 profiles from the first 18 races. The next four races supply 79 validation profiles. The remaining 28 races supply 544 held-out profiles. Expanding the archive left the training and validation races unchanged. The first two components explain 76.5% of training variance. These descriptive results use the actual starter roster. Check late withdrawals against the forecast cutoff before evaluating predictions.

**Earlier 28-race snapshot.** The previous held-out set had 118 profiles from six races. Differences between race means accounted for 95.7% of the variation in the two-component plane. After subtracting each race mean and fitting again, the first two components explained 55.4% of the remaining training variance. The podium groups overlapped in both views.

## Weekend coverage

| Event (meeting key) | Laps | Car samples | Location records | Usable Q1 profiles | Car samples per profile |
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
| Australia 2025 (1254) | 2,549 | 2,151,680 | 2,216,946 | 18 | 279–302 |
| China 2025 (1255) | 2,267 | 2,006,730 | 2,057,678 | 20 | 338–347 |
| Japan 2025 (1256) | 2,409 | 2,016,880 | 2,068,680 | 20 | 314–339 |
| Bahrain 2025 (1257) | 2,605 | 2,153,470 | 2,205,353 | 20 | 330–349 |
| Saudi Arabia 2025 (1258) | 2,410 | 2,104,100 | 2,154,951 | 20 | 323–345 |
| Miami 2025 (1259) | 1,848 | 2,110,560 | 2,177,320 | 19 | 327–344 |
| Emilia Romagna 2025 (1260) | 2,793 | 2,166,840 | 2,245,240 | 19 | 274–289 |
| Monaco 2025 (1261) | 3,569 | 2,121,220 | 2,181,728 | 20 | 257–276 |
| Spain 2025 (1262) | 2,787 | 1,900,102 | 1,959,605 | 19 | 268–279 |
| Canada 2025 (1263) | 3,342 | 2,104,260 | 2,176,940 | 20 | 265–278 |
| Austria 2025 (1264) | 3,153 | 2,139,928 | 2,204,976 | 19 | 238–246 |
| Great Britain 2025 (1277) | 2,447 | 2,138,000 | 2,207,984 | 19 | 303–332 |
| Belgium 2025 (1265) | 2,090 | 2,326,944 | 2,384,092 | 20 | 367–390 |
| Hungary 2025 (1266) | 3,097 | 1,990,520 | 2,049,276 | 20 | 276–296 |
| Netherlands 2025 (1267) | 3,077 | 2,102,352 | 2,158,722 | 19 | 257–277 |
| Italy 2025 (1268) | 2,720 | 1,963,548 | 2,049,106 | 19 | 288–307 |
| Azerbaijan 2025 (1269) | 2,122 | 2,388,514 | 2,432,032 | 19 | 370–395 |
| Singapore 2025 (1270) | 2,764 | 2,120,720 | 2,194,410 | 18 | 323–342 |
| United States 2025 (1271) | 2,348 | 2,053,540 | 2,146,240 | 19 | 333–355 |
| Mexico 2025 (1272) | 3,231 | 2,129,880 | 2,190,900 | 20 | 276–294 |
| Brazil 2025 (1273) | 2,887 | 2,165,224 | 2,180,084 | 19 | 261–272 |
| Las Vegas 2025 (1274) | 2,421 | 2,040,560 | 2,115,868 | 20 | 422–446 |
| Qatar 2025 (1275) | 2,657 | 1,960,058 | 2,030,624 | 20 | 295–317 |
| Abu Dhabi 2025 (1276) | 2,884 | 2,064,500 | 2,109,480 | 20 | 299–323 |
| **Total** | **123,735** | **97,734,257** | **100,374,643** | **974** | **234–449** |

The 2025 archive covers all 120 sessions across 24 Grands Prix. The exports include 24 qualifying sessions, 24 races, 6 sprints, 6 sprint qualifying sessions and 60 practice sessions. The season checks below describe gaps in the source records.

The 2024 season covers all 24 qualifying sessions and races, with 476 starts and 469 profiles. The archive includes 97 of 120 sessions. The registry lists 23 incomplete practice and sprint sessions under `pending_sessions`. Totals include FP1-only participants, non-starters and samples outside lap windows. The Q1 inventory covers race starters only. Its `file` field is relative to the project root. `q1_lap` is the qualifying lap number. `window_delta_ms` is the window duration minus the official lap time in milliseconds.

The Q1 inventory excludes race results. All four files use the composite key `(meeting_key, driver_id)`. The [driver registry](../data/config/drivers.json) has 28 persistent local IDs. Jack Doohan retains the same ID with car 61 in Abu Dhabi 2024 and car 7 in Japan 2025. Nyck de Vries joins the sample in Bahrain 2023.

The exports cover 4,536 driver-session pairs with sample streams. Australia 2024 has 97 because Sargeant withdrew after FP2. We compared individual drivers with the full JSON and both sample streams with the [OpenF1](https://openf1.org/docs/) downloads. The [event registry](../data/config/events.json) stores session keys and reference values for starting positions, Q1 times, race classifications and lap counts. The following official Formula 1 records cover the standard adapter. Abu Dhabi 2023 has a separate section below.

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
| Australia 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1254/australia/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1254/australia/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1254/australia/race-result) |
| China 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1255/china/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1255/china/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1255/china/race-result) |
| Japan 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1256/japan/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1256/japan/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1256/japan/race-result) |
| Bahrain 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1257/bahrain/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1257/bahrain/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1257/bahrain/race-result) |
| Saudi Arabia 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1258/saudi-arabia/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1258/saudi-arabia/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1258/saudi-arabia/race-result) |
| Miami 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1259/miami/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1259/miami/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1259/miami/race-result) |
| Emilia Romagna 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1260/emilia-romagna/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1260/emilia-romagna/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1260/emilia-romagna/race-result) |
| Monaco 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1261/monaco/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1261/monaco/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1261/monaco/race-result) |
| Spain 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1262/spain/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1262/spain/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1262/spain/race-result) |
| Canada 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1263/canada/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1263/canada/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1263/canada/race-result) |
| Austria 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1264/austria/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1264/austria/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1264/austria/race-result) |
| Great Britain 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1277/great-britain/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1277/great-britain/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1277/great-britain/race-result) |
| Belgium 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1265/belgium/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1265/belgium/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1265/belgium/race-result) |
| Hungary 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1266/hungary/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1266/hungary/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1266/hungary/race-result) |
| Netherlands 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1267/netherlands/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1267/netherlands/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1267/netherlands/race-result) |
| Italy 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1268/italy/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1268/italy/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1268/italy/race-result) |
| Azerbaijan 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1269/azerbaijan/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1269/azerbaijan/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1269/azerbaijan/race-result) |
| Singapore 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1270/singapore/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1270/singapore/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1270/singapore/race-result) |
| United States 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1271/united-states/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1271/united-states/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1271/united-states/race-result) |
| Mexico 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1272/mexico/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1272/mexico/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1272/mexico/race-result) |
| Brazil 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1273/brazil/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1273/brazil/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1273/brazil/race-result) |
| Las Vegas 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1274/las-vegas/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1274/las-vegas/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1274/las-vegas/race-result) |
| Qatar 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1275/qatar/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1275/qatar/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1275/qatar/race-result) |
| Abu Dhabi 2025 | [Starting grid](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/starting-grid) | [Qualifying times](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/qualifying) | [Classification](https://www.formula1.com/en/results/2025/races/1276/abu-dhabi/race-result) |

### 2025 season checks

- **Starters.** The 24 races contribute 475 starts. Hadjar in Australia, Sainz in Austria, Colapinto in Great Britain and Hülkenberg in Italy did not start. Stroll withdrew after qualifying in Spain. The [final FIA grid for Spain](https://www.fia.com/system/files/decision-document/2025_spanish_grand_prix_-_final_starting_grid.pdf) puts Bearman 14th. The final grid also differs from the OpenF1 order in Hungary, the Netherlands, Italy, Singapore and Brazil.
- **Official Q1 times.** Eight starters lack a valid time. They are Bearman in Australia, Tsunoda in Emilia Romagna, Stroll in the Netherlands, Ocon in Azerbaijan, Sainz and Albon in Singapore, Hadjar in the United States and Bortoleto in Brazil. The remaining 467 times match the qualifying classifications. Stroll set 72.517 s on laps 4 and 11 in Canada. The profile uses lap 4, the first occurrence.
- **Missing car feed.** Russell recorded 87.014 s in Miami. All six car channels were zero for all 332 samples on that lap. Keep the raw records and official time. In the derived files, `q1_missing = 0`, the speed fields are blank, `profile = null` and `flags` includes `zeroed_telemetry`.
- **Miami race timing.** OpenF1 has gaps in the lap list. For example, Verstappen's lap 1 is followed by lap 26. The samples in between remain in `outside_laps`. The completed lap count comes from the race classification.
- **Belgian sprint.** The OpenF1 `pit` endpoint returned HTTP 404 for session `9934`. The flag `pit_events_available = false` means pit activity is unknown.
- **Spanish FP3.** Missing or repeated UTC start times make the first lap windows unreliable for 19 drivers in session `9966`. The 68 ambiguous records remain in `excluded_lap_records`. They do not count towards the lap totals.
- **Baku.** The OpenF1 qualifying lap list was unavailable. The FIA timing data supplies the 19 valid Q1 windows. The event lap count includes only those 19 qualifying laps. The flag `fia_finish_whole_second` distinguishes their estimated window boundaries.
- **Race results.** The labels use final classifications, including the disqualifications in China, Bahrain and Las Vegas. In Las Vegas, Verstappen, Russell and Antonelli receive 1, 2 and 3. Norris and Piastri remain starters with class 0.

### New circuits

- **Bahrain 2023.** OpenF1 returned HTTP 404 for `pit` in all five sessions. The overview lists these session keys in `unavailable_pit_sessions`. Treat `pit_events_available = false` as missing data. Five untimed first out laps lack both a timing start and a pit exit. The flag `estimated_start_first_motion` marks an estimate from the first moving sample after the session opened. These laps belong to Albon in FP1, Stroll and Bottas in FP2, Norris in FP3 and Tsunoda in qualifying. None is a selected best Q1 lap.
- **Australia 2024.** Sargeant withdrew after FP2. Albon appears in the FP2 roster with no classification or lap records. His samples remain in `outside_laps`. Sainz's FP1 timing feed skips laps 3 and 4 and contains conflicting times for laps 1, 2 and 5. The three ambiguous records remain in `excluded_lap_records`. The 18 windows for laps 6–23 retain their original numbers.
- **Canada 2024.** Doohan replaced Ocon for FP1. Russell's best Q1 lap includes two brake readings of 104 and one throttle reading of 104 in those same two samples. The raw values are preserved.
- **Great Britain 2024.** Gasly qualified but did not start. His session data and Sargeant's Australian practice data are in `non_starters`. Neither entry has a target. Hadjar, Colapinto, Bearman and Doohan appear in `fp1_only_drivers`.
- **Pit-lane starts.** The grid feature uses the published position for Zhou in Australia, Bottas and Zhou in Canada and Pérez in Great Britain. The first lap has no recorded start for Zhou in Australia or Pérez in Great Britain. Both windows use the race control start and carry the flag `start_from_race_control`.
- **Italy 2024 and Japan 2025.** Antonelli in Monza and Hirakawa in Suzuka appear only in FP1 for these events. Each weekend contributes 20 race starters to the derived files. In Japan, Sainz qualified 12th and started 15th. Both positions are preserved.
- **Spain, Hungary and Mexico 2024.** Each event contributes 20 official Q1 profiles. Albon, Gasly and Ocon started from the pit lane respectively. Their first race windows use the race control start. Albon has no FP2 classification or lap records in Mexico. His samples remain in `outside_laps`.
- **Netherlands 2024.** The event is included in the dataset. OpenF1 reports zero qualifying laps for Albon after disqualification despite 18 timing records. Sargeant has no qualifying classification.
- **2024 qualifying exclusions.** Zhou in Saudi Arabia and Sargeant in Imola had no official Q1 time. Hülkenberg and Magnussen in Monaco, Albon in the Netherlands and Gasly in Azerbaijan were disqualified from qualifying. Sargeant did not participate in qualifying in the Netherlands. These seven starters have null profiles.
- **Austria 2024.** The FP1 location feed has no samples in 87 lap windows. The registry records the affected windows. The sprint remains pending.
- **Brazil 2024.** Albon and Stroll did not start. Hülkenberg started and was disqualified. His target is zero and the 31 timing records remain in `excluded_lap_records`.
- **Japan 2024.** Reversed timestamps for laps 1 and 2 after the red flag leave 36 ambiguous timing records outside the lap windows. The FP2 classification is missing for seven drivers.
- **Qualifying restarts.** The first Q2 start closes the Q1 window. For example, race control recorded Q1, Q1, Q2, Q3 in Bahrain 2023 and Great Britain 2024, and Q1, Q2, Q2, Q3 in Japan 2025. Hungary 2024 recorded Q1, Q1, Q2, Q3, Q3.

### Abu Dhabi 2024 and 2025

- **Pérez, 2024.** Race control deleted and later reinstated his 83.559 s Q1 time. The CSV marks `reinstated = 1`. He started the race and retired on lap 1 with zero completed laps. His target is 0 and his race samples are in `outside_laps`. The incomplete laps of Pérez, Bottas, Colapinto and Lawson remain in `excluded_lap_records`.
- **Russell, 2024, and Antonelli, 2025.** Code 104 appeared in throttle or brake on their best Q1 laps, in one and four samples respectively. Both laps carry the `raw_control_over_100` flag. The original values are intact. The later preprocessing clips throttle to 100 and treats any positive brake code as active on an in-memory copy.
- **Additional numbers, 2024.** The FP2, FP3 and race batches contained 283 car samples and 272 location records for numbers outside the corresponding session rosters. All measured channels were zero. These rows remain in `raw/` only.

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
| Driver files in `data/events/2023/abu_dhabi/drivers/` | Inspect one driver at a time, for example Verstappen (`01_VER.json`), Pérez (`09_PER.json`) or Sargeant (`20_SAR.json`) |
| API responses in `data/events/2023/abu_dhabi/raw/` | OpenF1 data by session, batch and driver. Concatenating batch files and extracted individual records would double-count samples |
| Lap quality details (`quality.json`) | Session, driver number, lap, flags, window end method, sample count and maximum gap in seconds |

Use `data/events/2023/abu_dhabi` for analysis. The original sample in `data/archive/AbuDhabi_2023_VER` is already part of the combined dataset.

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

The full JSON matched the individual driver files. The checks covered 2,123,827 car samples and 2,186,302 location records against downloads. The `outside_laps` arrays preserve 1,117,085 car samples, including periods of inactivity.

- **Daniel Ricciardo, FP2, laps 1–4.** Neither stream has samples in the selected windows. Both arrays are empty. Samples after the red flag were kept outside lap 4.
- **Lap boundaries.** The `window` and `flags` fields describe estimated boundaries and gaps. The `excluded_lap_records` array preserves timing records beyond the official lap count.
- **Q1.** For 19 drivers, exactly one lap matched their official best time. Each lap had 312–326 car samples and no quality flags. Sargeant had no official time. Taking the fastest raw time could select a deleted lap.

### Inspect one lap

In the full JSON, `drivers[0].sessions.qualifying.laps[1]` points to Verstappen’s second qualifying lap. In a driver file, start at `sessions`. His best Q1 lap took 84.160 s and had 326 samples. Pérez set his best time on lap 5 in 84.209 s with 319 samples.

The `timing` object contains lap and sector times. The `compound` field identifies the tyre. The `telemetry` array contains speed, engine speed, throttle, brake, gear and DRS. The `location` array has independent timestamps. Align the streams by UTC time. The full file stores weather and race control messages under `shared_sessions`.

## Phase 2 closeout

The [phase 2 logbook](conclusions-and-observations/phase-2-logbook.md) covers tests 016–036, including the matched parameter counts, PCA controls, hidden layers and the 199,906-parameter model. The [main findings](conclusions-and-observations/README.md) summarize why the grid still led across 12 validation races. How much additional training data would help remains open.
