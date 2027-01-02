# Phase 2 logbook · Tests 016–036

**Logbooks** · [Phase 1 (001–015)](phase-1-logbook.md) · **[Phase 2 (016–036)](phase-2-logbook.md)** · [Phase 3 (037–055)](phase-3-logbook.md)

[Main findings](README.md) · [Research plan](../ailab_research_plan.md) · [Run records](../experiments.md)

We asked whether a multilayer perceptron (MLP) could use a driver's best official Q1 lap to improve on the first three starters. Tests 016–036 cover 19 prediction models and two analyses of their representations. Repeated controls retain their original numbers.

## Reading the scores

If the model picks A, B and C and the podium is B, C and D, it earns **two hits out of three**. We select the three highest positive-class scores, breaking ties in grid order. Finish order within the podium does not affect the count.

The sample contains **991 starts in 50 races**, with 975 official Q1 times and 974 usable profiles. All prediction models kept the 17 starts without usable telemetry. Each row represents one actual starter. Late withdrawals may change the field relative to what was known at grid publication.

| Window | Training races | Validation races | Training starts | Validation starts |
|---|---|---|---:|---:|
| 1 | 1–10 | 11–14 | 199 | 79 |
| 2 | 1–14 | 15–18 | 278 | 80 |
| 3 | 1–18 | 19–22 | 358 | 80 |

Each window used training races alone for imputation, scaling, class weights and any projection fit. We used ReLU, 30% dropout, Adam at 0.001, batches of 32 and seeds 42–46. Each run restored the epoch with the lowest weighted validation cross-entropy out of 100.

**Train** shows the 18-race window. **Val** averages hits over the 12 distinct validation races and five seeds. **SD** measures variation across the five 12-race means. **Gap** averages validation loss minus training loss at the 15 selected epochs. **Retro** covers races 23–50 using the third window. Those 28 races had been examined before this study. The validation races also selected epochs, so neither score is an independent final estimate.

## 016–020 · How much lap detail helps?

The 18 context features include positions, Q1 comparisons, penalties, prior form, lap time, speed range and missingness. Each point on the lap adds speed, engine RPM, throttle, gear, brake and DRS. Ten points therefore give 18 + 10 × 6 = 78 inputs. Hidden layers stayed at 32 and 16 units.

| Test | Points | Inputs | Parameters | Train | Val | SD | Gap | Retro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grid | — | 1 | — | 2.167 | 2.083 | — | — | 2.107 |
| 016 | 0 | 18 | 1,170 | 2.389 | 1.883 | 0.112 | 0.050 | 2.064 |
| 017 | 10 | 78 | 3,090 | 2.211 | 1.817 | 0.137 | 0.115 | 1.814 |
| 018 | 25 | 168 | 5,970 | 2.367 | 1.817 | 0.137 | 0.159 | 1.836 |
| 019 | 50 | 318 | 10,770 | 2.678 | 1.600 | 0.137 | 0.208 | 1.829 |
| 020 | 100 | 618 | 20,370 | 2.911 | 1.617 | 0.240 | 0.247 | 1.714 |

Both 017 and 018 beat 020 in each window but trailed context alone overall. Repeating 003 with 100 additional relative-speed inputs gave 1.650 validation hits. Two questions followed. Would the advantage of coarser profiles survive similar parameter counts? Would replacing speed work better than adding another channel?

[Lap resolution notebook](../../ai/neural_network/experiments/tests_016_020.ipynb)

## 021–025 · Does parameter count explain the difference?

We fixed the second hidden layer at 16 units and selected the first width before training. With *d* inputs and *h* first-layer units, the total is (*d* + 17) × *h* + 50. The largest difference across models was 50 parameters, about 0.41% of the target.

| Test | Points | First width | Parameters | Train | Val | SD | Gap | Retro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 021 | 0 | 345 | 12,125 | 2.367 | 1.900 | 0.091 | 0.050 | 2.071 |
| 022 | 10 | 127 | 12,115 | 2.344 | 1.783 | 0.126 | 0.120 | 1.864 |
| 023 | 25 | 65 | 12,075 | 2.578 | 1.833 | 0.132 | 0.171 | 1.921 |
| 024 | 50 | 36 | 12,110 | 2.711 | 1.650 | 0.091 | 0.222 | 1.779 |
| 025 | 100 | 19 | 12,115 | 2.922 | 1.600 | 0.109 | 0.255 | 1.686 |

The 25-point model gained 0.200, 0.250 and 0.250 hits per race over 100 points in successive windows. Parameter count alone appears insufficient to explain the pattern. The first layer also compressed 618 inputs into just 19 units in 025.

[Matched parameter notebook](../../ai/neural_network/experiments/tests_021_025.ipynb)

## 026–030 · Does PCA help beyond reducing width?

We projected only the 600 standardized profile readings of 020. The 18 context features stayed separate. The widths below follow the 10, 14 and 18 training races. All models used hidden layers of 32 and 16. Each random control used one Gaussian matrix per width with seed 42. Neither method used additional scaling after projection.

| Test | Projection | Widths | Train | Val | SD | Gap | Retro |
|---|---|---|---:|---:|---:|---:|---:|
| 026 | PCA 80% | 8 / 11 / 13 | 2.356 | 1.950 | 0.126 | 0.091 | 2.043 |
| 027 | PCA 90% | 25 / 27 / 26 | 2.667 | 1.850 | 0.137 | 0.162 | 1.914 |
| 028 | PCA 95% | 54 / 62 / 65 | 2.689 | 1.633 | 0.173 | 0.226 | 1.736 |
| 029 | Random, width of 026 | 8 / 11 / 13 | 2.378 | 1.633 | 0.201 | 0.234 | 1.843 |
| 030 | Random, width of 028 | 54 / 62 / 65 | 2.478 | 1.633 | 0.075 | 0.170 | 1.807 |

| Validation races | Grid | Full profile 020 | PCA 80% 026 | Random 029 |
|---|---:|---:|---:|---:|
| 11–14 | 2.250 | 1.400 | 1.550 | 1.250 |
| 15–18 | 2.000 | 1.600 | 2.200 | 1.550 |
| 19–22 | 2.000 | 1.850 | 2.100 | 2.100 |

**Why did 026 lose to the grid overall?** The first window cost 2.8 hits across four races. The next two recovered 0.8 and 0.4. Across 12 races, 026 changed the grid trio 8.8 times on average, gaining 1.4 correct picks and losing 3.0. It improved on 020 in every window. These gains and losses use changes in the total hits per race. The [later comparison](../metrics.md) counts individual exchanges and reports 4.6 gained and 6.2 lost for the same net difference of −1.6.

PCA at 95% tied its random control overall. The 90% threshold had no matched random control. Projection scale and matrix choice remain possible explanations for some differences.

[Projection notebook](../../ai/neural_network/experiments/tests_026_030.ipynb)

## 031–033 · Network size and speed relative to the field

Tests 031 and 032 used exactly the 618 inputs of 020. Test 033 replaced the 100 speed readings in place. A driver at 210 km/h against a field mean of 200 km/h receives 100 × (210 / 200 − 1) = +5% at that point.

| Test | Hidden units | Parameters | Train | Val | SD | Gap | Retro |
|---|---|---:|---:|---:|---:|---:|---:|
| 031 | 8 | 4,970 | 2.878 | 1.567 | 0.149 | 0.282 | 1.643 |
| 020 | 32 → 16 | 20,370 | 2.911 | 1.617 | 0.240 | 0.247 | 1.714 |
| 032 | 128 → 64 | 87,618 | 2.911 | 1.583 | 0.102 | 0.217 | 1.757 |
| 033 | 32 → 16, relative speed | 20,370 | 2.922 | 1.700 | 0.126 | 0.313 | 1.636 |

Neither change in network size improved mean validation hits. Relative speed gained 0.083 hits per race on validation and lost ground on the retrospective races.

## 034–035 · Circuit and driver similarity

For each of 240 eligible 2025 laps on 16 circuits, we compared distances to 312 usable laps from the 2024 training races. We required three reference groups per lap. The first shared only the circuit, the second shared only the driver and the third shared neither. We averaged Euclidean distances within each group per lap and then across laps. Each ratio divides a group mean by the mean for pairs sharing neither.

| Representation | Raw speed, same circuit | Raw speed, same driver | Relative speed, same circuit | Relative speed, same driver |
|---|---:|---:|---:|---:|
| 034 · Profile | 0.408 | 0.991 | 0.550 | 0.987 |
| 035 · First ReLU | 0.513 | 0.929 | 0.580 | 0.934 |
| 035 · Second ReLU | 0.804 | 0.776 | 0.806 | 0.799 |

Circuit similarity weakened and driver similarity increased in the hidden layers. The input comparison used 600 profile values. Hidden layers also received the 18 context features. The distances cannot establish whether the network recognizes drivers or how team and car effects influence its selections.

[Capacity and representation notebook](../../ai/neural_network/experiments/tests_031_035.ipynb)

## 036 · What happened near 200,000 parameters?

The final run used the same inputs as 020 and hidden layers of 256 and 160. Including biases, 619 × 256 + 257 × 160 + 161 × 2 = **199,906 trainable parameters**.

| Test | Train | Val 11–14 | Val 15–18 | Val 19–22 | Val | SD | Gap | Retro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 036 | 2.944 | 1.450 | 1.500 | 1.750 | 1.567 | 0.109 | 0.181 | 1.757 |

The mean loss gap rose from 0.181 at the selected epochs to 1.798 at epoch 100. Test 036 matched the validation score of 031 with about 40 times as many parameters. Its higher training score did not translate into more correct validation picks.

## Reproducing the comparisons

Run the [experiment script](../../ai/neural_network/experiments/podium_experiments.py) from the repository root with the [local inputs](../../README.md#local-inputs). Each command appends aggregate results to the run records. The first four notebooks recompute plots only when training is enabled. The [036–040 notebook](../../ai/neural_network/experiments/tests_036_040.ipynb) includes 036 with the next phase. The final command prints a loss chart for each of the 15 fits of test 036.

```sh
python ai/neural_network/experiments/podium_experiments.py --resolution
python ai/neural_network/experiments/podium_experiments.py --matched
python ai/neural_network/experiments/podium_experiments.py --projection
python ai/neural_network/experiments/podium_experiments.py --representation
python ai/neural_network/experiments/podium_experiments.py --large
```

**Logbooks** · [Phase 1 (001–015)](phase-1-logbook.md) · **[Phase 2 (016–036)](phase-2-logbook.md)** · [Phase 3 (037–055)](phase-3-logbook.md)
