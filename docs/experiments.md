# Experiment log

Entries follow execution order. Each binary model ranks drivers within a race by podium score. A hit is one correctly selected driver, regardless of position. The grid reference takes the first three starters. Each model uses the same races for every seed.

## 2026-12-31_09-30-48 · Binary Q1 podium

Run `python ai/neural_network/experiments/podium_experiments.py` from the project root.
Outputs in `ai/neural_network/experiments/podium/2026-12-31_09-30-48/` include curves, per-race picks and PCA variance.
Chronological split (races) train 18, validation 4, test 28. Seeds 42–46. MLP 32/16, dropout 0.30, Adam 0.001, batch 32, balanced cross-entropy.
Lowest validation loss over 100 epochs. PCA retained 94 components (95.06%).
Actual starters only. The prior study already examined these test races. Hits ignore order.

| Inputs | Features | Train hits | Validation hits | Test hits | All three on test |
|---|---:|---:|---:|---:|---:|
| Grid | 1 | 2.167 | 2.000 | 2.107 | 28.6% |
| Positions | 2 | 2.167 | 2.000 | 2.107 | 28.6% |
| Form | 14 | 2.300 | 2.000 | 2.021 | 25.7% |
| Telemetry | 718 | 2.956 | 1.900 | 1.693 | 13.6% |
| PCA | 112 | 2.833 | 1.800 | 1.743 | 16.4% |

## 2026-12-31_09-40-07 · Form model architecture

Run `python ai/neural_network/models/podium_architecture.py` on the 14 Form features.
Races in chronological order: 18 training, 4 validation, 28 test.
Seeds 42–46, Adam 0.001, dropout 0.3, batch 32, minimum weighted validation loss over 100 epochs.
Actual starters and previously examined test races. Hits ignore order.
Curves, predictions and loss plot in `ai/neural_network/experiments/architecture/2026-12-31_09-40-07/`.

| Hidden layers | Parameters | Train hits | Validation hits | Test hits |
|---|---:|---:|---:|---:|
| 32-16 | 1042 | 2.300 | 2.000 | 2.021 |
| 128-64-32 | 12322 | 2.344 | 2.050 | 2.043 |

## Tests 006–010 · Additional information beyond grid position

006 gap to fastest Q1 (%), 007 teammate gap (s), 008 prior five team finishes, 009 relative braking share and positive acceleration, 010 combines 009 + 008 by windows beating Grid, then mean hits, then test number. Missing values use training means. 32/16, Adam 0.001, batch 32, dropout 0.30, weighted loss, seeds 42–46. Each four-race validation window after 10/14/18 races also selects the best of 100 epochs. Final 18/4/28 split reuses previously examined races and actual starters. Hits out of three, validation wins vs Grid, test net hits and better/worse race counts vs Grid averaged over seeds. Pair selection is exploratory even if neither block wins.

```text
train_races  val_10  val_14  val_18  val_mean  val_wins  train  test  net_hits  better  worse
model
Grid          2.250   2.000   2.000     2.083         0  2.167 2.107     0.000   0.000  0.000
Grid MLP      2.250   2.000   2.000     2.083         0  2.167 2.107     0.000   0.000  0.000
006           2.000   2.000   2.000     2.000         0  2.178 2.107     0.000   0.200  0.200
007           1.800   2.000   2.000     1.933         0  2.167 2.143     1.000   1.000  0.000
008           2.250   2.000   2.000     2.083         0  2.256 2.093    -0.400   1.000  1.400
009           2.200   2.000   2.050     2.083         1  2.178 2.043    -1.800   2.200  4.000
010           2.050   1.850   2.050     1.983         1  2.322 1.964    -4.000   2.000  5.600
```

## Tests 011–015 · Teammate winner

011 log(1 + grid gap), 012 adds tanh of Q1 gap as % of fastest starter, 013 instead adds the difference in teammate win rates over five prior starts, 014 uses both. 015 adds prior front-start rates to 011 after inspecting 011–014. Both histories use the last five starts, skipping undefined comparisons. Missing Q1 edge = 0, empty history = 0.5. One sigmoid unit, zero start, LBFGS up to 50 steps, mean BCE + 0.01 times squared weights. Train-only scaling. Refit after 10 races and every four thereafter. Three early windows and seven later windows on 28 previously seen races. History advances after each race. Actual starters only. A classified driver beats an unclassified teammate. Omit pairs with neither ranked. Both columns require two positions. Gains and losses vs front starter, ties favor front. Lower Brier is better.

```text
             pairs  hits  accuracy  gained  lost  better_windows  worse_windows  both_hits  both_n  brier
split model
early Grid     117    79     0.675       0     0               0              0         74     105    NaN
      011      117    79     0.675       0     0               0              0         74     105  0.191
      012      117    79     0.675       0     0               0              0         74     105  0.190
      013      117    81     0.692       2     0               1              0         76     105  0.190
      014      117    81     0.692       2     0               1              0         76     105  0.188
      015      117    81     0.692       2     0               1              0         76     105  0.187
later Grid     268   190     0.709       0     0               0              0        164     216    NaN
      011      268   190     0.709       0     0               0              0        164     216  0.192
      012      268   190     0.709       3     3               1              1        164     216  0.193
      013      268   191     0.713       5     4               2              3        165     216  0.189
      014      268   187     0.698       3     6               2              5        161     216  0.190
      015      268   191     0.713       9     8               3              4        165     216  0.184
```

## Tests 016–020 · Q1 profile resolution

016 uses 18 context inputs. 017–020 add six channels at 10/25/50/100 distance points. 003 repeats 020 with relative speed added. MLP 32/16, dropout 0.30, Adam 0.001, batch 32, seeds 42–46. Fit preprocessing on training races only. Four races after 10/14/18 select the lowest weighted validation loss in 100 epochs. Gap = validation minus training loss, averaged across windows and seeds. Hits out of three, seed SD over 12-race means. Last 28 races reused after 18/4. Actual starters. Input width also changes parameter count.

```text
window  val_10  val_14  val_18  validation  seed_sd  train_18  retro_28  inputs  parameters  selected_gap  gap_100
model
Grid     2.250   2.000   2.000       2.083      NaN     2.167     2.107     NaN         NaN           NaN      NaN
016      1.600   2.050   2.000       1.883    0.112     2.389     2.064  18.000    1170.000         0.050    0.899
017      1.500   1.850   2.100       1.817    0.137     2.211     1.814  78.000    3090.000         0.115    1.426
018      1.500   1.850   2.100       1.817    0.137     2.367     1.836 168.000    5970.000         0.159    3.706
019      1.350   1.650   1.800       1.600    0.137     2.678     1.829 318.000   10770.000         0.208    3.481
020      1.400   1.600   1.850       1.617    0.240     2.911     1.714 618.000   20370.000         0.247    1.755
003      1.700   1.350   1.900       1.650    0.246     2.956     1.693 718.000   23570.000         0.271    1.653
```

## Tests 021–025 · Q1 resolution at similar parameter counts

021 uses 18 context inputs. 022–025 add six channels at 10/25/50/100 points. First hidden widths 345/127/65/36/19, second width 16. Width changes how much the first layer compresses the inputs. Dropout 0.30, Adam 0.001, batch 32, seeds 42–46. Train-only imputation and scaling, no PCA. The four races after 10/14/18 select the minimum weighted validation loss over 100 epochs and also supply validation hits. Hits out of three, seed SD over 12-race means. Loss gap = validation minus training, averaged over windows and seeds. Actual starters. Last 28 races retrospective after 18/4.

```text
window  val_10  val_14  val_18  validation  seed_sd  train_18  retro_28  inputs  parameters  selected_gap  gap_100
model
Grid     2.250   2.000   2.000       2.083      NaN     2.167     2.107     NaN         NaN           NaN      NaN
021      1.500   2.100   2.100       1.900    0.091     2.367     2.071  18.000   12125.000         0.050    1.860
022      1.450   1.850   2.050       1.783    0.126     2.344     1.864  78.000   12115.000         0.120    1.762
023      1.600   1.800   2.100       1.833    0.132     2.578     1.921 168.000   12075.000         0.171    3.995
024      1.300   1.800   1.850       1.650    0.091     2.711     1.779 318.000   12110.000         0.222    3.710
025      1.400   1.550   1.850       1.600    0.109     2.922     1.686 618.000   12115.000         0.255    1.968
```

## Tests 026–030 · Compress the 100-point Q1 profile

Repeat 020 with 18 context inputs and 600 profile values. Fit imputation, scaling and PCA on training races only. Keep context outside projections. 026/027/028 retain 80/90/95% variance. 029/030 use Gaussian projections matching 026/028 widths (k by window), one matrix per width, seed 42. No post-scaling. MLP 32/16, dropout 0.30, Adam 0.001, batch 32, seeds 42–46. Four races after 10/14/18 select minimum weighted validation loss over 100 epochs and measure hits out of three. SD across five 12-race means. Gap = validation minus training loss. Actual starters. Last 28 retrospective after 18/4.

```text
window  val_10  val_14  val_18  validation  seed_sd  train_18  retro_28  selected_gap  gap_100    k_10    k_14    k_18
model
Grid     2.250   2.000   2.000       2.083      NaN     2.167     2.107           NaN      NaN     NaN     NaN     NaN
020      1.400   1.600   1.850       1.617    0.240     2.911     1.714         0.247    1.755 600.000 600.000 600.000
026      1.550   2.200   2.100       1.950    0.126     2.356     2.043         0.091    0.167   8.000  11.000  13.000
027      1.450   1.950   2.150       1.850    0.137     2.667     1.914         0.162    0.921  25.000  27.000  26.000
028      1.100   1.700   2.100       1.633    0.173     2.689     1.736         0.226    2.173  54.000  62.000  65.000
029      1.250   1.550   2.100       1.633    0.201     2.378     1.843         0.234    3.046   8.000  11.000  13.000
030      1.000   1.800   2.100       1.633    0.075     2.478     1.807         0.170    5.367  54.000  62.000  65.000
```

## Tests 031–033 · Capacity and relative speed

Repeat 020 (32/16), 031 (8), 032 (128/64) on 18 context and 600 Q1 readings. 033 replaces 100 speeds by percent deviations from field means (32/16). Training-only imputation and scaling, dropout 0.30, Adam 0.001, batch 32, seeds 42–46. Four races after 10/14/18 select minimum weighted validation loss over 100 epochs and measure hits out of three. SD across five 12-race means. Gap = validation minus training loss. Actual starters. Last 28 races retrospective after 18/4.

```text
window  val_10  val_14  val_18  validation  seed_sd  train_18  retro_28  inputs  parameters  selected_gap  gap_100
model
Grid     2.250   2.000   2.000       2.083      NaN     2.167     2.107     NaN         NaN           NaN      NaN
020      1.400   1.600   1.850       1.617    0.240     2.911     1.714 618.000   20370.000         0.247    1.755
031      1.150   1.750   1.800       1.567    0.149     2.878     1.643 618.000    4970.000         0.282    1.090
032      1.250   1.650   1.850       1.583    0.102     2.911     1.757 618.000   87618.000         0.217    1.466
033      1.650   1.550   1.900       1.700    0.126     2.922     1.636 618.000   20370.000         0.313    1.960
```

## Tests 034–035 · Circuit and driver distances

034 uses 600 standardized readings. 035 uses each selected ReLU of 020 and 033 including context, averaged over seeds 42–46. Compare usable 2025 retrospective laps with 2024 training laps. Mean Euclidean distance for same circuit only or same driver only divided by the mean for neither. Equal weight per anchor with all groups present. Descriptive only. Team, weather and circuit conditions can affect these ratios.

```text
                 anchors  circuits  references  circuit_ratio  driver_ratio
model layer
020   034_input  240.000    16.000     312.000          0.408         0.991
      035_relu1  240.000    16.000     312.000          0.513         0.929
      035_relu2  240.000    16.000     312.000          0.804         0.776
033   034_input  240.000    16.000     312.000          0.550         0.987
      035_relu1  240.000    16.000     312.000          0.580         0.934
      035_relu2  240.000    16.000     312.000          0.806         0.799
```

## Test 036 · Large Q1 MLP

Same 618 inputs as 020. Hidden layers (256, 160), dropout 0.30, Adam 0.001, batch 32, seeds 42–46. Training-only imputation and scaling, no PCA. Four races after 10/14/18 select minimum weighted validation loss over 100 epochs and measure hits out of three. SD across five 12-race means. Gap = validation minus training loss. Actual starters. Last 28 races retrospective after 18/4.

```text
window  val_10  val_14  val_18  validation  seed_sd  train_18  retro_28  inputs  parameters  selected_gap  gap_100
model
Grid     2.250   2.000   2.000       2.083      NaN     2.167     2.107     NaN         NaN           NaN      NaN
036      1.450   1.500   1.750       1.567    0.109     2.944     1.757 618.000  199906.000         0.181    1.798
```

## Tests 037–041 · Driver features

037 uses grid and qualifying positions, penalties, missing flags and signed Q1 gaps to fastest, third and teammate in seconds. 038 replaces gaps with percent of fastest. 039 adds field-median deviations in braking share (pp) and positive speed gain per lap second (m/s²) to 037. 040 adds mean finish, podium and DNF rates over five earlier driver starts and team weekends to 037. 041 combines 038 with both blocks. Training-only mean imputation and scaling, binary flags unchanged. MLP 32/16, dropout 0.30, Adam 0.001, four races per batch, seeds 42–46. Fixed 40 epochs, weighted BCE (training negatives per positive), averaged by race. Four races after 10/14/18 score hits out of three. SD across five 12-race means. Gap = validation minus training loss. Exact rate ignores order. Changes and gains/losses against the grid are totals over 12 races averaged across seeds. Actual starters. Last 28 excluded.

```text
       val_10  val_14  val_18  validation  seed_sd  exact_rate  train_18  inputs  parameters  loss_gap  changed  gained  lost    net
model
Grid    2.250   2.000   2.000       2.083      NaN       0.167     2.167     NaN         NaN       NaN      NaN     NaN   NaN    NaN
037     2.000   2.000   2.000       2.000    0.000       0.167     2.167  10.000     897.000     0.250    4.600   2.400 3.400 -1.000
038     1.950   1.950   2.000       1.967    0.075       0.150     2.167  10.000     897.000     0.226    5.200   2.800 4.200 -1.400
039     1.950   1.950   2.100       2.000    0.102       0.183     2.200  12.000     961.000     0.217    6.800   3.800 4.800 -1.000
040     1.450   1.850   2.000       1.767    0.070       0.033     2.100  18.000    1153.000     0.105    7.800   3.600 7.400 -3.800
041     1.500   1.900   2.150       1.850    0.070       0.083     2.133  20.000    1217.000     0.075    8.800   5.000 7.800 -2.800
```

## Tests 042–046 · Race architectures

042 individual 16/16 control, 043 Deep Sets with masked mean and nonlinear head, 044/045 residual attention with 1/4 heads, 046 one Transformer block with four heads and 32 feed-forward units. Weighted BCE with training negatives per positive. Features 039 on actual starters, training-only mean imputation and scaling, flags unchanged. Width 16, ReLU, dropout 0.30, Adam 0.001, four whole races per batch, 40 fixed epochs, seeds 42–46. Mean loss by race. Validate on four races after 10/14/18, exclude races 23–50. Hits out of three, exact unordered rate, seed SD of 12-race means, validation minus training loss. Changed trios and individual hits gained/lost versus grid per 12 races, averaged over seeds. Select by mean hits, then windows beating grid, then fewer parameters. Reused validation races. Selected 043.

```text
       val_10  val_14  val_18  validation  seed_sd  exact_rate  train_18  inputs  parameters  loss_gap  changed  gained  lost    net
model
Grid    2.250   2.000   2.000       2.083      NaN       0.167     2.167     NaN         NaN       NaN      NaN     NaN   NaN    NaN
042     1.850   2.000   2.100       1.983    0.070       0.150     2.211  12.000     497.000     0.036    6.800   3.800 5.000 -1.200
043     1.950   2.000   2.100       2.017    0.070       0.200     2.200  12.000     753.000     0.112    7.400   4.000 4.800 -0.800
044     1.900   1.950   2.100       1.983    0.109       0.167     2.189  12.000    1585.000     0.326    6.600   3.600 4.800 -1.200
045     1.900   1.950   2.100       1.983    0.091       0.167     2.211  12.000    1585.000     0.611    7.200   4.000 5.200 -1.200
046     1.800   2.000   2.000       1.933    0.070       0.083     2.233  12.000    2721.000     0.122    7.400   3.200 5.000 -1.800
```

## Tests 047–050 · Deep Sets objectives

Repeat 043 weighted BCE, 047 unweighted BCE, 048 pairwise logistic, 049 listwise cross-entropy with uniform podium mass, 050 equal parts 047 and 048. Loss gaps have different scales. Features 039 on actual starters, training-only mean imputation and scaling, flags unchanged. Width 16, ReLU, dropout 0.30, Adam 0.001, four whole races per batch, 40 fixed epochs, seeds 42–46. Mean loss by race. Validate on four races after 10/14/18, exclude races 23–50. Hits out of three, exact unordered rate, seed SD of 12-race means, validation minus training loss. Changed trios and individual hits gained/lost versus grid per 12 races, averaged over seeds. Select by mean hits, then windows beating grid, then fewer parameters. Reused validation races. Selected 048.

```text
       val_10  val_14  val_18  validation  seed_sd  exact_rate  train_18  inputs  parameters  loss_gap  changed  gained  lost    net
model
Grid    2.250   2.000   2.000       2.083      NaN       0.167     2.167     NaN         NaN       NaN      NaN     NaN   NaN    NaN
043     1.950   2.000   2.100       2.017    0.070       0.200     2.200  12.000     753.000     0.112    7.400   4.000 4.800 -0.800
047     1.850   1.950   2.100       1.967    0.095       0.167     2.133  12.000     753.000     0.028    6.800   3.200 4.600 -1.400
048     1.950   2.000   2.150       2.033    0.046       0.217     2.189  12.000     753.000     0.042    7.600   4.200 4.800 -0.600
049     1.950   2.000   2.100       2.017    0.070       0.183     2.200  12.000     753.000     0.150    6.800   3.600 4.400 -0.800
050     1.950   2.000   2.050       2.000    0.059       0.183     2.167  12.000     753.000     0.037    7.200   3.800 4.800 -1.000
```

## Test 051 · Training history

Frozen 048, features 039, Deep Sets 16/16, pairwise logistic loss by race. Last 6/9/12/15/18 races through race 18. Refit imputation and scaling within each subset. Adam 0.001, dropout 0.30, batches of four races, 40 epochs, seeds 42–46. Hits and seed SD on races 19–22, net hits versus grid over four races. Actual starters. Older seasons, circuit mix and optimizer step counts also vary. No epoch or subset selection.

```text
       starts  positives  grid  train  validation  seed_sd  loss_gap    net
races
6         119         18 2.000  1.800       1.850    0.224     0.002 -0.600
9         179         27 2.000  2.089       2.050    0.112    -0.001  0.200
12        239         36 2.000  2.217       2.050    0.112    -0.001  0.200
15        298         45 2.000  2.173       2.100    0.137    -0.017  0.400
18        358         54 2.000  2.189       2.150    0.137    -0.018  0.600
```

## Phase 3 · Frozen comparison

048 uses 039 features and Deep Sets 16/16 with pairwise logistic loss, four races per batch, 40 fixed epochs. Repeat 026 with training-only 80% profile PCA and 32/16 MLP, batch 32, minimum weighted validation loss over 100 epochs. Both use training-only preprocessing, Adam 0.001, dropout 0.30 and seeds 42–46. Validation on four races after 10/14/18. Retrospective races 23–50 use models trained on 1–18. Mean hits, SD across seed means, exact unordered rate, changed trios and individual gains/losses per split averaged over seeds. Actual starters, reused races and different training schedules limit interpretation.

```text
                     hits  seed_sd  exact_rate  changed  gained  lost    net
              model
validation_12 026   1.950    0.126       0.133    8.800   4.600 6.200 -1.600
              048   2.033    0.046       0.217    7.600   4.200 4.800 -0.600
              Grid  2.083      NaN       0.167      NaN     NaN   NaN    NaN
retro_28      026   2.043    0.077       0.257   13.200   6.000 7.800 -1.800
              048   2.107    0.044       0.250   11.400   5.800 5.800  0.000
              Grid  2.107      NaN       0.286      NaN     NaN   NaN    NaN
```

## Test 052 · Expanded training history

Frozen 048 with features 039, Deep Sets 16/16, pairwise logistic loss, Adam 0.001, dropout 0.30, four races per batch, 40 fixed epochs and seeds 42–46. Train on the last 20/25/30/35/40/60 races through race 60. Fit means and scales on each training subset. Evaluate on the same ten previously examined races 61–70. Mean hits out of three, exact unordered rate, seed SD, validation minus training loss and changes against grid averaged over seeds. Season mix and optimizer steps also vary.

```text
       starts  positives  grid  train  validation  seed_sd  exact_rate  loss_gap  changed  gained  lost    net
races
20        394         60 2.200  2.110       2.100    0.071       0.220     0.141    6.000   2.200 3.200 -1.000
25        494         75 2.200  2.136       2.100    0.071       0.220     0.156    5.800   2.200 3.200 -1.000
30        593         90 2.200  2.120       2.120    0.045       0.220     0.120    4.600   2.200 3.000 -0.800
35        693        105 2.200  2.137       2.100    0.000       0.200     0.129    4.800   2.000 3.000 -1.000
40        792        120 2.200  2.170       2.100    0.000       0.200     0.109    4.800   2.000 3.000 -1.000
60       1188        180 2.200  2.050       2.120    0.045       0.220     0.099    4.600   2.000 2.800 -0.800
```

## Tests 053–055 · Historical grid pretraining

Repeat 048 with 039 inputs. 053 pretrains on 2022 grids, 054 removes braking and acceleration from 048, 055 pretrains with the same reduced inputs at fine-tuning. Shared Deep Sets encoder, equal pairwise podium and binary DNF losses during pretraining, pairwise loss thereafter. Adam 0.001, dropout 0.30, batches of four races, 40 epochs per stage, seeds 42–46. Scale on each training set only. Train on the first 10/14/18 original races and evaluate on the next four. Reused validation races. Changes against grid over 12 races per seed.

```text
       val_10  val_14  val_18  validation  seed_sd  exact_rate  train_18  inputs  parameters  loss_gap  changed  gained  lost    net
model
Grid    2.250   2.000   2.000       2.083      NaN       0.167     2.167     NaN         NaN       NaN      NaN     NaN   NaN    NaN
048     1.950   2.000   2.150       2.033    0.046       0.217     2.189  12.000     753.000     0.042    7.600   4.200 4.800 -0.600
053     2.250   2.000   2.000       2.083    0.000       0.167     2.156  12.000     753.000     0.044    0.200   0.200 0.200  0.000
054     1.950   1.800   2.000       1.917    0.118       0.133     2.144  10.000     721.000     0.055    6.400   3.600 5.600 -2.000
055     2.250   2.000   2.000       2.083    0.000       0.167     2.167  10.000     721.000     0.041    0.000   0.000 0.000  0.000
```
