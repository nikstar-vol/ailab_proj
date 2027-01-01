# Experiment log

Entries follow execution order. Each binary model ranks drivers within a race by podium score. A hit is one correctly selected driver, regardless of position. The grid reference takes the first three starters. Each model uses the same races for every seed.

## 2026-12-31_09-30-48 · Binary Q1 podium

Run `python ai/neural_network/тесты/podium_experiments.py` from the project root.
Outputs in `ai/neural_network/тесты/podium/2026-12-31_09-30-48/` include curves, per-race picks and PCA variance.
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

Run `python ai/neural_network/ии/podium_architecture.py` on the 14 Form features.
Races in chronological order: 18 training, 4 validation, 28 test.
Seeds 42–46, Adam 0.001, dropout 0.3, batch 32, minimum weighted validation loss over 100 epochs.
Actual starters and previously examined test races. Hits ignore order.
Curves, predictions and loss plot in `ai/neural_network/тесты/architecture/2026-12-31_09-40-07/`.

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
