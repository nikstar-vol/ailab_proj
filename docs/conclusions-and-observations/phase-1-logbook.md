# Phase 1 · From lap profiles to compact features

**Logbooks** · **[Phase 1 (001–015)](phase-1-logbook.md)** · [Phase 2 (016–036)](phase-2-logbook.md) · [Phase 3 (037–055)](phase-3-logbook.md)

[Technical log](../experiments.md) · [Early measurements](../session.md#full-profiles-and-pca) · [Archived figures](../../results/README.md)

The initial aim was to compare the results of a multilayer perceptron (MLP) with and without principal component analysis (PCA) on qualifying telemetry. The [original proposal](../history/mlp-pca-proposal.md) already raised the possibility of overfitting. Explaining that behavior became the primary research question only after the first comparisons.

## Before test 001

The chronology below uses dated Git snapshots and the local CSV archives. Commit dates show when material entered Git. Some runs occurred earlier. These preliminary comparisons have no test numbers.

| Date | What changed | Evidence |
|---|---|---|
| Early design | Monza examples showed how a lap could become a driver record. The proposed 200-point grid and season split were provisional. | [Driver card](../history/driver-card.md) and original proposal |
| 26 December 2026 | Three Abu Dhabi races provided 60 starts and 59 usable best Q1 laps. One driver had no official time. | `ae67377` |
| 27 December | The sample grew to six races, then nine. Handling withdrawals and missing times mattered when aligning starters and targets. | `42ff826`, `3f9abe9` |
| 29 December | On 28 races and 556 starts, exploratory PCA used six lap summaries. The first two axes explained 76.5% of training variance. Podium groups overlapped. | `a109263` and [exploration](../../ai/preprocessing/notebooks/01_q1_exploration.ipynb) |
| 30 December | The 50-race sample contained 991 starts and 974 usable profiles. Notebook 02 prepared inputs. Notebook 03 checked an untrained network. | `db6294e` |
| 31 December | Local archives record the ordered comparison, regularization checks, a 100-epoch diagnostic, binary models and the wider Form model, in that order. | [Session notes](../session.md) and the first two timestamped log entries |
| 1 January 2027 | The first 15 numbered tests entered Git together, followed by saved comparisons. The subsequent resolution study opened Phase 2. | `4cc2a70`, `0057851`, `c8a6636` |

The exact execution times for 006–015 are undocumented. The motivations below reconstruct the progression from the comparisons and recorded choices.

### First comparison · Predict P1, P2 and P3

One lap gave 100 distances × 6 channels = 600 values. Seven context and flag inputs brought the total to 607. PCA retained 95.03% of training profile variance in 65 components, giving 72 inputs. Both MLPs used 128 and 64 hidden units, ReLU, 30% dropout, Adam at 0.001, batches of 32, weighted cross-entropy and seeds 42–46. Training used 18 races. Four selected the epoch with early stopping.

| Method | Correct drivers out of three, last 28 races | Winner | Exact order |
|---|---:|---:|---:|
| Starting grid | 2.107 | 64.29% | 14.29% |
| Full profile | 1.250 | 17.86% | 1.43% |
| PCA | 1.579 | 22.86% | 0.71% |

PCA gained 0.329 correct drivers per race but reduced the exact-order rate. The selected validation minus training loss gap rose from 0.196 to 0.452. A single answer to “did PCA help?” would hide the disagreement between metrics.

### Regularization and the learning curve

The next check used three validation windows after 10, 14 and 18 races. The grid and a model using grid and qualifying positions both reached 2.083 hits. The original PCA network reached 1.333. A smaller 32/16 network reached 0.983, as did both AdamW variants with weight decay 0.001 and 0.01. A smaller loss gap accompanied weaker predictions.

In the [100-epoch diagnostic](../../results/figures/q1_profiles.png) for PCA seed 42, training loss fell from 1.144 at epoch 10 to 0.005 at epoch 100. Validation loss rose from 1.386 to 5.000. This was one trajectory. The numbered tests then simplified the task to podium membership.

## 001–005 · Which inputs and capacity help?

[Notebook](../../ai/neural_network/experiments/tests_001_005.ipynb) · [Loss curves](../../results/figures/tests_001_004_loss.png)

Rank the three highest positive-class scores per race. Keep the 18/4/28 split, five seeds, Adam, batches and dropout. Use a class-balanced two-output MLP, run all 100 epochs and restore the lowest validation loss. The 28 races had already been examined in the ordered comparison.

| Test | Change | Inputs | Train | Validation, 4 | Retrospective, 28 |
|---|---|---:|---:|---:|---:|
| Grid | First three starters | 1 | 2.167 | 2.000 | 2.107 |
| 001 | Grid and qualifying positions | 2 | 2.167 | 2.000 | 2.107 |
| 002 | Add Q1 comparisons, penalties, flags and recent form | 14 | 2.300 | 2.000 | 2.021 |
| 003 | Add context, six lap channels and 100 relative speeds | 718 | 2.956 | 1.900 | 1.693 |
| 004 | Compress 700 profile values to 94 components at 95% | 112 | 2.833 | 1.800 | 1.743 |
| 005 | Widen 002 from 32/16 to 128/64/32 | 14 | 2.344 | 2.050 | 2.043 |

The full profile fitted almost every training podium. PCA raised retrospective hits by 0.050 but lowered validation hits by 0.100. In 005, parameter count rose from 1,042 to 12,322 and the median selected epoch fell from 48 to 19. At epoch 100, validation loss rose to 0.583 versus 0.241 for 002. The small hit difference across four validation races left the value of extra capacity uncertain.

## 006–010 · Can a small addition correct the grid?

[Notebook](../../ai/neural_network/experiments/tests_006_010.ipynb) · [Window comparison](../../results/figures/tests_006_010_windows.png)

Each model started from grid position and used the same 32/16 training procedure. The three four-race windows also selected epochs. For 010, rank blocks by windows beating the grid, then mean hits, then test number. This selected 009 and 008 even though neither beat the grid overall.

| Test | Added information | Validation, 12 | Retrospective, 28 | Net hits across 28 |
|---|---|---:|---:|---:|
| Grid and grid-only MLP | None | 2.083 | 2.107 | 0.0 |
| 006 | Gap to fastest Q1 time (%) | 2.000 | 2.107 | 0.0 |
| 007 | Teammate gap (s) | 1.933 | 2.143 | +1.0 |
| 008 | Previous five team finishes | 2.083 | 2.093 | −0.4 |
| 009 | Relative braking and acceleration | 2.083 | 2.043 | −1.8 |
| 010 | 009 and 008 | 1.983 | 1.964 | −4.0 |

All five seeds of 007 added Russell at Las Vegas 2025. That one race explains the entire extra hit, 60 against 59 out of 84. The weakest validation mean in this group produced the strongest retrospective mean. The teammate comparison became a separate question.

## 011–015 · Which teammate finishes ahead?

[Notebook](../../ai/neural_network/experiments/tests_011_015.ipynb) · [Changed calls and probability errors](../../results/figures/tests_011_015_teammates.png)

A single sigmoid unit estimated whether the front starter would beat the other driver on the team. Each fit began at zero and used full-batch LBFGS for up to 50 steps with mean binary cross-entropy plus 0.01 times the sum of squared weights. Training expanded every four races after the first ten. Each window fitted its own scaling.

| Test | Inputs | Early pairs, 117 | Later pairs, 268 | Later correct pair calls gained / lost | Later Brier |
|---|---|---:|---:|---:|---:|
| Grid | Front starter | 79 | 190 | 0 / 0 | — |
| 011 | Log of one plus grid gap | 79 | 190 | 0 / 0 | 0.1920 |
| 012 | 011 and relative Q1 advantage | 79 | 190 | 3 / 3 | 0.1926 |
| 013 | 011 and prior teammate win rates | 81 | 191 | 5 / 4 | 0.1891 |
| 014 | 011 and both additions | 81 | 187 | 3 / 6 | 0.1899 |
| 015 | 011 and prior front-start rates | 81 | 191 | 9 / 8 | 0.1838 |

Both 013 and 015 gained one correct pair. The lower Brier score for 015 indicates smaller probability errors on these pairs. The design followed inspection of 011–014. A classified driver beat an unclassified teammate. Pairs with neither ranked were omitted. These scores address a different outcome from podium hits.

## Why 016 came next

The strongest training fit in 003 coincided with poor later performance. The earlier comparisons changed context, profile width or capacity together. [Phase 2](phase-2-logbook.md) returned to the podium task and fixed 18 context inputs. Test 016 established that reference before 017–020 added six channels at increasing resolutions. This gave the study a direct way to examine the cost of more detail.

**Logbooks** · **[Phase 1 (001–015)](phase-1-logbook.md)** · [Phase 2 (016–036)](phase-2-logbook.md) · [Phase 3 (037–055)](phase-3-logbook.md)
