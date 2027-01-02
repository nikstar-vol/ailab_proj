# How to read the scores

[Final findings](conclusions-and-observations/overall.md) · [Technical log](experiments.md) · [Scoring code](../ai/neural_network/evaluation.py)

## One race, two ways to count a change

Suppose A, B and D finish on the podium. The grid selects A, B and C. The model selects A, C and D. Both earn two hits. The selected trio changed once.

| Convention | Gained | Lost | Net |
|---|---:|---:|---:|
| Phase 2, change in total hits per race | 0 | 0 | 0 |
| Phase 3, individual correct drivers exchanged | 1 (D) | 1 (B) | 0 |

In Phase 2, compute the model's hit count minus the reference count for each race. Sum the positive differences and the magnitudes of the negative differences separately. In Phase 3, count correct drivers present only in the model selection and correct drivers present only in the reference selection. An exchange can increase both totals. Reordering the same trio never counts as a change.

For each seed, sum over the split before averaging across seeds. Both methods give the same **net** for identical selections. Compare gained and lost separately only within one convention.

| Test 026 against the grid, 12 validation races | Changed trios | Gained | Lost | Net hits |
|---|---:|---:|---:|---:|
| [Phase 2](conclusions-and-observations/phase-2-logbook.md) · hit differences per race | 8.8 | 1.4 | 3.0 | −1.6 |
| [Phase 3 frozen comparison](conclusions-and-observations/phase-3.md#frozen-comparison-against-the-grid) · individual correct drivers | 8.8 | 4.6 | 6.2 | −1.6 |

The model averaged 23.4 hits against 25 grid hits over these races. The difference is 23.4 − 25 = −1.6. The [036–040 notebook](../ai/neural_network/experiments/tests_036_040.ipynb) applies the Phase 3 convention even to its 036 reference.

## Different prediction tasks

- **Preliminary ordered comparison.** Four logits represent outside the podium and P1–P3. Choose three distinct drivers maximizing the sum of position logits relative to class 0. Winner accuracy uses P1. Exact order requires all three positions. Hits count correct drivers in any order. The teaching classifier in notebook 03 instead ranks summed podium probabilities.
- **001–010 and the later podium studies.** Rank drivers within each race. Use the first three actual starters in grid order as the baseline. Earlier variants rely on the inventory's grid order for ties. The race models sort by grid explicitly. Class-weighted scores serve as rankings. Exact trio rate is the fraction of races with three hits, regardless of order.
- **006–010.** Better and worse count races with a positive or negative hit difference. A race can move by more than one hit. Net hits retain that magnitude.
- **011–015.** A call concerns one eligible teammate pair. Gains correct a front-starter error and losses reverse a correct call. Brier score is mean squared probability error. The grid rule supplies only a choice.
- **034–035.** These are descriptive ratios of distances between lap representations. They have no podium hit rate.

## Splits and uncertainty

Training hits describe fit. The first numbered group used four validation races. Subsequent main comparisons used three disjoint four-race validation windows following expanding training histories.

| Study | Code or historical label | Interpretation |
|---|---|---|
| Main sample, races 23–50 | `test`, `retro_28`, formerly “held out” | 28 retrospective races already examined in earlier comparisons |
| 051, races 19–22 | `validation` | Four validation races in the main sample |
| 052, races 61–70 of the expanded sample | `validation` internally, `retro_10` in the CLI summary | Ten retrospective races also included in the main sample's last 28 |

Seed SD is the sample standard deviation of the seed means on common races. The loss gap is validation loss minus training loss. Its scale depends on the objective. A smaller gap may reflect poorer training fit. Scores in the narrative use the precision of the source tables, so subtracting rounded means may differ slightly from reported differences.
