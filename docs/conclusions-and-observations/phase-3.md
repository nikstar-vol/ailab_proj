# Phase 3 conclusion · Race-level podium prediction

[All phases](overall.md) · [Phase 1](phase-1-logbook.md) · [Phase 2](phase-2-logbook.md) · [Phase 3](phase-3-logbook.md) · [Metric definitions](../metrics.md)

**The first three starters remain the preferred rule for maximizing correct podium picks.** The selected Deep Sets model (048) improved on the Phase 2 MLP, but the grid averaged more hits on validation. The model tied the grid on previously examined races.

## Main study · Tests 037–051

A hit is one correctly selected podium driver. An exact trio requires all three. For example, if the podium is A, C and D, selecting A, B and C scores two hits and misses the exact trio. Both metrics ignore finishing order.

| Method | Validation hits per race (12) | Validation exact trios | Retrospective hits per race (28) | Retrospective exact trios |
|---|---:|---:|---:|---:|
| First three starters on the grid | **2.083** | 16.7% | **2.107** | **28.6%** |
| 026 · Phase 2 MLP with 80% PCA | 1.950 | 13.3% | 2.043 | 25.7% |
| 048 · Deep Sets with pairwise ranking | 2.033 | **21.7%** | **2.107** | 25.0% |

Validation used four races after each of the first 10, 14 and 18 training races. The retrospective comparison used races 23–50 and models trained on races 1–18. Preprocessing was fitted on training races only. Each network result averages five seeds.

### Frozen comparison against the grid

Count [individual correct drivers exchanged](../metrics.md#one-race-two-ways-to-count-a-change) over each period, then average the totals across seeds. For 048 the retrospective tie conceals changes in both directions.

| Model and period | Correct drivers gained | Correct drivers lost | Net hits |
|---|---:|---:|---:|
| 026 · Validation, 12 races | 4.6 | 6.2 | −1.6 |
| 048 · Validation, 12 races | 4.2 | 4.8 | −0.6 |
| 048 · Retrospective, 28 races | 5.8 | 5.8 | 0.0 |

### How the model was selected

- **Features (037–041).** Adding field-relative braking and acceleration summaries to grid and Q1 context (039) tied the compact control (037) at 2.000 validation hits per race. Of the two tied models, 039 alone beat the grid in a window and advanced. Relative Q1 gaps, recent driver and team form, and the combined feature set all scored lower overall.
- **Architecture (042–046).** Deep Sets (043) combines each driver's encoding with the mean encoding of the starters in that race. With 753 parameters, it led the architecture comparison at 2.017 validation hits per race. The individual and attention models scored 1.983 and the Transformer scored 1.933.
- **Objective (047–050).** Pairwise ranking (048) scored 2.033 validation hits per race. Its higher validation exact-trio rate answers a separate question from mean hits.
- **Training history (051).** On the same four validation races (19–22), training on 6, 9, 12, 15 and 18 races yielded 1.850, 2.050, 2.050, 2.100 and 2.150 hits per race. With 18 races the model averaged 2.189 training hits. Adding older races also changed the season and circuit mix and the number of optimizer steps.

## Follow-up studies · Tests 052–055

**052 · Expanded history.** On a separate 70-race snapshot, the frozen 048 configuration scored 2.100–2.120 hits per race across training histories of 20–60 races. On the same ten previously examined races, 60 training races gave 2.120 and the grid gave 2.200. The curve was nearly flat across the tested histories.

**053–055 · Historical grid pretraining.** Tests 053 and 055 pretrained on starting positions from 22 races in 2022 with podium and retirement targets. Both scored 2.083 hits per race and 16.7% exact trios on the reused 12 validation races. Test 055 reproduced all 60 grid trios across races and seeds. Test 053 changed one trio and preserved its hit count. Without pretraining, adding both Q1 summaries raised the mean from 1.917 (054) to 2.033 (048). After pretraining, the mean was the same with or without those summaries.

## Limits for the report

The comparison of 048 and 026 combines changes in architecture, inputs, loss and training schedule. Test 048 trained for 40 fixed epochs, while 026 retained its validation-based epoch selection. The same 12 validation races guided the choice of features, architecture and objective. Five seeds measure training variability on those races. The other evaluation races had already been examined, and every comparison used the actual starter list, which can differ from the published grid roster. An independent assessment requires unseen races and a frozen prediction procedure with a defined pre-race cutoff.

[Research plan, detailed results and commands](../phase-3-research-plan.md) · [Experiment log](../experiments.md) · [Notebook for tests 051–055](../../ai/neural_network/experiments/tests_051_055.ipynb)
