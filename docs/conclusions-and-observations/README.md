# Phase 2 findings · Predicting the Formula 1 podium

[All phases](overall.md) · [Phase 1](phase-1-logbook.md) · [Phase 2](phase-2-logbook.md) · [Phase 3](phase-3-logbook.md) · [Metric definitions](../metrics.md)

**The starting grid remained the strongest predictor.** Picking the first three starters found 25 of the 36 podium finishers across 12 validation races. The best neural network, test 026, averaged 23.4 correct picks over those races across five seeds. That left a shortfall of 1.6 picks.

| Selection method | Mean hits out of three per validation race |
|---|---:|
| First three starters | **2.083** |
| 026 · Context and PCA retaining 80% of profile variance | 1.950 |
| 021 · Context alone, wider first layer | 1.900 |
| 020 · Context and the full 100-point profile | 1.617 |
| 036 · Same inputs as 020, 199,906 parameters | 1.567 |

## What changed the result?

- **Compressing the lap helped.** Test 026 gained four correct picks over 020 across the 12 races, averaged over seeds. It also beat a random projection of the same width in two windows and tied in the third. At 95% retained variance, PCA and its random control tied overall.
- **More detail made fitting the training races easier.** With about 12,100 parameters in each model, 25 points beat 100 points in all three validation windows. The first hidden layer also changed width, so the comparison cannot isolate lap detail completely.
- **A larger network did little for the podium ranking.** With the same 618 inputs, the smallest and largest networks averaged 1.567 validation hits each. The largest picked 2.944 of three on its 18 training races.
- **Circuit layout left a strong signature.** Across seasons, profiles from different drivers on the same circuit were about 59% closer on average than pairs sharing neither driver nor circuit. That difference fell to about 20% in the second hidden layer. Team, car and form can also shape these similarities.

## What remains open?

The validation races also determined when to stop training. The last 28 races had already been examined. These comparisons cannot establish performance on an unseen season or tell us how much additional training data would help.

The next question is whether comparing all starters within a race can correct more grid selections than it spoils. Keep the same three-driver objective and count both gains and losses against the grid.

[Detailed logbook for tests 016–036](phase-2-logbook.md) · [Research plan](../ailab_research_plan.md) · [Experiment log](../experiments.md)
