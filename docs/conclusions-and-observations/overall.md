# What did the 55 tests establish?

[Initial models](phase-1-logbook.md) · [MLPs and PCA](phase-2-logbook.md) · [Race-level extensions](phase-3-logbook.md) · [Metric definitions](../metrics.md) · [Original log](../experiments.md)

**For these races, picking the first three starters remains the most defensible default.** PCA improved some MLP comparisons. Its benefit depended on the input representation, the amount of retained variance and the evaluation measure.

## How the question evolved

1. **Compare the same lap with and without PCA.** In the preliminary ordered task, the compressed model improved driver hits by 0.329 per race on the original 28-race test period. Exact-order accuracy fell. After switching to binary membership, 004 improved retrospective hits by 0.050 over 003 and lost 0.100 on the four validation races.
2. **Explain the training advantage of detailed profiles.** Holding 18 context features fixed, 020 fitted 2.911 of three training picks and averaged 1.617 on validation. Test 026 retained 80% of training profile variance and scored 2.356 and 1.950 respectively. The gain over 020 appeared in all three validation windows. The grid still led by 1.6 correct picks over 12 races on average.
3. **Test alternatives to compression.** Coarser sampling helped even at similar parameter counts. The networks with 4,970 and 199,906 parameters tied at 1.567 validation hits. Same-circuit laps were closer in input space. These comparisons cannot isolate whether a model learned circuit, team, car or driver effects.
4. **Compare starters jointly.** The selected Deep Sets model 048 averaged 2.033 against 2.083 for the grid on validation. It selected all three correctly more often there, 21.7% against 16.7%. On the 28 retrospective races both averaged 2.107 hits, while the grid led on exact trios. The architecture, inputs, objective and epoch rule all changed from 026.
5. **Vary history.** The short history curve improved on four races. The expanded comparison stayed between 2.100 and 2.120 on ten different races, below 2.200 for the grid. Both pretrained variants matched grid hits on the reused validation races. Test 055 made identical selections in all 60 race-seed combinations.

## Boundaries of the evidence

The primary sample has 991 starter rows but only 50 events. Starters in one field compete for the same three positions. Dates determine splits. Learned preprocessing uses training events only, and prior form advances as previous results become available. Actual starters include the effects of late withdrawals, so the roster may differ from the one known at grid publication.

The same validation races guided several decisions. A single extra hit for 007 came from one race. Repeating seeds does not provide more races. The final 28 races, including the ten used in 052, were examined earlier. Performance on an unseen season and the effect of additional data in isolation remain unknown.

[Detailed Phase 2 conclusion](README.md) · [Detailed Phase 3 conclusion](phase-3.md) · [Reproduction guide](../reproduction.md)
