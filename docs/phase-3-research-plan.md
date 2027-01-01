# Phase 3 · Competitive learning and the final podium model

**Status — planned, starting with test 037.** Can a network that compares drivers within a Grand Prix pick more podium finishers than the first three starters on the grid?

We want exactly three distinct drivers per race. Their finishing order does not matter. If the grid picks A, B and C, the model picks A, B and D, and A, D and E finish on the podium, the grid scores one hit and the model scores two. The change earns **2 − 1 = +1 hit**. A change that costs one correct pick cancels that gain.

In [Phase 2](conclusions-and-observations/phase-2-logbook.md), the grid found 25 of 36 podium finishers across 12 validation races. The best MLP, test 026 with PCA retaining 80% of profile variance, averaged 23.4 correct picks over five seeds. Its 1.950 hits per race trailed the grid's 2.083. We will compare each new model with the grid **on the same races**.

## From individual starters to a race

Keep one row per starter keyed by `(meeting_key, driver_id)`. Group rows by Grand Prix before batching. For example, with 30 features per driver and a maximum of 20 starters, a batch of four races has the following shapes.

| Item | Shape | Meaning |
|---|---|---|
| Inputs | 4 × 20 × 30 | Pre-race features for each driver |
| Starter mask | 4 × 20 | Valid rows in each field |
| Targets | 4 × 20 | One for each official P1–P3 finisher, zero for every other starter |
| Scores | 4 × 20 | One ranking score per driver |

A race with 19 starters has one padded row. Exclude padding from pooling, attention, losses and top-three selection. A starter with missing Q1 telemetry remains eligible and receives missingness flags. Shuffle driver rows in a check with dropout disabled. Scores must follow the drivers, and the selected trio must stay the same. Use published grid order for ties.

## Stage 1 · Driver features [037–041]

Start with an individual MLP and keep its hidden layers, training procedure and scoring fixed. Measure each addition against 037 before combining features.

| Test | Proposed change | Question |
|---|---|---|
| 037 | Build a compact baseline from grid and qualifying positions, penalties, Q1 gaps to the leader and third-fastest starter, teammate gap and missingness flags. | How much can a small pre-race feature set explain? |
| 038 | Express continuous pace features relative to the current qualifying field. | Does the driver's position within the field transfer across circuits? |
| 039 | Add braking and acceleration summaries from the official best Q1 lap. | Do these summaries improve the three selections? |
| 040 | Add driver and team form over earlier races, including finishes, podiums and retirements. | Does recent history help beyond current qualifying pace? |
| 041 | Combine the proposed feature blocks and compare with each block alone. | Do they add complementary information? |

Record units, history lengths and missing-value rules before running each variant. Compute field comparisons only from information available before the race. Update form after recording that race's inputs. Keep driver and event identifiers out of the network.

## Stage 2 · Models that compare starters [042–046]

Use one fixed feature set from stage 1. Start with small PyTorch networks because each training window contains few distinct races. Record parameter counts and keep the training budget comparable. Treat grid position as a driver feature. Do not encode the arbitrary row order.

| Test | Architecture | What a driver's score can use |
|---|---|---|
| 042 | Individual MLP control | Only that driver's feature vector, scored independently in a race batch |
| 043 | Deep Sets | A shared driver encoding and a masked mean of the field's encodings |
| 044 | Single-head self-attention | A learned comparison with the other starters |
| 045 | Multi-head self-attention | Several comparisons at the same total embedding width |
| 046 | Small Transformer encoder | Attention, a feed-forward layer, residual connections and normalization |

Compare each model with 042 and the grid. A gain over 042 alone still leaves the grid comparison open.

## Stage 3 · Training objectives [047–051]

Hold the features and architecture fixed. Average losses by race so a larger field does not automatically receive more weight. Every objective produces scores for the same top-three decision.

| Test | Objective | Proposed comparison |
|---|---|---|
| 047 | Binary cross-entropy | Score podium membership for each starter. |
| 048 | Weighted binary cross-entropy | Estimate class weights from training starters only. |
| 049 | Pairwise ranking | Reward a higher score for each podium finisher than for each non-podium starter in the same race. |
| 050 | Listwise ranking | Compare the masked softmax over starters with a target assigning one third to each podium finisher. |
| 051 | Combined loss | Combine membership and ranking losses with a mixing weight fixed before evaluation. |

For example, 19 starters give 3 × 16 = 48 podium versus non-podium pairs. Average those comparisons within the race. Compare models by podium hits because the loss scales differ across objectives.

## Stage 4 · How much training history helps? [052–056]

Freeze features, architecture and loss. Build a learning curve on common evaluation races. A proposed first comparison uses **6, 9, 12, 15 and 18** training races, all ending at race 18, with races 19–22 for validation. For example, the six-race subset uses races 13–18. Refit preprocessing on each subset. Keep pre-race history features consistent for shared starters.

This design holds evaluation difficulty fixed. Adding older races also changes the mix of circuits and seasons. Report the number of starts, positive labels and distinct races at each point. Four validation races give limited precision.

If the curve shows sustained improvements with more training races, consider expanding the archive. Assess the value of practice sessions FP1–FP3 separately so changes in data volume and feature content can be distinguished.

The ranges above are planning numbers. Assign a test number only to a new hypothesis or model variant. Repeating a control or varying seeds, folds or training windows does not create another numbered test. Record the learning curve as one study if only the amount of history changes.

## Stage 5 · Evaluation and final model

1. **Keep the sample fixed initially.** Use the [existing local inputs](../README.md#local-inputs) for 50 Grands Prix. Check unique starters, official podium labels, pre-race availability and missing profiles. Actual starters can reflect late withdrawals.
2. **Preserve chronology.** For stages 1–3, train on races 1–10, 1–14 and 1–18. Validate on 11–14, 15–18 and 19–22 respectively. Fit imputation, scaling and any PCA only on each training set. Keep complete events together.
3. **Compare paired predictions.** Use seeds 42–46. Record the epoch selection rule and training settings before each comparison. Report mean hits out of three, exact unordered trios, changes to the grid trio, hits gained and lost, each validation window and variability across seeds. Inspect races where a single change drives the result.
4. **Choose the final model.** Favor higher mean validation hits with consistent gains across windows. Prefer the simpler model when tied. Freeze the features, architecture, loss and training schedule before examining the final comparison. Report the grid as the stronger choice if it still leads.
5. **Separate retrospective and independent evidence.** Races 23–50 have already been examined. Report them separately as retrospective. A future independent assessment requires previously unseen races and a frozen prediction procedure. Expanding the archive or adding practice sessions would be a separate decision.

The final report will compare the selected model, the grid and the Phase 2 reference on common races. It will document overfitting, errors by race, limitations and whether the model corrected more grid picks than it lost.

## Records

Append completed runs to the [experiment log](experiments.md). Produce a comparison notebook after each five completed tests, continuing from the [Phase 2 findings](conclusions-and-observations/README.md). Keep local data, predictions, weights and plot outputs out of Git.
