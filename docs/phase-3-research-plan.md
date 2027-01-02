# Phase 3 · Competitive learning and the final podium model

> Historical plan and recorded findings. The study closed after test 055. See the [final synthesis](conclusions-and-observations/overall.md) and [reproduction guide](reproduction.md). Earlier references to test races include previously examined events.

**Logbooks** · [Phase 1 (001–015)](conclusions-and-observations/phase-1-logbook.md) · [Phase 2 (016–036)](conclusions-and-observations/phase-2-logbook.md) · [Phase 3 (037–055)](conclusions-and-observations/phase-3-logbook.md)

**Completed · tests 037–055.** The main comparison covers 037–051. The follow-ups cover longer histories and pretraining. The starting grid remains the preferred rule for maximizing correct podium picks. The selected Deep Sets model improved on the Phase 2 MLP. It trailed the grid on validation and tied it on the previously examined races.

Use the [Phase 3 logbook](conclusions-and-observations/phase-3-logbook.md) for individual results and the [Phase 3 conclusion](conclusions-and-observations/phase-3.md) for the frozen comparison. This plan preserves the rationale and procedures.

## Final comparison

Mean correct picks per race out of three. Each network result averages five seeds. Exact trios ignore order.

| Method | Validation · 12 | Exact trios | Retrospective · 28 | Exact trios |
|---|---:|---:|---:|---:|
| First three starters | **2.083** | 16.7% | **2.107** | **28.6%** |
| 026 · Phase 2 MLP with 80% PCA | 1.950 | 13.3% | 2.043 | 25.7% |
| 048 · Deep Sets with pairwise loss | 2.033 | **21.7%** | **2.107** | 25.0% |

**What changed the result?** In 12 validation races, 048 gained 4.2 correct picks and lost 4.8 against the grid, averaged over seeds. The net differences came from Canada (−0.2), Great Britain (−1.0), Singapore (+0.8) and Mexico (−0.2) in 2024. On the 28 retrospective races, 5.8 gains canceled 5.8 losses. Both models trained on races 1–18 for this comparison. Test 026 retained its original epoch selection on races 19–22. Test 048 used 40 fixed epochs.

**Overfitting and history.** With 18 training races, 048 averaged 2.189 training hits and 2.150 on races 19–22. The first validation window was weaker at 1.950 versus 2.250 for the grid. Across all windows, the mean validation minus training pairwise loss was +0.042. On the same four races 19–22, increasing training history from 6 to 9, 12, 15 and 18 races gave 1.850, 2.050, 2.050, 2.100 and 2.150 hits. This is a reason to investigate more history. Four evaluation races cannot isolate the effect of sample size from the mix of circuits, seasons and optimizer steps.

**Limits.** Features, architecture and objective were chosen on the same 12 validation races. Five seeds measure initialization and training variability on those races. The final 28 had already been examined in Phase 2. All results assume the actual starter list, which can differ from the list at grid publication. Independent assessment still requires new races.

## Expanded training history

Test 052 uses the separate local snapshot in `data/derived/all_70/` with the four [derived tables](../README.md#local-inputs) and its own `events.json`. It covers 70 races from 2023 through 2025, with 1,387 starts, 1,367 official Q1 times and 1,365 usable profiles. The expanded 2023 season has 436 starts and 430 usable profiles. Bottas's British qualifying disqualification excludes his Q1 time. De Vries's Saudi Arabian time remains valid despite a zeroed car feed. The [official grid notes](https://www.formula1.com/en/results/2023/races) supply the 2023 penalties.

The frozen 048 model uses the 12 inputs of 039. The inventory supplies teams and the grid. This comparison needs no additional session streams. Each training subset ends at race 60. Fit preprocessing on that subset and score races 61–70. The grid picked 22 of 30 podium finishers. The model averaged 21.2 with 60 training races, a deficit of 0.8 picks over ten races.

| Training races | Retrospective hits per race (61–70) | Seed SD |
|---:|---:|---:|
| 20 | 2.100 | 0.071 |
| 25 | 2.100 | 0.071 |
| 30 | 2.120 | 0.045 |
| 35 | 2.100 | 0.000 |
| 40 | 2.100 | 0.000 |
| 60 | 2.120 | 0.045 |

The curve is nearly flat on these ten previously examined races. The larger subsets change both the season mix and the number of optimizer steps. The results give limited evidence about performance on new races.

```sh
python ai/neural_network/experiments/podium_experiments.py --expanded-history
```

## Reproduce the study

Run each command from the repository root with the [local inputs](../README.md#local-inputs). The commands append aggregate results to the [experiment log](experiments.md). Each stage uses the selections frozen in the code, so it can run separately.

```sh
python ai/neural_network/experiments/podium_experiments.py --driver-features
python ai/neural_network/experiments/podium_experiments.py --race-models
python ai/neural_network/experiments/podium_experiments.py --race-losses
python ai/neural_network/experiments/podium_experiments.py --race-history
python ai/neural_network/experiments/podium_experiments.py --race-final
```

[Tests 036–040](../ai/neural_network/experiments/tests_036_040.ipynb) · [Tests 041–045](../ai/neural_network/experiments/tests_041_045.ipynb) · [Tests 046–050](../ai/neural_network/experiments/tests_046_050.ipynb)

## Research question

Can a network that compares drivers within a Grand Prix pick more podium finishers than the first three starters on the grid?

We want exactly three distinct drivers per race. Their finishing order does not matter. If the grid picks A, B and C, the model picks A, B and D, and A, D and E finish on the podium, the grid scores one hit and the model scores two. The change earns **2 − 1 = +1 hit**. A change that costs one correct pick cancels that gain.

In [Phase 2](conclusions-and-observations/phase-2-logbook.md), the grid found 25 of 36 podium finishers across 12 validation races. The best MLP, test 026 with PCA retaining 80% of profile variance, averaged 23.4 correct picks over five seeds. Its 1.950 hits per race trailed the grid's 2.083. We compare each new model with the grid **on the same races**.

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

The individual MLP uses 32 and 16 hidden units. Tests 037–046 use weighted binary cross-entropy with the training ratio of negatives to positives as the positive weight. All Phase 3 networks use Adam at 0.001, dropout of 0.30, four races per batch and 40 fixed epochs. Each stage selects by mean validation hits, then number of windows beating the grid, then fewer parameters.

037 and 039 tied at 2.000. Only 039 beat the grid in one window, so its 12 features carried forward. The 038 gaps are percentages of the fastest Q1 lap. The 039 summaries are deviations from the field median. The 040 histories use up to five previous starts per driver and five previous weekends per team. 041 combines 038, 039 summaries and 040 history.

| Test | Proposed change | Question |
|---|---|---|
| 037 | Build a compact baseline from grid and qualifying positions, penalties, Q1 gaps to the leader and third-fastest starter, teammate gap and missingness flags. | How much can a small pre-race feature set explain? |
| 038 | Express continuous pace features relative to the current qualifying field. | Does the driver's position within the field transfer across circuits? |
| 039 | Add braking and acceleration summaries from the official best Q1 lap. | Do these summaries improve the three selections? |
| 040 | Add driver and team form over earlier races, including finishes, podiums and retirements. | Does recent history help beyond current qualifying pace? |
| 041 | Combine the proposed feature blocks and compare with each block alone. | Do they add complementary information? |

Record units, history lengths and missing-value rules before running each variant. Compute field comparisons only from information available before the race. Update form after recording that race's inputs. Keep driver and event identifiers out of the network.

## Stage 2 · Models that compare starters [042–046]

Use features 039 and a common embedding width of 16. Test 042 is a narrower individual control. Test 043 led at 2.017 and supplied the architecture for stage 3. Record parameter counts and keep the training budget comparable. Treat grid position as a driver feature. Do not encode the arbitrary row order.

| Test | Architecture | What a driver's score can use |
|---|---|---|
| 042 | Individual MLP control | Only that driver's feature vector, scored independently in a race batch |
| 043 | Deep Sets | A shared driver encoding and a masked mean of the field's encodings |
| 044 | Single-head self-attention | A learned comparison with the other starters |
| 045 | Multi-head self-attention | Several comparisons at the same total embedding width |
| 046 | Small Transformer encoder | Attention, a feed-forward layer, residual connections and normalization |

Compare each model with 042 and the grid. A gain over 042 alone still leaves the grid comparison open.

## Stage 3 · Training objectives [047–050]

Hold the features and architecture fixed. Average losses by race so a larger field does not automatically receive more weight. Every objective produces scores for the same top-three decision.

| Test | Objective | Proposed comparison |
|---|---|---|
| 047 | Binary cross-entropy | Score podium membership for each starter. |
| 043 repeat | Weighted binary cross-entropy | Estimate class weights from training starters only. |
| 048 | Pairwise ranking | Reward a higher score for each podium finisher than for each non-podium starter in the same race. |
| 049 | Listwise ranking | Compare the masked softmax over starters with a target assigning one third to each podium finisher. |
| 050 | Combined loss | Average unweighted binary cross-entropy and pairwise logistic loss with equal weights. |

For example, 19 starters give 3 × 16 = 48 podium versus non-podium pairs. Average those comparisons within the race. Compare models by podium hits because the loss scales differ across objectives.

## Stage 4 · How much training history helps? [051]

Freeze features, architecture and loss. Build a learning curve on common evaluation races. Test 051 uses frozen 048 with **6, 9, 12, 15 and 18** training races, all ending at race 18, with races 19–22 for validation. For example, the six-race subset uses races 13–18. Refit preprocessing on each subset. Keep pre-race history features consistent for shared starters.

This design holds evaluation difficulty fixed. Adding older races also changes the mix of circuits and seasons. Report the number of starts, positive labels and distinct races at each point. Four validation races give limited precision.

If the curve shows sustained improvements with more training races, consider expanding the archive. Assess the value of practice sessions FP1–FP3 separately so changes in data volume and feature content can be distinguished.

The repeated weighted control keeps number 043. The five history sizes form a single study, 051.

## Stage 5 · Evaluation and final model

1. **Keep the sample fixed initially.** Use the [existing local inputs](../README.md#local-inputs) for 50 Grands Prix. Check unique starters, official podium labels, pre-race availability and missing profiles. Actual starters can reflect late withdrawals.
2. **Preserve chronology.** For stages 1–3, train on races 1–10, 1–14 and 1–18. Validate on 11–14, 15–18 and 19–22 respectively. Fit imputation, scaling and any PCA only on each training set. Keep complete events together.
3. **Compare paired predictions.** Use seeds 42–46. Record the epoch selection rule and training settings before each comparison. Report mean hits out of three, exact unordered trios, changes to the grid trio, hits gained and lost, each validation window and variability across seeds. Inspect races where a single change drives the result.
4. **Choose the final model.** Favor higher mean validation hits with consistent gains across windows. Prefer the simpler model when tied. Freeze the features, architecture, loss and training schedule before examining the final comparison. Report the grid as the stronger choice if it still leads.
5. **Separate retrospective and independent evidence.** Races 23–50 have already been examined. Report them separately as retrospective. A future independent assessment requires previously unseen races and a frozen prediction procedure. Expanding the archive or adding practice sessions would be a separate decision.

The [final comparison](#final-comparison) reports all three methods on common races. The final command prints mean hits for each race.

## Records

Append completed runs to the [experiment log](experiments.md). Produce a comparison notebook after each five completed tests, continuing from the [Phase 2 findings](conclusions-and-observations/README.md). Keep local data, predictions, weights and plot outputs out of Git.

## Pretraining on historical starting grids

**Completed · tests 053–055.** The two pretrained networks matched the grid on mean hits across 12 validation races. The [comparison notebook](../ai/neural_network/experiments/tests_051_055.ipynb) also includes the training history studies.

| Method | Mean hits | Seed SD | Exact trios | Net hits vs grid over 12 races |
|---|---:|---:|---:|---:|
| Grid | 2.083 | — | 16.7% | 0 |
| 048 | 2.033 | 0.046 | 21.7% | −0.6 |
| 053 | 2.083 | 0.000 | 16.7% | 0 |
| 054 | 1.917 | 0.118 | 13.3% | −2.0 |
| 055 | 2.083 | 0.000 | 16.7% | 0 |

Test 055 reproduced every grid trio. Test 053 changed one of 60 trios. In the 2024 United States Grand Prix with seed 43 it picked Leclerc instead of Sainz. Both finished on the podium, so the change preserved two hits. Without pretraining, the two lap summaries gained 0.117 hits per race. With pretraining the gain was zero. These results do not support the proposed interaction.

Run from the project root with the original 50-race inputs and the official 2022 tables below.

```sh
python ai/neural_network/experiments/podium_experiments.py --pretraining
```

**Hypothesis.** Pretraining Deep Sets on historical starting grids and race outcomes will improve podium predictions. In particular, Q1 braking and acceleration may help the pretrained model decide when to pick a driver starting outside the top three.

Use the full official starting grid after penalties for each race. For example, if a driver starts fourth and finishes second, the input is fourth place in the context of the whole grid. The training labels are podium = 1 and retirement = 0. Use the final classification for podium membership and the recorded DNF status for retirement. Keep both outcomes out of the inputs.

**Historical data.** The [2022 season](https://www.formula1.com/en/results/2022/races) contributed 438 starters across 22 races, 66 podium labels and 72 DNF labels. Count DNF in the result status even when the driver has a classified position. Exclude Schumacher's withdrawal and Tsunoda's DNS in Saudi Arabia. Assign the final grid slot to Zhou in Emilia Romagna, Bottas in Austria and Gasly in Japan, whose pit-lane starts are absent from the grid table. Other pit-lane starters keep their published position.

For each meeting, the local folder `data/events/2022/` contains `<meeting_key>_starting-grid.json` and `<meeting_key>_race-result.json`. Each object stores the official page URL in `url`, the table body as arrays of cell text in `rows` and the notes in `notes`. In each row the first two fields give position and car number. The sixth result field gives the status or time. Match car numbers within each event. The historical tables stay local.

**Training.** Use Adam at 0.001, dropout of 0.30, batches of four races and 40 epochs for both stages. Pretrain the shared Deep Sets encoder on grid positions alone. Average the pairwise podium loss and the binary retirement loss with equal weights within each race. Transfer the encoder and podium scoring weights. Fine-tune on the current training races with the pairwise podium loss from 048. At fine-tuning, expand the grid input to the chosen feature set and initialize all new weights to zero. Fit preprocessing separately on the training races at each stage.

| Test | Historical pretraining | Inputs during training on the current sample |
|---|---|---|
| 048 repeat | None | All 039 features |
| 053 | Grid, podium and retirement | All 039 features |
| 054 | None | 039 without braking and acceleration summaries |
| 055 | Grid, podium and retirement | 039 without braking and acceleration summaries |

**Evaluation.** Use the same three chronological windows, seeds 42–46 and 40 epochs on the current sample for all four variants. Fix the pretraining schedule before scoring. Compare mean correct picks per race against the first three starters and report gains and losses by race.

- Compare 053 with 048 to measure the effect of pretraining with telemetry available.
- Compare 053 with 055 to measure the contribution of the two telemetry summaries after pretraining. Both retain Q1 times and missingness flags.
- Compare that difference with 048 minus 054. A larger gain after pretraining would support the hypothesis that historical grids help the model use telemetry. Check consistency across windows and seeds.

These comparisons test pretraining as a whole, including the extra optimization steps and retirement objective. The 12 validation races have already guided model selection. Confirm any gain on unseen races before drawing conclusions about future predictions.
