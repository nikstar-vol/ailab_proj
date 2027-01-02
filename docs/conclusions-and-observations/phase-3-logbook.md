# Phase 3 · Comparing drivers within each race

**Logbooks** · [Phase 1 (001–015)](phase-1-logbook.md) · [Phase 2 (016–036)](phase-2-logbook.md) · **[Phase 3 (037–055)](phase-3-logbook.md)**

[Plan and results](../phase-3-research-plan.md) · [Run records](../experiments.md) · [Conclusion](phase-3.md)

The MLP study left the grid ahead. A podium has exactly three places. Would learning from whole fields help the model replace the right starters? These extensions kept the unordered three-driver decision.

## Common protocol

Use the same actual starters and official Q1 inputs. Train on races 1–10, 1–14 and 1–18, then validate on the next four each time. For 037–050 use seeds 42–46, Adam at 0.001, dropout 0.30, four whole events per batch and 40 fixed epochs. Estimate imputation and scales on each training window. Keep binary flags unchanged. Ignore padding in pooling, attention, losses and selection.

The tables report mean validation hits out of three and sample SD across five seed means. Rank candidates by mean hits, then windows beating the grid, then fewer parameters. The grid averaged 2.083. The same windows guided all three choices. [Gains and losses](../metrics.md) count individual correct drivers exchanged.

## 037–041 · Can compact inputs retain useful lap information?

Use a 32/16 individual MLP. Weight positive binary cross-entropy by training negatives per positive, averaging within each race first. For example, a 90.7 s lap trails a 90.0 s lap by 0.7 s or 0.778%. Percentage gaps may transfer better across circuits of different lengths.

| Test | Input change | Width | Hits | SD |
|---|---|---:|---:|---:|
| 037 | Positions, penalties, flags and Q1 gaps to fastest, third and teammate (s) | 10 | 2.000 | 0.000 |
| 038 | Gaps relative to fastest time (%) | 10 | 1.967 | 0.075 |
| 039 | 037 plus field-relative braking and acceleration | 12 | 2.000 | 0.102 |
| 040 | 037 plus driver and team form | 18 | 1.767 | 0.070 |
| 041 | 038 plus both blocks | 20 | 1.850 | 0.070 |

039 used braking share over 100 distance points and positive speed increments in m/s divided by lap time. Subtract the field median in percentage points and m/s² respectively. Histories covered up to five prior driver starts or team weekends. Only 039 among the tied leaders beat the grid in one window. It advanced under the tie rule. The overall tie leaves the contribution of telemetry uncertain.

[036–040](../../ai/neural_network/experiments/tests_036_040.ipynb) includes the previous phase's final control. [041–045](../../ai/neural_network/experiments/tests_041_045.ipynb) completes this group.

## 042–046 · Does field context change the ranking?

Keep the 12 inputs of 039 and the weighted objective. Use a 16-unit driver encoding. For a field with 19 starters, the masked mean divides by 19 even if the batch has 20 rows per race.

| Test | Architecture | Parameters | Hits | SD |
|---|---|---:|---:|---:|
| 042 | Individual control | 497 | 1.983 | 0.070 |
| 043 | Deep Sets, shared encoding and masked field mean | 753 | 2.017 | 0.070 |
| 044 | Residual single-head attention | 1,585 | 1.983 | 0.109 |
| 045 | Residual four-head attention | 1,585 | 1.983 | 0.091 |
| 046 | One Transformer block, four heads, feed-forward width 32 | 2,721 | 1.933 | 0.070 |

Deep Sets advanced. The 0.4 extra correct picks across 12 races over 042 came from Canada. Different parameter counts and a small number of events limit architectural conclusions.

## 047–050 · Does the training objective matter?

Keep the Deep Sets architecture. A race with 19 starters has 3 × 16 = 48 podium versus non-podium pairs. Pairwise logistic loss averages the costs of those comparisons within each field. The listwise target assigns one third of the mass to each podium driver.

| Test | Objective | Hits | SD | Correct drivers gained vs grid | Correct drivers lost vs grid |
|---|---|---:|---:|---:|---:|
| 043 | Weighted binary cross-entropy, repeated control | 2.017 | 0.070 | 4.0 | 4.8 |
| 047 | Binary cross-entropy | 1.967 | 0.075 | 3.2 | 4.6 |
| 048 | Pairwise logistic | 2.033 | 0.046 | 4.2 | 4.8 |
| 049 | Listwise cross-entropy | 2.017 | 0.070 | 3.6 | 4.4 |
| 050 | Equal mixture of 047 and 048 | 2.000 | 0.059 | 3.8 | 4.8 |

The [046–050 comparison](../../ai/neural_network/experiments/tests_046_050.ipynb) attributes the 0.2 extra hits of 048 over 043 to Singapore. The loss scales differ. On the validation races 048 lost 0.6 picks to the grid. On the 28 retrospective races 5.8 gains offset 5.8 losses. The [frozen comparison](phase-3.md) gives the corresponding exact-trio rates and the 026 control.

## 051–052 · Would a longer history help?

Freeze 048. End each training subset at the same race within a study and refit preprocessing on that subset. The evaluation events differ between studies.

| Test | Training races in successive subsets | Mean hits in the same order | Grid |
|---|---|---|---:|
| 051 · Validate on 19–22 | 6, 9, 12, 15, 18 | 1.850, 2.050, 2.050, 2.100, 2.150 | 2.000 |
| 052 · Retrospective 61–70 | 20, 25, 30, 35, 40, 60 | 2.100, 2.100, 2.120, 2.100, 2.100, 2.120 | 2.200 |

The improvement on four races motivated the longer comparison. The separate 70-event sample gave a nearly flat curve on ten previously examined races. Changing history also changed seasons, circuits and optimizer step counts.

## 053–055 · Can historical grids make the lap summaries more useful?

Pretrain a one-input Deep Sets model on the 22 races of 2022. Average the pairwise podium loss and a binary retirement loss equally. After 40 epochs, transfer the encoder and scoring head, zero the added input weights and fine-tune for 40 epochs on the main windows. Use separate scaling per stage.

| Test | Pretrained | Lap summaries | Hits | SD | Exact trios |
|---|---|---|---:|---:|---:|
| 048 | No | Yes | 2.033 | 0.046 | 21.7% |
| 053 | Yes | Yes | 2.083 | 0.000 | 16.7% |
| 054 | No | No | 1.917 | 0.118 | 13.3% |
| 055 | Yes | No | 2.083 | 0.000 | 16.7% |

The benefit of adding the summaries was 0.117 hits without pretraining and zero after pretraining. Test 053 exchanged two correct drivers once. Test 055 matched every grid trio. The hypothesis that pretraining would help exploit the summaries received no support here. Extra optimization and the retirement objective also changed together.

[051–055 notebook](../../ai/neural_network/experiments/tests_051_055.ipynb) · [Overall findings and limits](overall.md)

**Logbooks** · [Phase 1 (001–015)](phase-1-logbook.md) · [Phase 2 (016–036)](phase-2-logbook.md) · **[Phase 3 (037–055)](phase-3-logbook.md)**
