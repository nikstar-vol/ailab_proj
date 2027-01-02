# F1 podium study · Project audit

**2 January 2027** · Reviewed `main` at `09ce891` · 15 items reviewed

The audit found one reproducible scoring defect on invalid input. The current data passed the label checks. Two preprocessing differences merit investigation before drawing conclusions about their effect on model scores.

[Pipeline and scoring](#pipeline-and-scoring) · [Research conclusions](#research-conclusions) · [Navigation](#navigation) · [Reproducibility](#reproducibility) · [Verification scope](#verification-scope)

The observations below describe the original revision. Checked decisions record the follow-up, including cases where historical behavior was preserved. Item 14 was withdrawn. The effect of preprocessing changes on predictions and performance on new races remain unknown.

## Pipeline and scoring

### 1. The same grid penalty flag has two scales

In Phase 2, [`podium_tables`](../ai/preprocessing/podium_features.py#L110-L118) includes `back_of_grid` among the numeric inputs. [`prepare_splits`](../ai/preprocessing/q1_preprocessing.py#L134-L151) standardizes it. In Phase 3, [`driver_inputs`](../ai/preprocessing/podium_features.py#L171-L180) puts it among the unscaled flags.

| Original value | Phase 2, 18 training races | Phase 3, same races |
|---|---:|---:|
| No back-of-grid order | −0.053 | 0 |
| Back-of-grid order | 18.894 | 1 |

Only one of the 358 training starts had this flag set. Standardizing such a rare value explains the large magnitude. The audit did not measure its effect on predictions. Changing the encoding would also affect reproduction of earlier models.

- [x] Keep both encodings for reproduction. [Preprocessing notes](../ai/preprocessing/README.md#reproducing-the-lap-and-penalty-features) explain the scale. The values above were reproduced in the 18-race window. No controlled training comparison was run.

### 2. Invalid binary labels can produce three hits

The original [`podium_picks`](../ai/neural_network/evaluation.py#L68-L84) checked whether labels summed to three. For four drivers ranked A, B, C, D, the invalid labels `[2, 1, 0, 0]` passed because `2 + 1 + 0 = 3`. The function returned three hits for A, B and C while listing only B as a podium finisher.

This failure was reproduced on synthetic input. The [standard input path](../ai/preprocessing/podium_features.py#L110-L118) converts the official positions to binary membership. All 50 races in the main sample passed the podium checks.

- [x] Reject missing and nonbinary labels, duplicate or incomplete starter keys, nonfinite scores and any race without exactly three positives. The ordered scorers check P1–P3 separately. The main archive matched all 150 podium slots and all 841 other starts. [Regression checks](reproduction.md#check-without-training) include a swap of P1 and P2 that binary membership alone cannot detect.

### 3. Telemetry windows differ from official lap times

[`resample`](../ai/preprocessing/q1_preprocessing.py#L30-L48) uses the telemetry window duration to estimate distance. [Lap summaries](../ai/preprocessing/podium_features.py#L121-L132) use the official Q1 time to express positive speed gain per second. The [source notes](session.md#weekend-coverage) define `window_delta_ms` as window duration minus official lap time.

| Absolute difference | Profiles out of 974 |
|---|---:|
| More than 100 ms | 309 |
| More than 500 ms | 22 |

The largest difference was a window 1.890 seconds shorter than Lewis Hamilton's official time at Hungary 2025. Estimated boundaries could shift where braking or acceleration appears along the normalized lap. The counts alone do not establish prediction bias.

- [x] [Checked the 22 largest discrepancies](../ai/preprocessing/README.md#reproducing-the-lap-and-penalty-features) with a fixed start and the official duration. The median lap changed brake state at seven of 100 distance points. Retain the original windows because the true boundary errors are unknown.

## Research conclusions

### 4. The best model depends on the comparison

The [Phase 2 findings](conclusions-and-observations/README.md) identify 026 as the best network in that phase. The [main table](../README.md#main-results) highlights its validation score and includes 048. The [pretraining comparison](phase-3-research-plan.md#pretraining-on-historical-starting-grids) reports two later ties with the grid.

| Role | Method | Mean hits per race on the same 12 validation races |
|---|---|---:|
| Phase 2 leader | 026 · PCA MLP | 1.950 |
| Selected Phase 3 model for the retrospective comparison | 048 · Deep Sets | 2.033 |
| Highest validation mean among the later variants | 053 and 055 · Pretrained Deep Sets | 2.083 |
| Reference | First three starters | 2.083 |

The scores agree across documents. Test 055 picked the grid trio in all 60 race and seed combinations. Test 053 changed it once without gaining a hit.

- [x] The [main table](../README.md#main-results) now distinguishes 026, 048 and the ties for 053 and 055. The latter two have no retrospective score.

### 5. Evaluation labels change across documents and code

The [preprocessing guide](../ai/preprocessing/README.md#explore-all-50-grands-prix) calls the last 28 races held out. The [final synthesis](conclusions-and-observations/overall.md#boundaries-of-the-evidence) explains that those races had already been examined. In 052, [`expanded_history`](../ai/studies/phase3.py#L100-L131) labels the final ten previously examined races `validation`. The [metrics guide](metrics.md#splits-and-uncertainty) explains the exception.

- [x] Label both periods retrospective. [Map historical names to periods](metrics.md#splits-and-uncertainty) and keep the shared training API compatible. Test 052 displays `retro_10` in its CLI summary.

### 6. Gains and losses use two counting rules

For 026 against the grid on the same 12 validation races, the [metrics guide](metrics.md#one-race-two-ways-to-count-a-change) reconciles the two totals.

| Unit counted | Gained | Lost | Net |
|---|---:|---:|---:|
| Phase 2 · Change in hits per race | 1.4 | 3.0 | −1.6 |
| Phase 3 · Correct drivers added or removed | 4.6 | 6.2 | −1.6 |

Replacing one correct driver with another counts as zero under the first rule and one gain plus one loss under the second. Both calculations are internally consistent.

- [x] Retain both counting rules, name the units in the summary tables and test an exchange with equal hits. Compare net hits across conventions.

### 7. The 026 versus 048 comparison changes several variables

The [Phase 3 conclusion](conclusions-and-observations/phase-3.md) describes the change from a PCA MLP to Deep Sets. Inputs, architecture, objective, batch construction and epoch selection all changed. The validation difference of about 0.083 hits per race measures the combined change. It cannot isolate an architectural effect. The [042–046 comparison](conclusions-and-observations/phase-3-logbook.md#042046--does-field-context-change-the-ranking) holds more settings fixed.

- [x] Explain the combined change beside the [headline results](../README.md#main-results) and link to the closer architecture comparison.

## Navigation

The original links resolved to existing files. The changes below clarify their destinations.

| Reviewed | Item | Decision |
|---|---|---|
| ☑ | **8. Folder landing page** | Lead with the [whole study](conclusions-and-observations/README.md), then retain the Phase 2 findings at their existing path. |
| ☑ | **9. Frozen comparison** | Link the metrics table to the [individual driver totals](conclusions-and-observations/phase-3.md#frozen-comparison-against-the-grid). |
| ☑ | **10. Repository map** | Label the synthesis [overall findings](../README.md#repository-map). |
| ☑ | **11. Phase 2 ending** | [Link directly to the joint scoring result](conclusions-and-observations/README.md#what-remains-open). |
| ☑ | **12. Plans and results** | Use the phase logbooks for individual results and the [synthesis](conclusions-and-observations/overall.md) for conclusions. The plans preserve the original questions and procedures. |
| ☑ | **13. Empty notebook** | Leave [Untitled.ipynb](../ai/preprocessing/notebooks/Untitled.ipynb) in the user's manual workspace. It has no role in training or verification. |

## Reproducibility

### 15. Archived evidence differs by phase

The [results archive](../results/README.md) contains seven weight bundles and eleven figures for the preliminary studies and tests 001–015. The later studies retain code, summaries and notebook interpretations. In particular, the original weights for 026 and 048 are unavailable. Repeating training can produce another fitted model, but cannot verify the exact original selections from those weights.

- [x] Document the [limits of replay and future preservation needs](../results/README.md). The archive remains unchanged. New training would produce a different record of evidence.

### 16. Verification is spread across scripts and notebooks

The [reproduction guide](reproduction.md#check-without-training) lists individual checks. The repository has no single automated regression check covering data alignment, chronological splits, preprocessing, scoring and masked race models. Some notebook assertions require local data or training.

- [x] Add [two unittest commands](reproduction.md#check-without-training). Five synthetic checks need no local race data. The full suite adds one archive check for the 50 events. Both passed without training.

## Verification scope

These checks describe the original audit at `09ce891`. The follow-up decisions above distinguish the changes and checks made since that review.

- Checked 287 internal links in the reviewed Markdown and notebook text against tracked paths and headings. External destinations were outside this review.
- Matched 991 unique starts and all 150 podium positions to local records across 50 races. The main sample has 975 official Q1 times and 974 usable profiles. The 70-race snapshot agrees on shared features, targets and telemetry profiles.
- Recomputed the grid baseline and checked chronological windows. Replayed early ordered models and tests 001–015 from saved weights. Their hit counts agreed with the published results.
- Ran all eleven numbered notebooks with training disabled. Checked row permutation and padding behavior for the six race scorers. No model was retrained.
- The review used the published summaries, source code and local data. It excluded the historical experiment log entries. The audit made no changes to code, data, weights or notebooks.
