# Why does the Q1 podium model overfit?

> Historical plan and recorded findings. The study closed after test 055. See the [final synthesis](conclusions-and-observations/overall.md) and [reproduction guide](reproduction.md). Earlier references to test races include previously examined events.

**Logbooks** · [Phase 1 (001–015)](conclusions-and-observations/phase-1-logbook.md) · [Phase 2 (016–036)](conclusions-and-observations/phase-2-logbook.md) · [Phase 3 (037–055)](conclusions-and-observations/phase-3-logbook.md)

**Phase 2 · Tests 016–036 completed** · [Main findings](conclusions-and-observations/README.md#phase-2-findings)

Use the [Phase 2 logbook](conclusions-and-observations/phase-2-logbook.md) for reported results. This plan preserves the rationale and procedures, including proposals written before later comparisons.

The central question is how a multilayer perceptron behaves with few training examples and many input features. We use Formula 1 to investigate why an MLP overfits and which changes reduce that behavior. The [first phase 2 notebook](../ai/neural_network/experiments/tests_016_020.ipynb) compares four levels of lap detail against context alone.

## What is a point on a lap?

Imagine a 5 km qualifying lap sampled at five points. We take readings at 0, 1.25, 2.50, 3.75 and 5 km. The first and last readings mark the start and end of the timed lap. Five points give four intervals, so the spacing is **5,000 / (5 − 1) = 1,250 m**.

At each point we record speed, engine RPM, throttle, gear, brake status and DRS status. Five points give **5 × 6 = 30 profile values** for one driver. The driver still contributes one row to the model.

The [current preprocessing code](../ai/preprocessing/q1_preprocessing.py) estimates distance from speed and elapsed time. For each resolution, sample the original official best Q1 lap at equal fractions of distance from 0% to 100%. Interpolate speed, RPM and throttle. Carry forward the last observed gear, brake and DRS states. Coarse sampling can miss a short braking zone entirely.

## What needs explaining?

The binary MLP ranks starters by their podium score. Each race earns one hit for each selected driver who finishes in the top three, regardless of order. If the model picks A, B and C and the podium is B, C and D, it earns **2 of 3**.

The [existing comparison](session.md#binary-podium-experiments) reports mean hits per race over five initializations for each network.

| Model | Inputs | Trainable parameters | Train · 18 races | Validation · 4 races | Retrospective · 28 races |
|---|---:|---:|---:|---:|---:|
| First three starters on the grid | 1 | — | 2.17 | 2.00 | 2.11 |
| 002 · Form | 14 | 1,042 | 2.30 | 2.00 | 2.02 |
| 003 · Full profile with relative speed | 718 | 23,570 | 2.96 | 1.90 | 1.69 |
| 004 · Same profile with 95% PCA | 112 | 4,178 | 2.83 | 1.80 | 1.74 |

PCA reduced the training score and raised the retrospective score by 0.05 hits per race. Validation fell by 0.10. A smaller gap can result from weaker training performance alone. We need to measure how well each model predicts other races.

## Tests 016–020

**Hypothesis.** A coarser profile may retain useful differences between drivers while reducing the network's ability to memorize training races. It may also discard useful braking and acceleration patterns.

Keep the same 18 context inputs in every test. These include the 14 Form inputs, Q1 time, minimum and maximum Q1 speeds and a missing-profile flag. Test 016 keeps those lap summaries so the comparison isolates the additional point-by-point profile.

| Test | Points per lap | Spacing on a 5 km lap | Profile values | Total inputs | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| 016 · Context only | 0 | — | 0 | 18 | 1,170 |
| 017 | 10 | 556 m | 60 | 78 | 3,090 |
| 018 | 25 | 208 m | 150 | 168 | 5,970 |
| 019 | 50 | 102 m | 300 | 318 | 10,770 |
| 020 | 100 | 51 m | 600 | 618 | 20,370 |

For a network with two hidden layers of 32 and 16 units and two output scores, each neuron has one bias. With `d` inputs the parameter count is `(d + 1) × 32 + (32 + 1) × 16 + (16 + 1) × 2`.

Test 003 also included 100 relative-speed values, giving 718 inputs. Repeat 003 under the same validation protocol to compare it with 020. That comparison measures the combined effect of adding relative speed and increasing the size of the first layer. A later equal-width comparison will replace raw speed with relative speed.

## Evaluation protocol

1. **Use the same starters.** Keep all 991 starts across 50 races, including the 17 without usable profiles. Check unique starter keys, official podium labels and pre-race feature availability. Late withdrawals limit what we can infer about forecasts made when the grid was published.
2. **Keep races in order.** Train on the first 10, 14 and 18 races in turn. Validate on the next four races each time. Fit imputation, scaling and any later PCA on training races only. Keep whole races together.
3. **Hold training settings fixed.** Use the [binary MLP procedure](../ai/neural_network/experiments/podium_experiments.py) with seeds 42–46, dropout 0.30, weighted cross-entropy, Adam at 0.001 and batches of 32. Select the epoch with the lowest validation loss out of 100 for each run.
4. **Compare on the same races.** Average hits across seeds for each race, then across the 12 validation races. Report each window separately, paired gains and losses against 016 and the grid, and how often the selected trio changes. Five seeds measure training variability on the same races.
5. **Interpret the evidence.** A coarser profile supports the hypothesis if it improves validation hits over 020 across multiple windows. Check separately whether it beats 016 and the grid. If only training hits fall, report weaker training fit. If windows disagree, show the disagreement.
6. **Keep the last 28 races retrospective.** Freeze choices before scoring them with the 18/4 split. The validation races guide both epoch and model selection, and the last 28 races have already been examined. Neither provides an independent final estimate.

## Interpretation

The 10- and 25-point profiles both beat the 100-point profile in each of the three validation windows. Each averaged 1.817 hits per race against 1.617 for 100 points. Context alone averaged 1.883 and the grid averaged 2.083. Coarser profiles helped relative to the finest profile. The results give no consistent advantage for adding the profile to context.

At each run's selected epoch, the mean validation loss minus training loss rose from 0.050 for 016 to 0.247 for 020. At epoch 100 the gap was largest for 018, so the relationship depends on when it is measured. The standard deviation of the five 12-race validation scores rose from 0.112 for 016 to 0.240 for 020. The same five seeds cover the same races throughout.

The [results table](conclusions-and-observations/phase-2-logbook.md) and notebook separate validation from retrospective scores. The notebook also shows training and validation curves, the loss gap versus input width, how often the selected trio changed and seed-level comparisons.

## Follow-up comparisons

Tests 021–036 addressed the questions below. The [logbook](conclusions-and-observations/phase-2-logbook.md) records the results and limitations of each comparison.

| Question | Proposed comparison |
|---|---|
| Can we separate detail from parameter count? | First compare different resolutions with approximately equal numbers of trainable parameters. Adjust hidden width, report the exact counts and keep the validation windows, seeds and optimizer fixed. Width changes the architecture, so this comparison also has a limitation. |
| Does PCA help beyond reducing input width? | Use one fixed profile with no PCA and with 80%, 90% and 95% retained variance. Keep context outside PCA. Report component counts and compare with a random projection of the same width. |
| How much does network capacity matter? | Hold inputs fixed and compare hidden layers of 8, 32 → 16 and 128 → 64. |
| Does the profile mostly describe the circuit? | Replace speed with `100 × (driver speed / field mean speed − 1)` at each point, holding input width fixed. Color the same PCA projection by circuit and by podium membership. Compare distances for the same circuit across seasons and the same driver across circuits. A single race also reflects weather and track conditions. |
| What does the MLP learn? | Repeat the distance comparisons on hidden-layer activations. PCA of the inputs alone describes the data and cannot establish what the network uses to rank drivers. |

### Why inspect individual races?

In [test 007](../ai/neural_network/experiments/tests_006_010.ipynb), the model used grid position and the Q1 gap to a teammate. All five runs added George Russell in Las Vegas 2025, the only race where the selected trio changed. He started fourth and finished second in the final classification after both McLarens were disqualified.

| Retrospective sample | Grid hits | Test 007 hits |
|---|---:|---:|
| All 28 races | 59/84 | 60/84 |
| Excluding Las Vegas 2025 | 58/81 | 58/81 |

Keep the full sample as the main result. Removing one race shows how much the conclusion depends on that event.
