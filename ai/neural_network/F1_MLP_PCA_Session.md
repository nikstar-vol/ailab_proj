# Predicting the Formula 1 podium with an MLP and PCA

> **Historical research proposal.** This document preserves the original Monza example, proposed data layout and tentative season split. The [current research notes](../../docs/session.md) supersede those choices. The working dataset covers 50 weekends in 2023–2025, uses uncompressed event exports and identifies rows by `(meeting_key, driver_id)`. The 2026 season is outside the current scope.

## Research question

Can principal component analysis (PCA) reduce overfitting in a multilayer perceptron (MLP) and improve predictions of the winner and the order of podium finishers at unseen Grands Prix?

**Original design.** Collect detailed histories for every participant from 2018 onward. Keep every available lap and its original samples. Build one pre-race card per driver per event. Include a 200-point lap profile so the network can learn where drivers accelerate and brake. Combine all cards into one table.

**Status when this plan was written.** Initial source checks at Monza 2024 and an experimental design were available. Multi-season collection, feature generation, PCA and MLP training were pending. The first proposed checks concerned telemetry access for 2018–2022 and Q1 lap quality at Monza.

## 1. Prediction task

Make the prediction after publication of the starting grid and before the main race. The input covers all entrants. The output is an ordered list of three distinct drivers for P1, P2 and P3.

| Object | Meaning |
|---|---|
| Sample | Car state at a particular instant |
| Lap | Samples between two crossings of the start/finish line |
| Session | Drivers’ laps during practice, qualifying, a sprint or a race |
| Driver card | Numerical features for one driver before one main race |
| Driver history | All available cards for that driver in chronological order |
| Training set | Cards for all participants in the selected training seasons |

The proposed card key was `season, round, driver_id`. Use the driver’s name and persistent ID for lookup and joins. Record team membership at each event. Car numbers and abbreviations can change, so maintain a mapping across data sources.

Store `target` separately under the same key. Classes 1, 2 and 3 correspond to official podium positions. Assign 0 to every other starter, including drivers who retire. A policy for drivers who do not start (DNS) must account for what was known at the prediction cutoff.

### Example race

| Season | Grand Prix | Driver | Grid | Q1 profile | History before the start | Training label |
|---|---|---|---:|---|---|---:|
| 2024 | Italy | Norris | 1 | 1,200 values | Earlier events | 3 |
| 2024 | Italy | Piastri | 2 | 1,200 values | Earlier events | 2 |
| 2024 | Italy | Russell | 3 | 1,200 values | Earlier events | 0 |
| 2024 | Italy | Leclerc | 4 | 1,200 values | Earlier events | 1 |

Grid positions and results come from the Monza classification. The profile and history columns illustrate the planned schema. A race with 20 drivers yields 20 cards and one known winner. Hundreds of samples provide a more detailed description of each lap. The number of independent races stays the same.

## 2. Sources and availability

| Source | Intended use | Checks |
|---|---|---|
| [FastF1](https://github.com/theOehrly/Fast-F1/discussions/647) | Historical timing, telemetry and weather from 2018 onward | Access and actual coverage for each season |
| [OpenF1](https://openf1.org/docs/) | Free historical data from 2023, including laps, telemetry, tyres and weather | Missing sessions and samples, units, brake and DRS codes |
| [Jolpica](https://github.com/jolpica/jolpica-f1/blob/main/docs/README.md) | Calendar, drivers, qualifying, results, laps and pit stops | Identifiers, field completeness and agreement with official records |

At the time of the original review, a FastF1 developer reported that the Live Timing archive required authentication with F1 TV Access or higher. Access to 2018–2022 data was the main unresolved issue. See [FastF1 issue 978](https://github.com/theOehrly/Fast-F1/issues/978).

Track coverage for each event using `season, round, session, driver_id, source, valid_laps, telemetry_samples, status, missing_reason`. Distinguish a session omitted from the schedule, an access error and an incomplete lap. If only results are available for early seasons, use them for historical features. Compare telemetry models on the same set of available events.

### Earlier Monza 2024 checks

The original project notes reported the following observations.

- FastF1 and Jolpica supplied qualifying and race results for 20 drivers. There were 20 Q1 times, 15 Q2 times and 10 Q3 times. Telemetry availability still needs a separate check.
- An unauthenticated FastF1 request for FP2 returned HTTP 401 from the primary server and 404 from the fallback.
- OpenF1 returned 454 FP2 lap records, including 418 timed laps, and 94 tyre stints. Best times and lap counts matched the official records for all 20 drivers.
- Leclerc’s tenth FP2 lap lasted 80.892 s and contained 295 unique samples at about 3.65 Hz. Speed ranged from 72 to 347 km/h. This lap was a candidate for testing signal processing.
- The first three grid positions predicted two podium finishers and one exact place. The baseline missed the winner.

Official records include [FP2](https://www.formula1.com/en/results/2024/races/1244/italy/practice/2), the [starting grid](https://www.formula1.com/en/results/2024/races/1244/italy/starting-grid) and the [race result](https://www.formula1.com/en/results/2024/races/1244/italy/race-result).

The original description mentioned `Monza_2024.ipynb` and `Monza_2024_FP2_LEC_lap10.json`. Neither file was present in the working directory at the end of that session. The subsequent Italy 2024 download reproduced the FP2 counts, lap time, 295 unique timestamps and speed range. The lap is available in `data/events/2024/italy/drivers/04_LEC.json` at `sessions.fp2.laps[9]`.

## 3. Proposed historical data layout

The original proposal used Parquet tables and DuckDB queries. Filtering by `driver_id` would retrieve an individual driver’s history without duplicating files.

```text
data/
  raw/{season}/{round}/{session}/       Original source responses in JSON.gz
  cleaned/
    drivers, teams, entries            Drivers, teams and event entries
    circuits, races, sessions          Circuits, events and sessions
    laps, stints, pit_stops            Laps, tyre stints and pit stops
    telemetry, positions, weather      Car samples, coordinates and weather
    results, coverage                  Classifications and data availability
  processed/
    lap_profiles                       Arrays of 200 points × 6 channels
    lap_features, session_features     Lap and session summaries
    driver_cards                       Combined feature table
    targets                            Official labels
  pca/                                 Transformation parameters for each split
results/                               Predictions, metrics, plots and settings
```

For each lap, store session and driver IDs, lap number, UTC start and end, sector times, tyre compound and age, stint number, pit entries and exits, flags and quality indicators. Match samples to a lap by driver, session and time window. Preserve original values and source codes for later processing.

## 4. Turning one lap into 1,200 values

Start with each driver’s best valid Q1 lap. Practice sessions and long runs could follow. Apply the same definition of each additional profile to all entrants.

### Step 1. Clean the lap

1. Exclude deleted times, out laps and in laps. Record rain and flags.
2. Sort samples by timestamp. Check for duplicates, out-of-order timestamps, missing values and gaps. Compare the first and last samples with the lap boundaries.
3. Express time in seconds and speed in m/s for distance calculations. Verify brake codes before decoding them to 0 or 1. Check each source’s DRS codes and mark unknown states separately.
4. Record why a signal is incomplete. Set the lap replacement or imputation policy before comparing models. Missing telemetry must never be encoded as a stationary car.

### Step 2. Estimate distance travelled

Drivers reach the same corner at different times. Integrate speed with the trapezoidal rule to align comparable sections of the circuit. Let $u_i$ denote speed in km/h and $t_i$ time in seconds.

$$
v_i=\frac{u_i}{3.6},\qquad S_0=0
$$

$$
\Delta S_i=\frac{v_{i-1}+v_i}{2}(t_i-t_{i-1}),\qquad
S_i=S_{i-1}+\Delta S_i
$$

For example, a car accelerating from 180 to 198 km/h in 0.3 s covers approximately $(50+55)/2 \times 0.3=15.75$ m. Summing the intervals gives an estimate of the total distance travelled. Compare it with the circuit length before normalization to detect truncated laps.

### Step 3. Normalize distance for each lap

$$
D_i=\frac{S_i}{S_{\mathrm{total}}},\qquad
d_j=\frac{j}{200},\quad j=0,\ldots,199
$$

$S_{\mathrm{total}}$ is the estimated distance of the full lap and must be positive. A value of $D_i=0.25$ represents one quarter of the lap. The common grid runs from 0% through 99.5% in steps of 0.5%, avoiding a duplicate finish point. On the 5,793 m Monza circuit, each step is about 29 m.

| Channel | Value at a grid point |
|---|---|
| Speed, engine speed, throttle | Linear interpolation between adjacent samples |
| Brake, gear, DRS | Last known state within an acceptable time interval |

For a continuous signal between $D_a$ and $D_b$, use

$$
x(d)=x_a+\frac{d-D_a}{D_b-D_a}(x_b-x_a).
$$

Resolve repeated distance coordinates before interpolation. Compare the reconstructed curve with the original at 50, 100 and 200 points. Check speed minima, braking onsets and brief gear changes. The 200-point resolution is provisional.

### Step 4. Flatten the matrix into a vector

Fix the channel order at each point as speed, engine speed, throttle, brake, gear and DRS. Flatten the matrix row by row.

```text
[speed_000, rpm_000, throttle_000, brake_000, gear_000, drs_000,
 speed_001, rpm_001, throttle_001, brake_001, gear_001, drs_001,
 ...
 speed_199, rpm_199, throttle_199, brake_199, gear_199, drs_199]
```

One profile contains $200 \times 6 = 1\,200$ numbers. Four profiles covering FP1, FP2, FP3 and Q1 would give 4,800 features before adding context. This extension requires a policy for weekends with different schedules.

**Additional hypothesis.** The same fraction of a lap may fall on a straight at one circuit and in a corner at another. Test speed relative to the median of all comparable participants at each point in the current session.

$$
\Delta v_{i,j}=v_{i,j}-\mathrm{median}_{k}(v_{k,j})
$$

Here $i$ identifies the driver, $j$ the distance point and $k$ the participants with comparable laps. Include only information available before the prediction cutoff.

## 5. Building driver cards and the combined table

Process events chronologically for each driver. Before every race, assemble the following feature groups.

| Group | Proposed features |
|---|---|
| Telemetry | Q1 profile of 1,200 values. An extended version could include separate practice and long-run profiles |
| Engineered features | Speed, variation in engine speed, full-throttle fraction, braking events, gear changes and time with DRS open |
| Recent driver performance | Starts, points, wins, podiums, retirements, average finishing position and variation across previous rounds |
| Team | Points, podiums and retirements for both drivers, and team standing before the event |
| Current event | Starting grid after penalties, gap to the Q1 leader, circuit characteristics and weather known before the start |

Start with the previous five races. Other candidates include windows of 3 and 10 races and the full available history since 2018. Record the number of observations for rookies and drivers near the beginning of the archive. When comparing long-run pace, account for tyre compound and age, weather and flags.

Compute engineered features from cleaned samples before interpolation. Count braking events as transitions from 0 to 1 in the decoded signal. Weight time fractions and averages by interval duration. Compare several similar laps to measure consistency.

**Preventing leakage.** Save each card before the race starts. After the finish, record the target and update the history for later rounds. Finishing positions, points, retirements, race weather and race telemetry may contribute only to future Grand Prix features.

Stack the per-driver tables, check key uniqueness and sort by event date. With $N$ cards and $C$ contextual features, the full telemetry model receives a matrix of shape $N \times (1200+C)$ and a target vector of length $N$. The final card count depends on confirmed data coverage.

## 6. Standardization and PCA

**Distance determines where to sample the signal. Standardization determines its numerical scale for the model.** These operations take place at different stages.

The following split belongs to the original proposal. The current project excludes 2026 and has yet to confirm coverage before 2023.

| Split | Originally proposed seasons | Purpose |
|---|---|---|
| Train | 2018–2024 | Fit preprocessing parameters and train the MLP |
| Validation | 2025 | Choose component count, resolution, architecture and regularization |
| Test | 2026 | Evaluate once the settings are fixed |

Split whole Grands Prix chronologically. Actual season boundaries depend on confirmed coverage. Shuffling driver rows before splitting could place competitors from the same race in different sets.

1. Fit imputation on the training set. Retain missingness indicators where appropriate.
2. For each numerical column $j$, calculate the training mean $\mu_j$ and standard deviation $\sigma_j$. Guard against division by zero for constant columns.
3. Apply the same training parameters to all three sets.

$$
z_{ij}=\frac{x_{ij}-\mu_j^{\mathrm{train}}}{\sigma_j^{\mathrm{train}}}
$$

For example, if `speed_042` has a mean of 250 km/h and a standard deviation of 40 km/h, a reading of 287 km/h becomes 0.925. Scaling each driver’s speed to their own minimum and maximum would hide differences in top speed.

4. Initially keep brake and decoded DRS states binary. Test the impact of standardizing rare binary states separately. Use one-hot encoding for tyre compounds if needed.
5. Fit PCA only to the prepared training telemetry columns. A first candidate is the number of components $K$ that retains 95% of variance. Evaluate predictive performance on validation events. Explained variance alone cannot tell us how much podium information remains.
6. Process context separately and append the same contextual features to every variant after transforming telemetry. Save the column order and the fitted imputation, scaling and PCA parameters.

## 7. Evaluating the research question

| Variant | Model input | Question |
|---|---|---|
| Starting grid | First three grid positions | How well does the baseline perform? |
| MLP 1 | Context | How well can we predict without telemetry? |
| MLP 2 | Context and engineered lap features | Do aggregate features help? |
| MLP 3 | Context and all 1,200 Q1 profile values | Does detailed telemetry help? |
| MLP 4 | Context and $K$ principal components of the same profile | What does PCA change? |

**MLP 3 and MLP 4 form the main comparison.** Use identical races, drivers, source laps, preprocessing rules and sets of random seeds. Train each network from scratch. Report parameter counts because changing input width changes the first layer. Also compare networks with similar total parameter counts.

The proposed output is a softmax distribution over four classes per driver. Select three distinct drivers for the final prediction. One candidate rule enumerates valid ordered triples and maximizes the sum of log probabilities for the assigned positions. Fix the selection rule, loss and class imbalance treatment before testing.

**Primary metrics** are winner accuracy by race, mean number of correct podium picks out of three and the proportion of exact P1–P3 predictions. With 20 starters, always predicting “off the podium” yields 85% per-driver accuracy while identifying no podium finishers.

To assess overfitting, plot training and validation loss by epoch and compare their gap. Record training time, input dimension, parameter count and variation across runs. Use validation data to evaluate early stopping, dropout and L2 regularization. Reserve the final test until all settings have been chosen.

## 8. Original research checklist

- [ ] Check access to one qualifying session per season from 2018 onward. Record coverage and reasons for missing data, then extend the checks to all events.
- [x] Recover Leclerc’s FP2 example at Monza.
- [ ] Compare original speed and braking signals with 50-, 100- and 200-point profiles.
- [ ] Identify the best valid Q1 laps for all 20 drivers at Monza 2024. Check boundaries, gaps and DRS decoding.
- [ ] Set rules for missing laps, nonstandard weekends and DNS. Agree on shared features and units.
- [ ] Build 20 Monza cards and a separate target table. Verify keys and pre-start availability of every feature. Reproduce the grid baseline.
- [ ] After validating one full race, expand collection to all available seasons from 2018 onward. Report event and card counts by year.
- [ ] Prepare splits, train models and save profile plots, cumulative PCA explained variance, learning curves and a results table.

**First proposed milestone.** Produce a season coverage table and Monza cards in which every value can be traced to a specific source, lap and timestamp.
