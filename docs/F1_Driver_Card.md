# Formula 1 · Building a driver card from telemetry

> This earlier design uses Monza 2024 to illustrate feature engineering. The [current Abu Dhabi pipeline](../README.md) uses a smaller set of features and the key `(meeting_key, driver_id)`. The examples below retain the original proposal.

A **driver card** records a driver’s identity and numerical features available before a specific race. Each card occupies one row in the final table. A Grand Prix with 20 entrants produces 20 rows. The same drivers receive new cards at the next event.

Make the prediction after publication of the grid and before the race starts. The model should predict the winner and the other two podium finishers in order.

## Example card

This excerpt illustrates Charles Leclerc’s card before the 2024 Italian Grand Prix. The values come from the earlier Monza checks and describe a single lap in second practice (FP2).

```json
{
  "season": 2024,
  "round": 16,
  "driver_id": "LEC",
  "name": "Charles Leclerc",
  "features": {
    "grid_position": 4,
    "fp2_lap_time_s": 80.892,
    "fp2_speed_min_kmh": 72,
    "fp2_speed_max_kmh": 347
  }
}
```

The top-level fields identify the driver and event. Use these identifiers to join tables. The network receives the values in `features`. Store the race result separately.

## How 295 samples become lap features

Leclerc’s tenth FP2 lap lasted 80.892 seconds and contained 295 samples. Each sample includes speed, engine speed, throttle, brake, gear and DRS state.

The lowest of the 295 speed readings was 72 km/h and the highest was 347 km/h. Those two values give us two card fields from one telemetry channel. The lap timing record supplies the duration.

Braking requires a different calculation. Consider this short example with a decoded binary signal.

```text
Sample          1  2  3  4  5  6  7  8  9  10
Brake           0  0  1  1  1  0  0  1  1   0
Braking onset         ↑              ↑
```

The brake was active in five samples. The driver applied it **twice**, at samples 3 and 8. For `brake_count`, count transitions from 0 to 1. For `brake_ratio`, sum the durations of intervals with the brake active and divide by lap time. Uneven sampling can make the fraction of time differ from the fraction of samples.

Keep the original samples separately so that revised formulas or new features can be calculated later.

## Combining multiple laps

Start with one row per eligible lap and aggregate within each session. The following three hypothetical laps use the same tyre compound in comparable conditions.

| Lap | Time (s) | Maximum speed (km/h) | Braking events |
|---|---:|---:|---:|
| 1 | 81.2 | 341 | 8 |
| 2 | 80.9 | 347 | 9 |
| 3 | 81.1 | 345 | 8 |

These rows support two groups of features.

- **Best lap.** Lap 2 has the lowest time. Take 80.9 s, 347 km/h and 9 braking events from that same row so that all three values describe one run.
- **Pace and consistency.** The median lap time is 81.1 s. The difference between the slowest and fastest laps is 0.3 s. Keep the lap count to show how many observations support the estimate.

Use a separate prefix for each session. For example, `fp2_best_lap_s` and `q1_best_lap_s` belong in different columns of the same card. Some weekend schedules omit practice sessions.

## Proposed features for the first experiment

Use each driver’s **best valid lap in the first qualifying segment (Q1)**. The earlier Monza check found Q1 times for all 20 drivers. Telemetry coverage for each lap still needs verification. The FP2 example above illustrates the calculations.

| Feature | Calculation |
|---|---|
| `q1_speed_max_kmh` | Maximum speed on the selected lap in km/h |
| `q1_speed_min_kmh` | Minimum speed in km/h |
| `q1_speed_mean_kmh` | Time-weighted mean speed in km/h |
| `q1_rpm_mean` | Time-weighted mean engine speed in revolutions per minute |
| `q1_full_throttle_ratio` | Fraction of time with throttle at or above 99% |
| `q1_brake_count` | Number of transitions from 0 to 1 in the decoded brake signal |
| `q1_brake_ratio` | Fraction of time with the brake applied |
| `q1_gear_changes` | Gear changes between consecutive valid samples |
| `grid_position` | Published starting position after penalties |
| `q1_gap_s` | Driver’s best Q1 time minus the fastest time in Q1, in seconds |
| `driver_points_last5` | Driver’s points from the previous five main races |
| `driver_starts_last5` | Driver’s starts in those five races |
| `team_points_last5` | Points earned by both drivers of the current team over the same races |

This design has **13 features per driver**. Eight come from telemetry and five capture the starting position, qualifying performance and recent results. Later additions could include practice pace, consistency and time with DRS open once the sensor codes have been verified.

## Building the pre-race table

1. Create one row for each combination of `season`, `round` and `driver_id` in the entry list. Add name, team and starting position.
2. Find each driver’s best valid Q1 lap. Exclude deleted times, out laps and in laps.
3. Select samples within the lap window. Sort by time, remove duplicates and check for missing values and gaps. Keep the lap number and quality assessment.
4. Calculate features. If telemetry is unusable, retain the driver, record the reason and leave affected fields missing. The official Q1 time can still be used separately.
5. Add statistics from earlier races. A debutant has zero previous starts. Mark unavailable historical data as missing.
6. Verify that each entrant has exactly one card. For training, join the official result using the same three identifiers.

### Prediction targets

This example pairs selected card fields with training labels from Monza 2024. Store the labels separately.

| Driver | Starting position | Other features | Training label `target` |
|---|---:|---|---:|
| Norris | 1 | … | 3 |
| Piastri | 2 | … | 2 |
| Russell | 3 | … | 0 |
| Leclerc | 4 | … | 1 |

Classes 1, 2 and 3 represent podium positions. Every other starter receives 0, including drivers who retired. A policy for non-starters remains open. At prediction time the model receives features only.

## Evaluating PCA

Train two versions of the multilayer perceptron (MLP) on the same driver cards.

| Variant | Model input |
|---|---|
| Without PCA | 8 telemetry features and 5 contextual features |
| With PCA | Principal components of the same 8 telemetry features and the same 5 contextual features |

This experiment tests PCA on **engineered features**. An earlier proposal applied PCA to 300 telemetry values from 50 points around the lap. The saved samples support that separate experiment.

Split whole races chronologically. Fit imputation, standardization and PCA on training races only. Select the number of components on the validation set.

Compare winner accuracy, the mean number of correct podium picks and the proportion of exact P1–P3 predictions. Compare training and validation errors to assess overfitting. Use the first three drivers on the grid as the baseline for both models.
