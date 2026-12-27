# Formula 1 research · PCA and MLP

## Language policy

Use Russian for conversation with the user. **Use English for all project content intended for GitHub, regardless of the language of the conversation.** This includes README and AGENTS files, research notes, filenames, code identifiers, comments, docstrings, notebook text, tests, CLI output, errors, generated descriptions, chart labels, commit messages and pull requests. Preserve proper names and original source data. Translate project-authored metadata in both generators and existing exports. Check for untranslated text and broken links after renaming files.

Explain choices with examples from the project. Separate verified results, hypotheses and plans. Work only on the current request. The research backlog is not a standing instruction to download events, change data or train models.

## Start here

1. Read [README](README.md) and [session notes](docs/session.md). Inspect [events](config/events.json) and the relevant event overview on disk. Use the current user request and current notes if the older [research plan](docs/F1_MLP_PCA_Session.md) or [driver card proposal](docs/F1_Driver_Card.md) disagree.
2. The sample covers Abu Dhabi 2023–2025, Bahrain 2023, Italy 2024 and Japan 2025. The 2026 season is out of scope unless the user changes it.
3. Start with Q1 inventory (`data/derived/q1.csv`) or the small event overview. Never dump a full event JSON or the complete samples file into the conversation. Read one driver, one JSONL row or an aggregate.

## Data ownership and paths

- Keep the dataset out of Git, including small CSV tables, event exports, raw downloads, archived samples and preprocessing snapshots. Track directory placeholders, code, configuration and documentation. Review the staged file list before committing.

- The user is writing preprocessing manually in the [preprocessing workspace](preprocessing/README.md). Its input files are independent Q1 snapshots. Keep this workspace outside automatic builds. Leave the user's code, snapshots and outputs untouched unless the user asks for changes there.

- [Event registry](config/events.json) defines the folder, file stem, OpenF1 meeting and session keys, source adapter and reference values. Identify an event by `meeting_key`. For example, Bahrain 2023 uses `1141` and Abu Dhabi 2023 uses `1226`.
- `data/events/<year>/<event>/` holds the original uncompressed export. Keep raw API responses, per-driver files, full JSON, overview and quality flags together. An overview's `file` is relative to its event folder. In the Q1 inventory it is relative to the project root.
- Use the overview's `drivers` array for race entrants. Exclude `fp1_only_drivers`. Ignore `archive/` for analysis. The archived Verstappen example is already included. Do not concatenate overlapping 2023 raw batches and individual files.
- [Driver registry](config/drivers.json) maps reviewed OpenF1 names to persistent local IDs. Preserve existing IDs if a driver changes team, number or spelling. Review new names explicitly. Use car numbers only within an event.
- Treat `data/derived/` as reproducible output. Fix the generator, never hand-edit generated rows. Keep research plots and experimental output separate from event folders.

## Run locally

Use Node.js 24 from the project root. No npm installation is needed. Choose the command for the task.

| Command | Behavior |
| --- | --- |
| `node pipeline/run.cjs check` | Recompute in memory, compare with the four saved outputs and run tests. Read only. |
| `node pipeline/run.cjs build` | Rebuild derived data from local driver files, then test. |
| `node pipeline/run.cjs verify` | Verify registered source exports against downloads sequentially. Read only. |
| `node pipeline/run.cjs all` | Verify sources, build derived data and test. This is the default. |

After changing source data, its assembly or paths, run `all`. After changing feature or target logic, run `build` then `check`. Documentation-only changes need a link and command review. The full verifier uses a separate Node process per event with a 7000 MiB heap limit.

The default pipeline is offline. [OpenF1](https://openf1.org/docs/) downloads and assembly are separate maintenance tasks. The [standard adapter](pipeline/openf1/) and [Abu Dhabi 2023 adapter](pipeline/openf1/legacy2023/) use different raw layouts. Pass a meeting key to select a specific event with the standard adapter. Assembly overwrites event exports. Do not rebuild or download for routine inspection. When adding a race, verify source format, session types, official grid, classification, DNS, pit-lane starts and qualifying decisions before extending the registry. Check assumptions in the adapter and tests, especially the current 20 starters per event.

## OpenF1 download rules

- Check the event's `raw/` folder first. Reuse complete, validated responses and resume only missing batches. Ignore partial `.part` files. Use the [existing downloader](pipeline/openf1/download.cjs) for supported events. If large transfers repeatedly time out, resume with smaller groups, for example `node pipeline/openf1/download.cjs 1141 race --batch-size=3`. The downloader checks completed ranges before scheduling new ones.
- For `car_data` and `location`, always specify one `session_key`. Fetch the session roster first, sort the actual driver numbers and request non-overlapping groups of **at most 5 drivers for a race or 10 for practice and qualifying**. Avoid full-grid requests for these streams. For a single driver, filter by that driver directly.
- **HTTP 413 or a size-related 422:** Do not retry the same request. Read the error detail, halve only the failed group and retry the smaller groups. If one driver still exceeds the limit, split by non-overlapping UTC intervals. The current downloader stops on these errors, so adjust the request before resuming. For other 422 errors, check the query parameters first.
- **HTTP 429:** Use one shared request schedule across workers and retries. Run one downloader at a time and space request starts by at least 2.2 seconds. This keeps traffic below the 30 requests/minute limit observed during the Abu Dhabi downloads. Pause all workers for at least 15 seconds or the server's `Retry-After` delay, whichever is longer. Increase the pause on repeated 429s and stop after five attempts per request.
- Before accepting a batch, verify the meeting and session keys and coverage of all requested drivers. Keep any extra numbers returned by range filters in raw files only. Check for gaps and overlaps before assembly, especially after changing batch sizes.
- Review missing endpoints per session. OpenF1 returned no pit records for Bahrain 2023. Preserve `pit_events_available = false` there and never interpret an unavailable feed as zero stops.

## Dataset contract

- [Dataset builder](pipeline/dataset.cjs) emits four files with one unique `(meeting_key, driver_id)` per starter. Features (`data/derived/features.csv`) contain only explicit pre-race fields. Targets (`data/derived/targets.csv`) contain the same keys and `target`. Inventory (`data/derived/q1.csv`) is for diagnostics. Samples (`data/derived/q1_samples.jsonl`) contain unresampled Q1 telemetry and location streams.
- Forecast cutoff is after grid publication and before the start. Exclude race results, points, race telemetry, shared race data, full-weekend totals and any information learned later. Use IDs only for joins. Keep retrospective pace analysis separate.
- Select exactly one qualifying lap with `segment === 'Q1'` and `matches_official_best === true` for an official time. Check duration, UTC window, both streams, flags, deletion and reinstatement. Never use the fastest raw time as fallback. Missing Q1 means `q1_missing = 1`, empty CSV measurements and a null profile. Never encode missing speed as zero.
- Podium positions map to classes 1–3. All other starters map to 0. Pérez started in Abu Dhabi 2024 and completed no laps, so his target is 0. Review DNS separately. Keep race labels outside feature construction.

## Regression checks and research limits

Expect 600 driver-session pairs, 15,640 laps, 12,554,900 car samples and 12,903,577 location records. Only Ricciardo's FP2 laps 1–4 in Abu Dhabi 2023 lack telemetry. The four outputs have 120 matching keys, 28 distinct driver IDs and 119 Q1 profiles. Sargeant in Abu Dhabi 2023 is the only missing Q1. Check podiums per meeting in the [event registry](config/events.json).

For future profile work, start with Abu Dhabi 2023 Verstappen (lap 2, 84.160 s, 326 samples) and Pérez (lap 5, 84.209 s, 319 samples). Investigate code 104 for Russell 2024 and Antonelli 2025 at Abu Dhabi before converting controls. Check brake and DRS semantics. Align streams by UTC, integrate speed in m/s over actual intervals, compare distance grids of 50, 100 and 200 points. The six-channel, 200-point profile is experimental.

For future modeling, split chronologically by entire Grand Prix. Fit imputation, scaling and PCA on training events only. Compare the grid baseline and MLP with and without PCA on the same events and contextual features. Six races with three at Yas Marina are too few to assess generalization reliably.

In chat, report changed paths, checks and remaining limitations in Russian. Update [session notes](docs/session.md) in English whenever the research stage changes.
