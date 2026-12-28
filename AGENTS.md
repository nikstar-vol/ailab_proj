# Agent Instructions

**Never use TensorFlow or any implementation built on it.** PyTorch and scikit-learn are allowed.

**Edit, rename or delete AGENTS.md only with explicit permission for that specific change.**

## Team

- GPT-6.2 Sol (`high`) leads, talks to the user, writes code, tests and docs, collects data, runs checks and prepares commits.
- GPT-6.3 Astra (`medium`) owns architecture and independently reviews the work against the request.
- Honor explicit effort overrides. Before reporting completion, get a read-only review from an Astra agent who did not author the work.
- Fix findings within scope and rerun checks. If Astra is unavailable, report the review as pending.

## Workflow

- Read the [README](README.md) and [current notes](docs/session.md) first. Prefer them over older proposals.
- State assumptions, uncertainties and tradeoffs. Suggest simpler options. Ask before choosing between materially different outcomes.
- For feature work, load and follow `feature-implementation-workflow` before coding.
- If the skill is unavailable, inspect the code, propose a plan with success criteria, get approval, implement and verify.
- Keep changes focused. Follow existing patterns, preserve user edits and remove only unused code you introduced.
- Use Node.js 24, CommonJS (`.cjs`) and only built-in modules for the pipeline. Test with `node:test` and `node:assert/strict`.
- Teach with a small example, show the calculation, then apply it to data. Use clear names and short comments.
- Write GitHub content in English, including code, docs, CLI output and commits. Preserve names and source data.
- Update [session notes](docs/session.md) when the research stage changes.

## Data

- Download events, change data or train models only within scope. Include 2026 only on request.
- Follow the [pipeline guide](docs/pipeline.md). Keep one row per starter keyed by `(meeting_key, driver_id)`.
- Exclude identifiers and race outcomes from features. Use only official best Q1 laps and preserve missing values.
- Fit preprocessing and PCA on training events only. Split by whole events in chronological order.
- Leave [manual preprocessing](preprocessing/README.md) to the user unless asked. Keep it outside automated builds.
- Inspect small samples or aggregates. Fix generators instead of editing outputs.

## OpenF1

- Run one [downloader](pipeline/openf1/download.cjs). Reuse validated batches and check keys, coverage, gaps and overlaps.
- For telemetry and location, use one session and its sorted roster. Batch up to 5 drivers in races and 10 otherwise.
- Space requests and retries at least 2.2 seconds apart. Increase retry delays and stop after five attempts.
- On 429, pause all workers for at least 15 seconds or `Retry-After`, whichever is longer.
- On 413 or size-related 422, halve the batch. For one driver, split into non-overlapping UTC intervals.

## Verification

Define success criteria for non-trivial work. Run checks from the project root and investigate failures before changing checks.

- Source data, assembly or paths — `node pipeline/run.cjs all`
- Features or targets — `node pipeline/run.cjs build` then `node pipeline/run.cjs check`
- Docs only — check links and command syntax.
- Report changed paths, checks and limitations in Russian. Separate verified results from hypotheses and plans.

## Before every commit

1. Run `git status --short --branch` and `git diff --cached --name-status`. Stage only requested changes. Preserve unrelated work, including staged edits. Use an isolated index if needed.
2. Read the full `git diff --cached`. Exclude secrets, datasets, snapshots and notebook outputs containing data. Under `data/`, `preprocessing/input/` and `preprocessing/output/`, allow only empty `.gitkeep` files.
3. Run `git diff --cached --check` and the relevant checks on the staged version. Verify in isolation if unstaged edits affect results.
4. Get independent Astra review of the staged diff and checks. Hold the commit until checks pass and all blockers are resolved.
5. Recheck the staged diff immediately before committing. Repeat affected checks and review if it changed.
6. Confirm the committed files with `git show --name-status HEAD` and check that unrelated work is intact.
