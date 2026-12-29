# Agent Instructions

## 1. Team

- GPT-6.2 Sol is the primary agent and uses `high` reasoning by default. Sol talks to the user, implements changes, writes tests and docs, collects data, runs checks and prepares commits.
- GPT-6.3 Astra owns architecture and independently reviews Sol's work. Astra defaults to `medium` reasoning and read-only access. Use `high` on request. Astra may edit files only with explicit user permission.
- Before reporting completion, get a read-only review from an Astra agent who did not author the changes. If unavailable, report the review as pending. Sol fixes findings within scope and reruns affected checks.

## 2. General Rules

- Read the [README](README.md) and [current research notes](docs/session.md) first. Prefer them over historical proposals.
- Use JavaScript, Node.js 24, CommonJS (`.cjs`) and built-in modules only for the pipeline. Use NumPy, pandas, Matplotlib, scikit-learn and PyTorch in Python. Ask before adding dependencies.
- **Never use TensorFlow or any implementation built on it.**
- Reuse existing code and follow project conventions. Prefer simple designs, clear names and short comments. Preserve user edits.
- Keep changes focused. Remove only unused code you introduced. Ask before changing the project structure or moving, renaming or deleting files outside the agreed scope.
- **Edit, rename or delete `AGENTS.md` only with explicit permission for that specific change.**
- State assumptions, uncertainties and tradeoffs. Ask the user to choose when interpretations lead to different outcomes.
- Before feature work, load and follow `feature-implementation-workflow`. If the skill is unavailable, inspect the code, propose a plan with success criteria, get approval, implement and verify.
- Teach with a small example and the key calculation before applying it to a dataset.
- Write code, docs, CLI output and commits in English. Preserve names and source data. Update [session notes](docs/session.md) when the research stage changes.

## 3. Dataset Rules

- Download events, change data or train models only within the requested scope. Include 2026 only on request.
- Follow the [pipeline guide](docs/pipeline.md). Keep datasets and snapshots local and out of Git.
- See the [ML data preparation guide](docs/ml-data-preparation.md) for exploratory analysis, feature and label alignment, and preprocessing by split.
- Run one [OpenF1 downloader](pipeline/openf1/download.cjs). Reuse validated datasets and batches when they cover the request.
- For telemetry and location, use one session and its sorted roster. Limit batches to 5 drivers in races and 10 otherwise.
- Wait at least 2.2 seconds between requests and retries. Increase retry delays and stop after five attempts.
- On 429, pause all workers for at least 15 seconds or `Retry-After`, whichever is longer.
- On 413 or size-related 422, halve the batch. For one driver, split into non-overlapping UTC intervals.
- Use one row per starter keyed by `(meeting_key, driver_id)` and only official best Q1 laps.
- Preserve missing values. Fix generators instead of editing generated data by hand.
- Use only pre-race features. Exclude identifiers and race outcomes. Split whole events chronologically. Fit all preprocessing, including imputation, scaling and PCA, on training events only.
- Leave [manual preprocessing](preprocessing/README.md) to the user unless asked. Keep it outside automated builds.

## 4. Verification

### 4.1. Code Verification

- Define expected results before implementation. Run checks from the project root and investigate failures before changing tests.
- Exercise the changed code through its normal entry point. Compare a small example with an independently calculated result.
- Test relevant edge cases, including missing inputs, invalid records and retries. Check that existing callers still work.
- Use `node:test` and `node:assert/strict`. For pipeline changes, run `node --test tests/pipeline.test.cjs` with local data. Without it, run the README's `outcomes` test and report what remains unverified.
- For ML code, verify input and output shapes, label alignment and loss on a small batch. For docs, check links and command syntax.
- Report changed paths, checks and limitations in Russian. Distinguish verified results from hypotheses and plans.

### 4.2. Dataset Verification

- Compare session coverage, driver rosters and record counts with source data. Check UTC boundaries, gaps and overlaps.
- Match all four derived datasets to the starter list. Check unique keys, field types, units and missing values. Inspect small samples or aggregates.
- Trace sample rows to official Q1 times, lap records and telemetry. Check deleted and reinstated laps and missing profiles.
- Match targets to official results. Verify P1–P3 and class 0 for other starters. Check every feature against the pre-race cutoff.
- Verify that event splits are chronological and disjoint. Check that preprocessing and PCA used training events only.
- For source data, assembly or path changes, run `node pipeline/run.cjs all`. For features or targets, run `node pipeline/run.cjs build` then `node pipeline/run.cjs check`.

### 4.3. Pre-commit Verification

1. Check branch and status. Stage only requested edits. Use an isolated index if needed to preserve unrelated staged work. Exclude secrets, local data and notebook outputs with data. Allow only empty `.gitkeep` files under `data/`, `preprocessing/input/` and `preprocessing/output/`.
2. Inspect the full staged diff. Run `git diff --cached --check` and relevant checks on the staged version, in isolation if needed. Get independent Astra review of the diff and results.
3. Recheck the diff. Repeat affected checks and review if it changed. Commit only after checks pass and Astra approves. Confirm committed files and preserve unrelated work.
