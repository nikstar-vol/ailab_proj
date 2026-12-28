# Agent Instructions

**Edit, rename, or delete `AGENTS.md` only with the user's explicit permission for that specific change.** Approval of another task does not grant permission to update this file.

## Implementation and Review

- Use two agents. GPT-6.2 Sol is the primary agent with `high` reasoning effort. Sol communicates directly with the user, coordinates work, writes code, tests and documentation, collects datasets, runs checks and prepares commits.
- GPT-6.3 Astra owns architecture and reviews results against the user's request with `medium` reasoning effort. Astra advises Sol on design decisions and reviews the implementation independently.
- For teaching examples, follow the instructor's notebook style. Start with a small example, show the key calculation, then apply it to a dataset. Explain each step with clear names and short comments.
- Before reporting completion, obtain an independent, read-only review from Astra. The reviewer must not have authored the changes. If Astra is unavailable, report that the review is pending.
- The author resolves findings within the approved scope and reruns the relevant checks.

## Tech Stack

- The data pipeline uses JavaScript, Node.js 24, CommonJS (`.cjs`) and built-in modules only.
- Pipeline tests use `node:test` and `node:assert/strict`.
- OpenF1 supplies JSON. The offline pipeline produces CSV tables and JSONL telemetry profiles.
- The course allows machine learning libraries such as scikit-learn and PyTorch. Do not use TensorFlow or implementations based on it.

## Feature Work

Before changing code for a new or existing feature, the main agent must load and follow `feature-implementation-workflow` when available. It governs research, planning, approval, implementation, and verification.

If the skill is unavailable, inspect the relevant code, propose a plan with success criteria, obtain user approval, implement the agreed scope, and verify the result.

## General Rules

### Think Before Coding

- Read the [README](README.md) and [current research notes](docs/session.md). Prefer them over historical proposals.
- State assumptions, uncertainties, and meaningful tradeoffs. Suggest a simpler solution when it meets the goal.
- If plausible interpretations lead to different outcomes, explain the options and ask before choosing.

### Keep Changes Simple and Surgical

- Change only what the request requires. Follow existing patterns and preserve user edits.
- Avoid speculative abstractions and unrelated cleanup. Remove only unused code introduced by your change.
- Download events, change data, or train models only within the requested scope. Keep 2026 out of scope unless requested.

### Verify and Report

- Define success criteria for non-trivial work. Investigate failures before changing checks.
- Choose checks by scope. Run commands from the project root.

| Change | Verification |
| --- | --- |
| Source data, assembly, or paths | `node pipeline/run.cjs all` |
| Feature or target logic | `node pipeline/run.cjs build` then `node pipeline/run.cjs check` |
| Documentation only | Check links and command syntax |

- Report changed paths, checks, and limitations in Russian. Distinguish verified results from hypotheses and plans.
- Write all GitHub content in English, including code, documentation, CLI output, and commits. Preserve names and source data.
- Update [session notes](docs/session.md) when the research stage changes.

### Before Every Commit

1. Check the branch and existing changes with `git status --short --branch` and `git diff --cached --name-status`. Stage only the requested paths or hunks. Preserve unrelated work, including anything already staged. Use an isolated index if needed.
2. Inspect the complete staged diff with `git diff --cached`, including additions, deletions and renames. Exclude secrets, local data, generated datasets and notebook outputs that embed data. Under `data/`, `preprocessing/input/` and `preprocessing/output/`, only empty `.gitkeep` files belong in Git.
3. Run `git diff --cached --check` and the applicable checks in [Verify and Report](#verify-and-report). Ensure the checks cover the version being committed. If unstaged edits affect the result, verify the staged version in isolation.
4. Have an independent Astra reviewer check the staged diff and verification results against the request. Resolve blocking findings before committing. If a required check fails or cannot run, or review is pending, report the blocker and leave the commit pending.
5. Recheck the staged diff immediately before committing. If it changed, repeat the affected checks and review. After committing, confirm the intended files with `git show --name-status HEAD` and check that unrelated work remains intact.

## Data Rules

- Keep datasets and snapshots out of Git. Review staged files before committing.
- Leave [manual preprocessing](preprocessing/README.md) to the user unless explicitly asked. Keep it outside automated builds.
- Inspect small samples or aggregates. Fix generators instead of editing derived files.
- Follow the [pipeline guide](docs/pipeline.md). Use one `(meeting_key, driver_id)` per starter. Keep identifiers and race outcomes out of features.
- Use only official best Q1 laps. Preserve missing measurements as missing. Fit preprocessing and PCA on training events only.

## OpenF1 Download Rules

- Run one [downloader](pipeline/openf1/download.cjs). Reuse validated batches. Check keys, coverage, gaps, and overlaps.
- For telemetry and location, use one session and its sorted roster. Limit batches to 5 drivers in races and 10 in other sessions.
- Space requests and retries at least 2.2 seconds apart. On 429, pause all workers for at least 15 seconds or `Retry-After`, whichever is longer. Increase delays and stop after five attempts.
- On 413 or size-related 422, halve the failed batch. For a single driver, split by non-overlapping UTC intervals.
