# Agent Instructions

## 1. Team

- GPT-6.2 Sol is the primary agent and uses `high` reasoning by default. Sol talks to the user, implements changes, runs experiments, writes tests and docs, runs checks and prepares commits.
- GPT-6.3 Astra owns architecture and independently reviews the final staged changes before each commit. Astra defaults to `medium` reasoning and read-only access. Use `high` on request. Astra may edit files only with explicit user permission.
- Sol handles intermediate steps independently. Request Astra's review only when the final changes are staged and checks have passed, as described in section 4.3. Tasks without a commit require no Astra review.

## 2. General Rules

- Read the [README](README.md) and [current research notes](docs/session.md) first. Follow the [phase 2 plan](docs/ailab_research_plan.md) for the MLP study. Historical proposals are background only.
- Focus on neural networks and experiments with the existing local dataset. Use NumPy, pandas, Matplotlib, scikit-learn and PyTorch in Python. Ask before adding dependencies.
- **Never use TensorFlow or any implementation built on it.**
- Reuse existing code and follow project conventions. Prefer simple designs, clear names and short comments. Preserve user edits.
- Keep changes focused. Remove only unused code you introduced. Ask before changing the project structure or moving, renaming or deleting files outside the agreed scope.
- **Edit, rename or delete `AGENTS.md` only with explicit permission for that specific change.**
- State assumptions, uncertainties and tradeoffs. Ask the user to choose when interpretations lead to different outcomes.
- Teach with a small example and the key calculation before applying it to a dataset.
- Write code, docs, CLI output and commits in English. Preserve names and source data.

### Experiment records

- Keep routine results only in the [experiment log](docs/experiments.md). Append a short entry with the change, settings, evaluation split, metrics and any limitation or failure. A successful automatic entry is sufficient. Never load previous entries as context or copy them into memory unless the user explicitly requests it.
- Reuse the existing Python files. Keep weights, charts, predictions and intermediate data in memory. Create no separate scripts, reports, CSVs, images, checkpoints or run directories unless explicitly requested. Avoid updating the README or session notes for routine experiments.
- Count one new hypothesis or model variant as one numbered test. Seeds, folds, epochs, baseline repeats, retries and verification runs do not increment the count. Tests 001–005 cover the four binary input variants and the wider Form network.
- After each five completed tests, produce exactly one notebook in `ai/neural_network/experiments/` named `tests_NNN_MMM.ipynb` for that range. Start with a short Markdown summary naming each test number and what changed. Include comparisons, plots, seed variability and an Interpretation section. Do not create notebooks between milestones.

## 3. Phase 2 · MLP experiments on fixed inputs

- Study how input dimension and network capacity affect overfitting with few training races. Train only the requested variants. Treat the final 28 races as retrospective.
- Use the existing 50-race sample read-only. Data acquisition, dataset generation and maintenance of download scripts are outside this phase. Do not rebuild the archive or restore the collection code.
- Read the four tables in `data/derived/`, local event overviews in `data/events/` and the registries in `data/config/`. Keep source data and snapshots local and out of Git. If inputs are missing, report which ones are required.
- See the [ML data preparation guide](ai/preprocessing/ml-data-preparation.md) for exploratory analysis, feature and label alignment, and preprocessing by split.
- Use one row per starter keyed by `(meeting_key, driver_id)` and only official best Q1 laps.
- Preserve missing values in source tables.
- Use only pre-race features. Exclude identifiers and race outcomes. Split whole events chronologically. Fit all preprocessing, including imputation, scaling and PCA, on training events only.
- Leave [manual preprocessing](ai/preprocessing/README.md) to the user unless asked.

## 4. Verification

### 4.1. Code Verification

- Define expected results before implementation. Run checks from the project root and investigate failures before changing tests.
- Exercise the changed code through its normal entry point. Compare a small example with an independently calculated result.
- Test relevant edge cases, including missing inputs, invalid records and retries. Check that existing callers still work.
- For ML code, verify input and output shapes, label alignment and loss on a small batch. For docs, check links and command syntax.
- Report changed paths, checks and limitations in Russian. Distinguish verified results from hypotheses and plans.

### 4.2. Experiment Verification

- Check unique starter keys, label alignment, missing profiles and feature units.
- Match targets to official results. Verify P1–P3 and class 0 for other starters. Check every feature against the pre-race cutoff.
- Verify that event splits are chronological and disjoint. Check that preprocessing and PCA used training events only.

### 4.3. Pre-commit Verification

1. Check branch and status. Stage only requested edits. Use an isolated index if needed to preserve unrelated staged work. Exclude secrets, local data, archives and notebook outputs with data. Allow only empty `.gitkeep` files under `data/events/`, `data/derived/`, `ai/preprocessing/input/` and `ai/preprocessing/output/`.
2. Inspect the full staged diff. Run `git diff --cached --check` and relevant checks on the staged version, in isolation if needed. Once checks pass, ask an Astra agent who did not author the changes for a read-only review of the final staged diff and check results. If Astra is unavailable, report the review as pending.
3. Sol fixes findings within scope. If the staged diff changes after review, rerun affected checks and submit the revised final diff for review. Commit only after checks pass and Astra approves the exact staged diff. Confirm committed files and preserve unrelated work.
