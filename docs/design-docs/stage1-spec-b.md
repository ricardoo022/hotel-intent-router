# CI checks PR plan sizes and spec indexes (stage1-spec-b)

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

## Goal

Stage 1 of the playbook says a feature too big for one PR is split at spec time. Today `check_spec_plan.py` only checks that each PR plan row has a number: a row estimated at `3,400` passes (the `GOOD` fixture in `tests/test_check_spec_plan.py` does exactly that), and the size limit is only met later, on the real PR, by `pr_size.py`. When this is solved, the plan check uses the same limits as `pr_size.py`: a row over `WARN_OVER` (400) warns and a row over `FAIL_OVER` (600) fails, naming the row.

The playbook also says docs stay current through a CI check rather than a person remembering. The two indexes, `docs/design-docs/index.md` and `docs/product-specs/index.md`, are checked by nothing today, so a new design or page can land without a row, or a row can point to a file that was renamed. When this is solved, CI fails any push where an index does not list exactly the items in its folder with a valid status.

**Tech stack:** Python 3.9 standard library only (CI runs the system `python3`), pytest, GitHub Actions.

## Global Constraints

- Stdlib only; must run on Python 3.9 (`from __future__ import annotations`, no `match`, no `str | None` at runtime).
- Valid statuses: `draft`, `approved`, `verified` (from the index headers).
- One source for the size limits: `check_spec_plan.py` imports `WARN_OVER` and `FAIL_OVER` from `.github/scripts/pr_size.py` (Ricardo, 2026-12-20: reuse the PR length rule, no new number). `pr_size.py` itself does not change.

## Architecture

`check_spec_plan.py` already parses each estimate cell of a changed spec, so the size rule goes inside it, reading the limits from `pr_size.py` (same folder, so a plain `from pr_size import WARN_OVER, FAIL_OVER` works when run as a script). A new script `.github/scripts/check_doc_index.py` reads both folders on disk and their `index.md`, and a new CI step runs it on every push and PR.

**Rejected alternative:** put the check inside `check_spec_plan.py`. It lost because that script reads changed spec text from git at a given head, while this check reads the whole folder; mixing them gives one script two inputs and two failure kinds.

## Components

- `.github/scripts/check_spec_plan.py`
  - `from pr_size import FAIL_OVER, WARN_OVER`.
  - New function `estimate(cell: str) -> int`: strips `~`, `≈`, spaces and commas, returns the integer (`"~250"` → 250, `"3,400"` → 3400).
  - `problem(text: str) -> str | None` gains a last rule: for the first row whose estimate is over `FAIL_OVER`, return ``"PR plan row `<first cell>` estimates <n> code lines, over <FAIL_OVER>; split it into smaller rows"``.
  - New function `warning(text: str) -> str | None`: for the first row over `WARN_OVER` (and not over `FAIL_OVER`), return ``"PR plan row `<first cell>` estimates <n> code lines, over <WARN_OVER>; consider splitting it"``; None when the plan has no such row or has a problem.
  - `main` prints `::warning file=<spec>::<text>` for each warning; warnings never change the exit code.
- `.github/scripts/check_doc_index.py` (new, executable, `#!/usr/bin/env python3`)
  - `FOLDERS = {"docs/design-docs": ".md", "docs/product-specs": ".html"}`, `STATUSES = {"draft", "approved", "verified"}`.
  - `items_on_disk(folder: Path, suffix: str) -> set[str]`: file stems with that suffix, excluding `index`.
  - `index_rows(text: str) -> dict[str, str]`: item id → status, from the first markdown table in the file. The item id is the first cell with a markdown link reduced to its text and backticks removed; the status is the second cell, lower-cased, backticks removed. The header row and the `|---|` row are skipped.
  - `problems(root: Path) -> list[tuple[str, str]]`: `(index path, text)` pairs; for each folder, one line per duplicate row (``"<folder>/index.md: more than one row for `<item>`"``), one line per item on disk with no row (``"<folder>/index.md: no row for `<item>`"``), per row with no file (``"<folder>/index.md: row `<item>` has no <item><suffix>"``), and per status outside `STATUSES` (``"<folder>/index.md: row `<item>` has status `<s>` (use draft, approved or verified)"``). A missing `index.md` is one problem: `"<folder>/index.md is missing"`.
  - `main(argv: list[str]) -> int`: optional `--root <path>` (default: current directory). Prints each problem as `::error file=<folder>/index.md::<text>` and returns 1, or prints `OK: spec indexes match their folders` and returns 0.
- `.github/workflows/ci.yml`: new step `Spec indexes` after `Spec PR plan`, `if: ${{ !cancelled() }}`, `run: python3 .github/scripts/check_doc_index.py`.
- `docs/design-docs/index.md` and `docs/product-specs/index.md`: one row each for `stage1-spec-b`, status `approved`, then `verified` once the verify phase passes. `docs/product-specs/index.md` also gets the `stage1-spec` row (`verified`), because `stage1-spec.html` is already on disk.
- `.claude/skills/writing-specs/SKILL.md`: in "PR plan", one sentence that the spec check uses `pr_size.py`'s limits (warn over 400, fail over 600); in "Two documents", one sentence that CI fails when an index does not list the item's files.

## Data flow

Spec text at the PR head → `check_spec_plan.problem` and `warning` → an `::error` or `::warning` line naming the row and its estimate. Files in `docs/design-docs/` and `docs/product-specs/` plus their `index.md` → `check_doc_index.problems` → one `::error` line per mismatch, shown on the PR's files by GitHub.

## Data changes

None. No data, split, model, threshold or result changes.

## Risks

- **An old spec edited later fails on an old row over 600.** The check reads only specs added or changed by the PR, so an untouched old spec never fails. `stage1-spec.md` has rows of 300, 250 and 250.
- **Importing `pr_size` from another folder.** Tests run the script as a subprocess, the way CI does, so the import path is the same as in CI.
- **Index format drift.** A row with an extra column or a link still parses; a row whose first cell is not the item id is reported as a row with no file, which names the fix.

## Failure cases

- Estimate `400` or `~400` → passes, no warning. `401` → warning, exit 0. `600` → warning. `601` or `3,400` → fails.
- Index missing → one error, exit 1.
- Folder with only `index.md` and an index with only its header → OK (today's state on `main`).
- A `.md` file in `docs/product-specs/` or an `.html` file in `docs/design-docs/` → ignored (only the folder's own suffix counts).

## Tasks

### Task 1: PR plan rows use pr_size.py's limits

**Files:** modify `.github/scripts/check_spec_plan.py`; test `tests/test_check_spec_plan.py`.

- [x] Change the `GOOD` fixture's second row from `3,400` to `400`, so the good plan stays good.
- [x] Write the failing tests:
  - `test_row_over_the_fail_limit_fails` (parametrized `601`, `3,400`, `~650`): exit 1, stdout names the row and says `split`.
  - `test_row_over_the_warn_limit_warns` (`401`, `600`): exit 0, stdout has `::warning` and names the row.
  - `test_row_at_the_warn_limit_is_quiet` (`400`, `~400`): exit 0, no `::warning`.
  - `test_limits_come_from_pr_size`: the script's source imports `WARN_OVER` and `FAIL_OVER` from `pr_size` and contains no literal `400` or `600`.
- [x] Run `uv run pytest -q tests/test_check_spec_plan.py -k limit`; the new cases fail.
- [x] Add the import, `estimate`, the rule in `problem`, `warning` and the warning output in `main`; run the whole test file; all pass.
- [x] Commit the tests first, then the fix.

### Task 2: indexes must match their folders

**Files:** create `.github/scripts/check_doc_index.py`, `tests/test_check_doc_index.py`; modify `.github/workflows/ci.yml`, both `index.md` files, `.claude/skills/writing-specs/SKILL.md`; then run `python3 .github/scripts/sync_agents.py`.

- [x] Write the failing tests (each builds both folders under `tmp_path` and runs the script with `--root`):
  - `test_matching_indexes_pass`: one design, one page, one row each with status `draft` → exit 0, prints `OK`.
  - `test_empty_folders_pass`: only the two `index.md` files with header rows → exit 0.
  - `test_file_without_a_row_fails`: `docs/design-docs/x.md` with no row → exit 1, stdout has `no row for` and `x`.
  - `test_row_without_a_file_fails`: a row `y` with no `y.html` → exit 1, names `y`.
  - `test_bad_status_fails`: status `done` → exit 1, names `done`.
  - `test_missing_index_fails`: no `docs/product-specs/index.md` → exit 1.
  - `test_link_and_backticks_in_the_first_cell_count`: first cell ``[`x`](x.md)`` matches `x.md`.
  - `test_the_repo_indexes_pass`: run against the real repo root → exit 0.
  - `test_runs_on_the_system_python`: same pattern as the existing test in `tests/test_check_spec_plan.py`.
- [x] Run `uv run pytest -q tests/test_check_doc_index.py`; all fail (no script).
- [x] Write the script; add the CI step; add the two `stage1-spec-b` rows; add the sentence to writing-specs; run the sync.
- [x] Run the test file, `python3 .github/scripts/check_doc_index.py` (prints OK) and `python3 .github/scripts/sync_agents.py --check`.
- [x] Commit the tests first, then the script with the CI step, indexes and skill text.

## Acceptance

| Criterion | Proof |
|---|---|
| WHEN a changed spec has a PR plan row over 600, CI SHALL fail and name the row | `uv run pytest -q tests/test_check_spec_plan.py -k fail_limit` |
| WHEN a row is over 400 and at most 600, CI SHALL warn and pass | same file, `-k warn_limit` |
| The limits SHALL come from `pr_size.py` only | same file, `-k pr_size` |
| WHEN a design or page has no index row, CI SHALL fail and name it | `uv run pytest -q tests/test_check_doc_index.py -k without` |
| WHEN an index row has a status other than draft, approved or verified, CI SHALL fail | same file, `-k bad_status` |
| WHEN the indexes match, CI SHALL pass, on this repo too | `python3 .github/scripts/check_doc_index.py` prints `OK` |
| CI runs the index check | `grep -n "check_doc_index" .github/workflows/ci.yml` |

## Proof

- **Before:** on `main`, a spec with a row of `3,400` passes `check_spec_plan.py`, and a design file with no index row passes CI.
- **After:** both inputs fail, each with an `::error` line naming the row or the item.
- **Did not work if:** either input still exits 0, or the real repo's indexes fail.
- **Control:** No control: no model or data claim.

## Not changing

- `pr_size.py` and its limits: unchanged; the plan check only reads them.
- Old specs in `docs/superpowers/specs/`: no index, never listed.
- Doc-gardening (stage 1 PR 3).

## ML review (ml-science-discipline, ml-decision-review)

No data, split, model, threshold or result changes, so no check in either skill applies. Verdict: Accept.

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 1 `stage1-spec-b` | Plan rows use the PR size limits; indexes must match their folders | 220 |
