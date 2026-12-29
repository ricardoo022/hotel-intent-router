# PR size rule Implementation Plan

**Goal:** keep PRs near 400 code lines: every spec plans its PRs, and CI checks both the plan and the size.

**Architecture:** two stdlib-only scripts in `.github/scripts/` (not `scripts/`, which holds the numbered pipeline steps). Each takes `--base` and `--head` commits, reads only git and, for the size check, the PR's event file. A script's exit code is the verdict.

**Code or AI:** counting lines and finding the table are code. Choosing how to split a spec into PRs is AI (writing-specs text): it is a design judgment.

**Code lines:** lines added + deleted under `src/`, `scripts/`, `tests/`. Everything else does not count (data, results, docs, `.claude/`, `.github/`, lockfiles).

## Why and problem

PR #35 (M3 B2) had 3,424 code lines, too many to review. Nothing warns about size or asks a spec to plan smaller PRs.

## Not changing

- `pr_gate.py` and `item_gate.py`: they are local hooks; this rule must also hold on GitHub.
- Old specs: checked only when a PR changes them.
- Branch protection: a repo setting, the user's call. Without it a red check warns but does not block the merge button.
- Data, results and docs: not counted, by the definition above.

## Proof

Before: no check; #35 (3,424 lines) merged with nothing said. After: the size script fails #35, passes #41 (189 lines), and the spec script fails a real spec without the table and passes it with one. It did not work if any of these four differ.

No control: no model or data claim.

## Files

- Create `.github/scripts/pr_size.py`, `.github/scripts/check_spec_plan.py`, `.github/workflows/pr-size.yml`
- Create `tests/test_pr_size.py`, `tests/test_check_spec_plan.py`, `tests/conftest.py` (their shared git fixtures)
- Modify `.github/workflows/ci.yml`, `.claude/skills/writing-specs/SKILL.md`

## Task 1: size check

Interface: `pr_size.py --base SHA [--head SHA] [--event PATH]`. Run in the repo's folder.

- Count with `git diff --numstat -z -M base...head` (three dots: from the fork point, so commits that landed on main do not count). A pure rename counts 0; a binary file counts 0, except a `.py` file (a `.gitattributes` line could mark it binary), whose patch lines are counted; a move counts if either path is under the three folders.
- Label and body come from `--event` (GitHub's `pull_request` event file), never from shell interpolation. No `--event`: no label, empty body.
- Up to 400: pass. 401 to 600: exit 0, `::warning::`. Over 600: `::error::`, exit 1, unless the label `big-change` AND a body line `Big change reason:` with text on the same line, outside HTML comments and not a `<placeholder>`; then exit 0 with a warning.
- Always print the total and one line per file. When `GITHUB_STEP_SUMMARY` is set, append the same there.

`pr-size.yml`: its own workflow, job `pr-size`, on `pull_request` types `opened, synchronize, reopened, edited, labeled, unlabeled`, so that adding the label or the reason re-runs it (a re-run of an old job reuses the old event). `fetch-depth: 0`, `contents: read`.

- [x] Write `tests/test_pr_size.py` and see it fail: `test_counts_only_code_folders`, `test_pure_rename_counts_zero`, `test_400_passes_quietly`, `test_401_warns`, `test_601_fails`, `test_label_and_reason_escape`, `test_escape_needs_both` (label only, reason only, empty reason, reason inside a comment), `test_commits_on_base_do_not_count`
- [x] Write `pr_size.py` and `pr-size.yml`; tests pass
- [x] Commit

## Task 2: spec check

Interface: `check_spec_plan.py --base SHA [--head SHA]` checks `docs/superpowers/specs/*.md` added or modified (a renamed spec counts as added) between the fork point and head, read at head. `check_spec_plan.py FILE...` checks files on disk (for local use).

A spec passes when, outside code fences, it has a line `## PR plan` whose section holds a table with an `Estimated code lines` column, at least one row, and a number in that column on every row (`250`, `~250`, `3,400`). Otherwise `::error file=...::` with the reason, exit 1. No spec changed: exit 0.

The table is read outside code fences and line-start comments; a second table in the section fails.

`ci.yml`, job `check`: `fetch-depth: 0` on checkout, one step "Spec PR plan", only on `pull_request`, base (`origin/<base branch>`, since the event's `base.sha` can be stale) and head passed through `env`. `pr-size.yml` passes the same base.

- [x] Write `tests/test_check_spec_plan.py` and see it fail: `test_good_plan_passes`, `test_bad_plan_fails` (no section, no table, no rows, no column, word, empty cell, heading in a code fence), `test_only_specs_changed_by_the_pr_are_checked`, `test_no_spec_changed_passes`
- [x] Write `check_spec_plan.py` and the CI step; tests pass
- [x] Commit

## Task 3: the rule in writing-specs

- [x] Make writing-specs save specs to `docs/superpowers/specs/<item>.md`, the folder the check reads (test: `test_writing_specs_saves_specs_where_the_checker_reads`)
- [x] Add a short `## PR plan` section after "Scope Check", with the M3 B2 example and its real line counts
- [x] Commit

## Commands that prove each criterion

| Criterion | Command | Expected |
|---|---|---|
| Size verdicts and label escape | `uv run pytest -q tests/test_pr_size.py` | all pass |
| #35 fails | `pr_size.py --base ddb8a11 --head a8e846a` | 3,424, exit 1 |
| #41 passes | `pr_size.py --base 94e2e88 --head 8d11266` | 189, exit 0 |
| Spec without the table fails, with it passes | `check_spec_plan.py <copy of m4-b2.md>` | exit 1, then 0 |
| This PR passes both | the PR's checks on GitHub | green |

## PR plan

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 1 | Both checks in CI, their tests, and the writing-specs rule | ~320 |
