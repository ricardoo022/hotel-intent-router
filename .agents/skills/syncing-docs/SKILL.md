---
name: syncing-docs
description: Check that the project's Markdown docs (AGENTS.md, CLAUDE.md, README.md, docs/plan.md, docs/superpowers/plans/milestones.md, docs/data-audit.md, docs/labelling-guide.md, docs/superpowers/specs/*, docs/product-specs/*, docs/design-docs/*) are up to date with the branch, and that AGENTS.md stays short and follows the official CLAUDE.md guidance. Use it as the last step before a PR is merged to main, and whenever the user asks whether the docs are current, wants to tidy or shorten CLAUDE.md, or says a doc looks stale — even if they don't name this skill.
---

# Syncing docs before merge to main

The docs in this repo hold the project's state: the plan's status lines say what is done and next, the data audit holds every decision, and AGENTS.md is loaded into every session. A new session (after `/clear`) trusts them completely, so a stale doc silently misleads every future session. This skill catches that before a branch reaches `main`.

**This skill proposes; it never edits on its own.** The user decides every change (AGENTS.md: "Never decide alone").

## Scope

Check only docs about the project:

- `AGENTS.md`, `CLAUDE.md`, `README.md`
- `docs/plan.md`, `docs/superpowers/plans/milestones.md`
- `docs/data-audit.md`, `docs/labelling-guide.md`
- `docs/superpowers/specs/*`, `docs/product-specs/*`, `docs/design-docs/*`

Skip `docs/prs/*` (a record of the past, never rewritten) and `.agents/` or `.claude/skills/*` (third-party or tooling, not project facts).

## Steps

1. **See what the branch changed.** Compare the branch with `main`: changed files and commit messages, as a short list (file names and stats, not the full diff). Read only the parts of each doc you need.
2. **Run the five checks** below, using what the branch changed as the starting point.
3. **Report** in the format below and wait for the user's decision on each finding.
4. **Apply only the approved edits**, then show the user the changed lines in a few lines.

## The five checks

1. **Status lines.** Each milestone finished in this branch is marked done in `milestones.md` and `docs/plan.md`, and the "next" step is correct. A new session reads these first, so a wrong status sends it to the wrong work.
2. **Decisions logged.** Every decision made in the branch (data, model, method, threshold, tooling) has an entry in `docs/data-audit.md` with an **Affects:** line, and the affected milestone's plan section mentions it. Decisions that exist only in code or commit messages are lost after `/clear`.
3. **Numbers and paths.** Files, scripts, commands, function references and numbers that the docs cite still exist and still match. Check them against the repo (does the file exist, does the number match the results file or the notebook output). Renamed scripts and changed counts are the usual drift.
4. **No contradictions.** Two docs must not state different facts (e.g. intent count, thresholds, dataset sizes, which test set is primary). When they disagree, say which one matches the code or results, so the user can pick.
5. **AGENTS.md health.** See the next section.

## AGENTS.md health

The project rules are in `AGENTS.md`; `CLAUDE.md` imports it and holds only Claude Code notes.

From the official Claude Code docs (code.claude.com/docs/en/memory and /en/best-practices):

- **Under 200 lines.** Longer files cost context in every session and reduce how well Claude follows them. Report the current line count every time.
- **Only what Claude can't find by reading the repo.** Ask of each line: could Claude find this by reading the code, and would it actually look? If both are yes, propose removing it.
- **Keep:** commands, conventions, gotchas, and decisions not visible in the code.
- **Move out:** multi-step procedures belong in a skill; rules that must never be broken belong in a hook or a permission rule, because AGENTS.md is guidance, not enforcement.
- **`@imports` don't save space:** an imported file still loads in full. Shortening means removing or moving content, not importing it.
- **Structure:** grouped under headers and bullets; no outdated or conflicting rules.

When proposing a cut, say where the content goes (a skill, a doc in `docs/`, or deleted because the repo already shows it), so nothing is lost by accident.

## Report format

Keep it short (the user's Communication SOP). Start with one summary line, then one table:

> Docs check for `<branch>`: N findings. AGENTS.md is X lines (limit 200).

| # | Check | File:line | Problem | Proposed edit |
|---|---|---|---|---|

Then ask one question: which findings to apply. If there are no findings, say so in one line and stop.
