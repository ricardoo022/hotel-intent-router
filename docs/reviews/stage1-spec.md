# stage1-spec: reviews before the PR

Item: every feature gets a page for the user and a design for the agent, and no code starts until the user types `approved`. Hooks now live once in `.agents/hooks/`, shared by every agent tool. Workflow tooling only. Date 2026-12-20.

Judge reviewed commit: 831e94898f9a73528951adea85788d519a05a900

## Verdicts

| Decision | Self-review (`ml-decision-review`) | Judge (`ml-judge`, fresh context) | Code reviewer (`code-reviewer`) |
| --- | --- | --- | --- |
| No data, training, evaluation, threshold or result change | Accept: checks A–K do not apply; no file under `data/ results/ scripts/ src/ notebooks/ configs/` changed | Accept | — |
| Rules moved into the AGENTS.md "Never break" section | Accept | Accept: all six rules present, none weakened against `main` | — |
| Approval gate, page and design layout, hooks in `.agents/hooks/` | Accept with the caveat below | Accept with caveats | Approve with fixes (nits only at the last round) |

The reviewers do not disagree. The code reviewer found the bugs; the judge confirmed no ML rule moved.

## Findings and outcome

| # | Finding | Source | Outcome |
| --- | --- | --- | --- |
| 1 | `approve m3-b2.` recorded nothing: the item id swallowed the period | code reviewer | Fixed: an id can't end in `.`; test added |
| 2 | `bash -c`, a copied script, `X=prompt`, `$(echo log)` got past the guard | code reviewer | Fixed; tests added |
| 3 | The broader guard then refused `pytest -k prompt`, grep and items named `prompt-…` | code reviewer | Fixed: refuse only when the command runs Python or calls the script directly; tests added |
| 4 | `./item_gate.py prompt`, `uv run --python`, and a decoy word placed first got through | code reviewer | Fixed; tests added |
| 5 | OpenCode and other tools have no repo hooks, so the build stayed blocked | user | Fixed: `approve <item>` step; the guard refuses it where hooks run |
| 6 | In tools with no hooks, `approve` is a convention, not a block | code reviewer, judge | Accepted: written in `run-item` and the spec's Limits |
| 7 | The approval hashes the page when the message is sent, not when it was read | code reviewer | Accepted: in the spec's Limits |
| 8 | The approval lives in gitignored state; CI and other clones can't check it | code reviewer | Accepted: in the spec's Limits |
| 9 | A Codex run that inherits `CLAUDE_PROJECT_DIR` would "ask", which Codex can't | code reviewer | Accepted as a known limit |
| 10 | `python3 -m pytest … -k prompt` is refused | code reviewer | Accepted: use `uv run pytest`; in the spec's Limits |
| 11 | Old specs, reviews and dated audit entries still name `.claude/hooks` | code reviewer | Accepted: historical records stay as written |

## Verdict

Accept with caveats (findings 6–10).
