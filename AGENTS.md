# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

Plan and track work on the Kanvas board; follow .agents/skills/kanvas/SKILL.md.

## Never break
- The confidence threshold is chosen on validation, never on test; model-building sessions never open the test files.
- Every model fits its own text features on train only (the similarity tool is never a model's features).
- Seed 42 everywhere; outputs are byte-identical (the two dated exceptions are under "Data decisions that shape the code").
- Never write `Gate-skip: <reason>` in a commit message (Ricardo's escape hatch from the commit gate) unless he asks for it by name.
- Take no action the user hasn't agreed to, above all a long, heavy or paid run (training, downloads, background jobs): say what and why, then ask.
- No code before the user approves the page (`docs/product-specs/<item>.html`).

## Project

Fine-tune DistilBERT to route hotel guest messages to one of 23 actions, then run it on CPU via ONNX. It's a content project (LinkedIn/YouTube): the claim is that a small model matches an LLM at routing, at a fraction of the cost and latency. **This repo covers the small model, plus the LLM router (one prompt, M3 E1) and the LangGraph app that combines them (M7)**; E1 also records the LLM's cost and latency per call; the rest of the comparison happens elsewhere and consumes the per-message predictions + confidences.

## Commands

```bash
uv sync                                          # install (Python 3.12, see .python-version)
python3 .github/scripts/sync_agents.py           # regenerate the Codex copy after editing .claude/
uv run python scripts/01_download_data.py        # raw data -> data/raw/ (not in git)
uv run jupyter lab notebooks/                    # analysis notebooks
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb   # run a notebook headless
```

Tests:

```bash
uv run pytest -q
uv run pytest tests/test_bitext.py::test_split_is_deterministic -v
uv run ruff check . && uv run ruff format --check .   # CI runs these; run before each commit
```

## Layout and data flow

- `scripts/NN_*.py`: one numbered script per pipeline step, run in order (download → prepare → train → evaluate → export). Scripts are thin; logic lives in `src/hotel_router/` so it can be tested and reused.
- `data/raw/` (not in git) → `data/processed/` (in git) → `models/` (not in git) → `results/` (in git: metrics, predictions with confidences, charts, `data_report.json`).
- `notebooks/01–03` and `05`: the evidence behind every M1 data decision (05 proves the M1.1 review numbers; 08 is the M1.2 X1 evidence for the synthetic check). `04_distilbert_first_try` is exploration, not the official M3.
- Notebooks 05–08 are frozen evidence taken on 24 intents (before M1.2 E1 merged `add_to_reservation` into `change`): don't re-run or quote them as current; current numbers are in `results/data_report.json`.

## Docs: where decisions live

- `docs/plan.md`: goals, success criteria, milestones M1–M7 with "done when" checks.
- `docs/superpowers/plans/milestones.md`: **the single file for all implementation plans**, one section per milestone. Add new milestone plans there; don't create separate plan files. **Plans never contain code** (no code blocks, function names or commands): they state goal, success measure, items with acceptance criteria, risks. See the `writing-plans` skill.
- `docs/product-specs/<item>.html` (one visual page the user approves) and `docs/design-docs/<item>.md` (full detail), each with an `index.md`; written with `writing-specs` before the build. Older specs (M1 data design, items before this change): `docs/superpowers/specs/`.
- `docs/data-audit.md`: every data problem, its evidence, the decision, and a dated decisions log. Update it when a data decision changes.
- `docs/labelling-guide.md`: definitions and boundaries of the 23 intents + the synthetic test set spec.
- `docs/pstack-skills.md`: every pstack plugin skill, what it does and when to use it.

## Data decisions that shape the code

- **23 intents** = Bitext's 25 with `search_hotel` → `book_hotel` and `add_night` → `change_hotel_reservation`.
- **No `other` class.** Messages outside the 23 are caught at inference by a confidence threshold (→ reception).
- **Near-copy removal:** cosine ≥ 0.9 on char 3–5-gram TF-IDF of normalized text, same intent only, greedy in file order. Use **one fitted vectorizer** for dedup and every leakage check: refitting shifts scores around 0.9 and breaks the check.
- **The similarity tool is never a model's features.** It was fitted on all 25,000 messages, test included; it only measures similarity.
- Only template fixes: `<statio>` and `<statil>` → `station` (the only placeholders in Bitext). Swear words, "Madrid" and shortcut words are kept on purpose; shortcut probes in the test set measure them.
- **Bitext test is a sanity check only** (bag-of-words scores 98.4% on the 24-intent split). The main score is our synthetic test set (messages and labels written by Claude, blind label check on 50 per set, no message ≥ 0.9 similar to Bitext). NLU++ was analysed but is **not used**.
- Exception to seed 42 and byte-identical outputs ("Never break"): GPU/MPS training runs use the ≥ 99% same-predictions rule (decided 2026-11-25, M3); data scripts stay byte-identical.
- Exception to byte-identical outputs: timing fields (`median_ms`, `p95_ms`, `min_ms`, `max_ms`, `mean_ms`) are exempt; the rest of the JSON and the ONNX file stay byte-identical (decided 2026-12-16, M5 B1).

## Working style for this project

- **The user is learning ML.** Don't assume prior knowledge: explain terms and concepts in plain words, with concrete examples from this project.
- When a claim comes from a source (paper, docs), say which one; when it's your own judgment, say so.
- **Subagents.** The judge and the code reviewer before a PR are required.
  - **Worth it:** a big search across many files where only the conclusion matters; an independent review that must not see this conversation (judge, code reviewer).
  - **Not worth it:** small tasks. One agent (the main session) is cheaper and usually just as fast.
- **Save tokens.** Everything printed stays in the conversation and is re-read on every later message.
  - **Keep command output short.** Use `tail`, `grep`, `head` or a small summary script. Never print whole notebooks, whole diffs or whole files; read only the part you need.
  - **Run only the tests you are working on** (e.g. `uv run pytest -q -k same_part`). Run the full suite once, before each commit. Re-execute a notebook only when its code or its data changed.
  - **One session per milestone.** At the end of a milestone (or when the session gets long), stop and suggest `/clear`: the plan, the data audit and the commits hold the state, so a new session loses nothing. Before clearing, make sure the plan's status line says what is done and what is next.
- **Every decision says where it makes a difference.** When a decision is taken, write which later milestones or items it affects and what they must do or watch because of it (e.g. "M2: the baseline fits its own vectorizer on train only"). Put it in the decision's entry in `docs/data-audit.md` as an **Affects:** line, and in the affected milestone's plan section (its risks, or a note for a plan not yet written). When starting a milestone, read the **Affects:** lines that name it.

## Workflow per milestone (and the skills to use)

Evidence first, then decide, then build. Don't skip a step; if a step doesn't apply, say why.

**Opus specs, Sonnet builds.** Opus does the thinking once per item (step 4); Sonnet subagents only execute the spec (step 5); reviews (step 7) check the code against the spec.

**Run steps 4–8 with the `run-item` skill;** `.agents/hooks/item_gate.py` blocks a skipped phase, and any `git commit` of `scripts/`, `src/hotel_router/` or `tests/` before the item's spec passes and its build has started.

**One item at a time.** Steps 4–8 run once per plan item (e.g. M1.2 B1, then B2): each item gets its own branch, reviews and PR, and is merged before the next item starts. Don't batch items or run them in parallel.

| # | Step | What happens | Skills | Output |
|---|---|---|---|---|
| 1 | **Analyse** | Notebook with numbers and real examples before proposing anything | `ml-science-discipline` (reference on leakage, splits) | `notebooks/NN_*.ipynb` |
| 2 | **Decide** | One question at a time, 2–3 alternatives with costs, the user decides | `pstack:sharpen` + `ml-decision-review` on each decision | Decisions logged in `docs/data-audit.md` |
| 3 | **Plan** | Once per milestone: items (build / experiment / enabler) with acceptance criteria; **no code** | `writing-plans` | Section in `docs/superpowers/plans/milestones.md` |
| 4 | **Spec (Opus)** | Once per item, just before it is built: everything the builder needs so it makes no design choice (files, signatures, tests to write first, edge cases, commands that prove each acceptance criterion, ordered steps) | `writing-specs`, `pstack:architect`, `pstack:principle-sequence-verifiable-units`, `ml-science-discipline`, `ml-decision-review` (checks the spec) | `docs/product-specs/` page (user approves), `docs/design-docs/` design |
| 5 | **Build (Sonnet)** | Own branch; Opus hands each spec step to a Sonnet subagent and reviews it before the next. If the spec is unclear, stop and ask; fix the spec, not around it. Ask before long or heavy runs | `subagent-driven-development`, `pstack:tdd` (bugs), `writing-tests-from-diff` (features), `huggingface-trackio` (training only) | Code + tests |
| 5b | *If something fails* | Find the root cause before fixing | `pstack:principle-fix-root-causes`, `pstack:principle-attack-the-premise` | — |
| 6 | **Verify** | Run tests/scripts and show real output, no claims without evidence; review the results | **`verify-hotel-router`** (required: runs the real pipeline and captures the evidence the PR gate checks), `pstack:principle-prove-it-works`, `validate-data`, `ml-decision-review` | Confirmed results + `capture.sh` evidence |
| 7 | **Review before PR** | ML self-review + agent as a judge + code review; the user decides each finding (see next section) | `ml-decision-review` (twice), `code-review`, `pstack:interrogate` (high-stakes PRs), `pstack:tdd` (bugs) or `writing-tests-from-diff` (features) if tests are missing | Findings resolved |
| 7b | **Commit** | Commit only after the reviews in step 7 pass and the full test suite passes; never before | — | Commit on the item's branch |
| 8 | **PR** | Description with findings and known limitations; before merging to main, check every project doc is current and AGENTS.md is healthy; close the branch | `pstack:technical-writing` (PR description), `pstack:unslop`, `syncing-docs` | PR opened, docs current |
| 9 | **Results / post** (M6) | Charts; check every claim matches what was measured | `dataviz`, `validate-data`, `ml-decision-review` (section K) | Charts + post text |

`discernment-nudge` runs on its own (at most once per conversation).

Not used by default:
- `pstack:swarm`: subagents work on their own, which conflicts with "don't act without agreement"; only when the user asks.
- `writing-epics-and-stories`: decided not needed for this project.
- `huggingface-best`: only when choosing the LLM for the comparison.

## Before opening a PR: ML review + agent as a judge

Every PR that touches data, training, evaluation, thresholds, results or claims for the post goes through two reviews **before** it is opened. Code-only or docs-only PRs with no ML decision can skip this; say so in the PR.

1. **Self-review with the `ml-decision-review` skill.** Review each ML decision or result in the PR with the skill's checklist and output format. Every finding cites its source.
2. **Agent as a judge.** Launch the `ml-judge` agent (`.claude/agents/ml-judge.md`, runs on sonnet) with a fresh context (it must not see this conversation). Give it only:
   - the PR diff and the changed files,
   - `docs/data-audit.md`, `docs/plan.md` and the relevant spec,
   - the instruction to apply the `ml-decision-review` skill and to **look for problems**, not to confirm the work.
   It returns a verdict per decision: Accept / Accept with caveats / Revise.
3. **Show both reviews to the user**, side by side, with every disagreement between them highlighted. Fix nothing and open no PR until the user has decided on each finding. Follow the communication SOP: the full reviews go in a file (`docs/reviews/<item>.md`); the chat gets a short summary, then **one finding per message**, each with a recommendation and one question.
4. **Record the outcome** in the PR description: findings, what was fixed, what was accepted as a known limitation and why.
5. **The gate enforces it.** On every PR, docs-only too, `.agents/hooks/pr_gate.py` blocks a description that fails `check_description.py`: the five-part layout in `run-item`, under 40 lines with text, at most 550 words, no test results as Evidence. Only the user can waive the length limit (`Length-exception:`). It also blocks `gh pr create` / `gh pr edit --body` when the PR changes `scripts/` or `src/hotel_router/` and either `### Evidence` cites no `capture.sh` file (`.../hotel-router-verify/<RUN_ID>/evidence/<step>.out`) from a run that exited 0, printed output and is newer than the last code commit, or no `docs/reviews/*.md` changed in the PR has a verdict and the line `Judge reviewed commit: <sha>` for the head (only `docs/reviews/` may change after that commit). It also blocks when the head branch's item (`run-item`) has an unfinished phase, or when code, specs or reviews change with no tracked item.

Why a separate judge: a model reviewing its own work in the same context tends to agree with itself; LLMs are known to recognise and favour their own outputs (Panickssery et al., NeurIPS 2024). A fresh context reduces this but doesn't remove it, because the judge is still the same model family. For high-stakes PRs (the synthetic test set, the final M4 results), ask the user whether to also use a judge from a different model (e.g. Codex via the Orca `orchestration` skill).
- Data decisions need evidence first: analyse in a notebook, show numbers and real examples, then propose. Don't propose thresholds, mappings or methods before that.
- Project skills and agents are in `.claude/` (ML skills + project-specific ones; general development skills come from pstack). `.claude/skills/`, `.claude/agents/` and `.claude/settings.json` are tracked; the rest of `.claude/` is gitignored, as are `.claude/skills/huggingface-*`.
- **Hooks live in `.agents/hooks/`, shared by every agent (not generated; `.claude/settings.json` and `.codex/hooks.json` both call them).** **`.claude/` is the source for skills and agents; the Codex copy is generated.** After editing it, run `python3 .github/scripts/sync_agents.py` and commit both (CI runs it with `--check` and fails on drift). Never edit the generated files in `.agents/skills/`, `.codex/agents/` or `.codex/hooks.json`; `kanvas` and `huggingface-*` in `.agents/skills/` are installed by other tools, so the sync script does not generate them.
- **Kanvas works with every agent** (Claude, Codex, Cursor, OpenCode and others). Its files live in `.agents/skills/kanvas/` (`.claude/skills/kanvas` is a symlink to it), and any agent can run `python3 .agents/skills/kanvas/kanvas.py <command>`, including `serve`.
