---
name: writing-tests-from-diff
description: Use when a story adds or changes behaviour (a feature, not a bug fix) and you need to write, add or review pytest tests for the diff — a branch, a PR, staged or uncommitted changes — or when new functions in src/hotel_router/ or scripts/ have no tests yet.
---

# Writing tests from the diff

**Bug fixes use `pstack:tdd`** (reproduce the bug, see it fail, fix). This skill is for
features and other behaviour changes, which had no defined test step.

## Core idea

A test is worth something only if it **fails when the code is wrong**. Cover what the diff added
or changed, not the whole project, in the style of the tests already there. Test behaviour (what
goes in, what comes out), not how the code does it: see `pstack:principle-test-behavior-not-implementation`.

## 1. Get the diff and the starting point

```bash
git diff --merge-base main                 # everything changed vs main (commits + uncommitted)
git ls-files --others --exclude-standard   # new files git does not track yet
uv run pytest -q                           # state BEFORE writing tests: note what already fails
uv run python .agents/skills/writing-tests-from-diff/scripts/changed_untested.py
```

`changed_untested.py` lists functions changed vs main in `src/hotel_router/` and `scripts/` that no
`tests/*.py` file mentions. Treat it as a starting list: a name match is a hint, not proof.
No git? Ask for the diff or the list of changed functions; do not guess. Ignore changes with no
behaviour (notebooks, docs, formatting).

## 2. List the behaviours, then pick the type

For each new or changed function write one sentence per behaviour: the normal case, the edges
(empty, `None`, 0/1/many, boundary values), and the rules it must keep (docstring, decisions in
`docs/data-audit.md`, `docs/labelling-guide.md`).

| The diff… | Test | How |
|---|---|---|
| adds or changes a function, input → output | **Unit** | small hand-made data; `parametrize` for the edges; exact result |
| wires a new piece into the pipeline (a `scripts/NN_*.py` step or `src/hotel_router/` module now called elsewhere) | **Integration** | run the real code on tiny files in `tmp_path`; each invented record tests one rule; assert properties (counts, invariants, where each record ends up) |
| fixes a bug | **Regression** | use `pstack:tdd`: a test that reproduces the bug and fails first |
| has a rule that holds for "any input" | **Property** (optional, `hypothesis`) | generate many inputs and check the rule (see `tests/test_split_properties.py`) |
| trains or predicts with a model | see `test-types.md` | training smoke test, MFT/INV/DIR |

Unit and integration are the main ones; use the others only when their row applies.
Details, examples and sources: `test-types.md`.

## 3. Write in the project's style

- Read the neighbouring tests first; reuse their helpers and names.
- A helper used by more than one test file goes in `tests/conftest.py`. Never
  `from test_other import ...`; never copy a helper that exists.
- Name = behaviour: `test_rare_code_rolls_up_to_parent`, not `test_roll_up_2`.
- One behaviour per test. No mocks of your own code. Files only under `tmp_path`.
- Tests on real data skip if the data is missing (raw Bitext is not in git).
- Seed 42 for anything random, so runs are reproducible.

## 4. Prove each test bites

For every new test: break the line it guards (turn `<` into `<=`, delete the step, return the
input unchanged), run only that test, confirm it **fails**, restore. A test that stays green on
broken code tests nothing: rewrite it.

You choose the line and the replacement; the script applies it, runs the test and always
restores the file (even on error or Ctrl-C):

```bash
uv run python .agents/skills/writing-tests-from-diff/scripts/bite_check.py \
  src/hotel_router/bitext.py 42 "return a <= b" tests/test_bitext.py::test_split_is_deterministic
```

It prints `BIT` (exit 0, good) or `DID NOT BITE` (exit 1, rewrite the test). Exit 2 means it could
not check (bad line number, or the test already failed before the change).

## 5. When a test fails

- The **test** is wrong (bad expectation) → fix the test and say why.
- The **code** is wrong → do not touch `src/`, do not weaken the assertion. Leave the test
  failing and report the bug with the smallest input that shows it.
- Old tests broken by the diff → do not "update" them to pass; report. Update only if the
  behaviour change is intentional and documented.

## Gate before commit

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Final report (in this order)

1. Diff considered (files and functions).
2. Table: test → behaviour → type → "did it bite?" (which line you broke).
3. `pytest` result: before and after.
4. Bugs found, each with the test that shows it.
5. What is left untested and why.

## Common mistakes

| Mistake | Fix |
|---|---|
| Testing the whole project instead of the diff | Only functions the diff touches and the places that now call them |
| Only unit tests | If the diff changes the pipeline, add at least one integration test |
| Huge exact values in an integration test | Assert properties per record, not whole tables |
| A test passes first time and nobody saw it fail | Step 4 |
| Changing the assertion until it is green | Step 5 |
