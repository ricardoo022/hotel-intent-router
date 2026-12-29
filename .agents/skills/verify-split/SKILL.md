---
name: verify-split
description: Check that the train/val/test split cannot leak a message between parts, using generated datasets (Hypothesis) run through the real split(). Use when a change touches split(), check_no_shared_text() or normalize() in src/hotel_router/, or the way data/processed/ train/val/test files are produced, before claiming the change is safe.
---

# Verify the split (no leakage between train, val and test)

## The promise and the harm

- **Promise:** every input row lands in exactly one of train, val and test, unchanged, and no normalized text appears in two parts (same text under two intents stays together).
- **Harm if broken:** test messages (or their copies) end up in training, so the score we post is higher than the model deserves.

## What is checked

`tests/test_split_properties.py` runs the real `split()` on generated datasets. Hypothesis is a pytest add-on that builds many small inputs and shrinks any failure to the smallest one.

Each generated dataset has 2–4 intents with 20–40 unique messages each, plus 0–15 repeats of those messages under a random intent, written differently (upper case, extra "!!", commas, "e" → "é"). Rows come in a random order with a shuffled, non-default index. Each dataset runs with a random seed.

| Check | Fails when |
| --- | --- |
| `test_every_row_lands_in_exactly_one_part` | a row is lost, duplicated, invented or changed |
| `test_no_normalized_text_in_two_parts` | the same normalized text is in two parts (runs with `split()`'s own `check_no_shared_text` guard patched out, so the assertion stands on its own) |
| `test_every_variant_normalizes_to_its_base_text` | `normalize()` stops lowercasing, stripping accents or collapsing punctuation (fixed expected string, not `normalize()` judging itself) |

## Coverage record

- Covered code: `split()`, `check_no_shared_text()` in `src/hotel_router/bitext.py`; `normalize()` in `src/hotel_router/similarity.py`.
- Last confirmed against commit: `af26f81` (the code those functions had there). Move this forward only after you reread the covered functions at the new commit and confirm the generator still matches what they do.

## Scope and limits (say these when you report a pass)

- It covers 300 generated datasets per check (fixed with `derandomize=True`, so reruns are identical), not every possible input.
- Intents have at least 20 rows. Below about 10, sklearn's stratified split raises an error. That is a loud stop, not a leak, and Bitext has about 1,000 rows per intent.
- It checks exact normalized text only. Near-copies (cosine ≥ 0.9) across parts are measured elsewhere (`max_similarity_between_parts`, `results/data_report.json`).
- `normalize()` is checked only on the variants listed above, not in general.
- Repeats are always variants of one base text: no repeat of a repeat, no empty or punctuation-only text, all base texts from one template. Enough for this property; widen the generator if `split()` starts grouping differently.
- Removing the `check_no_shared_text` call from `split()` alone is not caught: that guard is a second line of defence, and the follower logic it protects is what the checks test.
- It does not check the 80/10/10 proportions or stratification; `tests/test_bitext.py` does.

## How to run

`uv run pytest -q tests/test_split_properties.py` (about 3 seconds).

## Reading a failure

Hypothesis prints a `Falsifying example`: the smallest `df` and `seed` that break the check. Read it as steps: "row X with text T went to train, its repeat under intent I went to test".

- **Real bug:** the printed `df` is a dataset `split()` should handle (enough rows per intent, ordinary text) and a row is lost, doubled or shared. Report it with that example; don't weaken the check.
- **Generator problem:** the error comes from sklearn ("least populated class", "test_size") or the dataset is something the pipeline never produces. Fix the generator in the test and note why, as was done for the 20-row minimum.

## When the change is intended

If `split()` is meant to behave differently (for example, groups by something other than normalized text), update the checks to state the new promise, show each one failing on a broken variant first, then move the commit in the coverage record.

## Proof the check can fail

At `af26f81`, each of these edits makes the checks fail:

1. Followers dropped (`parts.append(part)`): rows lost.
2. The `norm.duplicated() &` filter removed: first rows appear twice.
3. Followers always follow `train` instead of their own part, with the `check_no_shared_text` call also removed: text shared across parts, caught by the test's own assertion.
4. `normalize()` without the `unicodedata.normalize("NFKD", ...)` step: accents kept.
5. `normalize()` without `.lower()`.

Rerun these after any change to the checks.
