# Review: PR size rule and its two CI checks

Judge reviewed commit: 9489f5d59650a82488cd863dbc87752218bcc907
Judge reviewed commit: 288fad323e1ddd79d1f7d28f6b3b1b1baa550b3e

## ML self-review (ml-decision-review)

No model, data, split, threshold or result claim, so checklist items A–J do not apply. K (reporting): the numbers in the description and in writing-specs come from `git diff --numstat`, cross-checked with `pr_size.py`. Verdict: Accept.

## ml-judge (fresh context)

Passes on 84a6fb3, then on the fix commits 4cbb931 and 9489f5d. Final verdict: **Accept**.

| Decision | First verdict |
|---|---|
| Code-line definition | Accept |
| writing-specs PR plan and the #35 example | Accept with caveats: the split was never built |
| Spec check | Accept with caveats: parser gaps |
| Size check and label escape | Accept with caveats: a `<why>` placeholder passed |

## code-reviewer (fresh context, on 84a6fb3)

Verdict: merge with fixes.

| Finding | Outcome |
|---|---|
| High: a `.gitattributes` line made `.py` files count 0 | Fixed (4cbb931) |
| Medium: inline comment mark or nested fence hid a valid plan | Fixed (4cbb931) |
| Low: a second table with `TBD`, or an unclosed fence, passed | Fixed (4cbb931) |
| Low: the `<why>` placeholder passed as a reason | Fixed (4cbb931) |
| 7 code breaks no test caught | Tests added; 9 deliberate breaks now each fail a test |
| Both checks run the PR's own copy of the scripts | Accepted, see below |
| `base.sha` may lag behind a main merged into the PR | Fixed: CI diffs against `origin/<base branch>` |

## Fixes checked again (ml-judge)

- Fixed (9489f5d): a line starting with inline triple backticks opened a fence; a table under a later `###` heading counted as a second table.
- Found outside the reviews: the spec check crashed on the macOS system `python3` (3.9). Fixed in 84a6fb3 with a test.

## Accepted limits

- A PR can edit the checker scripts and pass; a reviewer sees that in the diff.
- A red check blocks the merge button only if branch protection requires it (a repo setting).
- A binary non-`.py` file counts 0, so `.gitattributes` can still zero a non-Python file under the three folders (today only `.py`, `.gitkeep` and `.txt` there).
- A backticked `` `<why>` `` still counts as a reason.
- Spec check, all visible failures or unlikely: a `###` heading between `## PR plan` and its table fails; `## PR plan <!-- note -->` fails; a four-space-indented fence counts as a fence; a comment opened mid-line does not hide a plan.

## /simplify and the path fix (ml-judge re-check, 288fad3)

- Applied: shared git fixtures in `tests/conftest.py`; one scan less in `patch_lines`.
- Skipped: a Markdown-free plan reader (changes behaviour), `git --attr-source` (needs git 2.41, this Mac has 2.39), lighter CI checkouts (small gain).
- writing-specs now saves specs to `docs/superpowers/specs/`, the folder the check reads.
- Judge: **Accept**. It found the only-`--base` test lost in the cleanup; restored in 288fad3.
