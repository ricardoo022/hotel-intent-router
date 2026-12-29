# stage1-spec-b: reviews before the PR

Item: CI warns on a spec's PR plan row over 400 estimated code lines and fails over 600 (limits read from `pr_size.py`), and fails when a spec index and its folder disagree. CI tooling only. Date 2026-12-20.

Judge reviewed commit: 74de53e122a9f5d767a354c77afdc0fd3afdb32b

## Verdicts

| Decision | Self-review (`ml-decision-review`) | Judge (`ml-judge`, fresh context) | Code reviewer (`code-reviewer`) |
| --- | --- | --- | --- |
| No data, training, evaluation, threshold or result change | Accept: checks A–K do not apply | Accept | — |
| Plan rows warn over `WARN_OVER`, fail over `FAIL_OVER` | Accept | Accept | Ready to merge |
| `check_doc_index.py` and its CI step | Accept | Accept with caveats (below) | Ready to merge; minor hardening |

The reviewers do not disagree.

## Findings and outcome

| # | Finding | Source | Outcome |
| --- | --- | --- | --- |
| 1 | The header row was dropped only when its first cell was `Feature`; any other header gave false errors | verify run | Fixed: skip the table's first row; test added |
| 2 | A folder named `sub.md` counted as an item | code reviewer | Fixed: files only; test added |
| 3 | `\|` in a cell split the cell | code reviewer | Fixed: split on unescaped pipes; test added |
| 4 | A table with no `\|---\|` row lost its first data row | code reviewer | Fixed: skip separator rows by shape; test added |
| 5 | Two rows for the same item: the later one silently won | judge | Fixed: duplicate rows fail; test added |
| 6 | `1,2,3` and `0,` were read as numbers | code reviewer | Fixed: strict thousands format; tests added |
| 7 | Design said index rows stay `approved` and `problems()` returns `list[str]` | judge | Fixed in the design |
| 8 | `0,400` still reads as 400 | judge (re-review) | Accepted: harmless, the row is judged on 400 |
| 9 | Design still says `index_rows` returns a dict and doesn't mention skipped folders | judge (re-review) | Accepted: wording only, behaviour is tested |
| 10 | No test fails if the CI step is removed from `ci.yml` | code reviewer | Accepted: same as the existing "Spec PR plan" step |
| 11 | Only the first table in an index is read | code reviewer | Accepted: indexes have one table by design |
