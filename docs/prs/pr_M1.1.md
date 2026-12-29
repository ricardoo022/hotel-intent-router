## M1.1 · Clean + split Bitext

## In short

This PR turns the raw Bitext file (25,000 hotel messages) into clean training, validation and test files with our 24 intents. It removes near-copies first, so the test set can't be passed by memory. Under a random split, 48.4% of test messages had an almost identical message of the same intent in training; now 0% do. One command rebuilds the three files and a report of every step, identically each time. M2 (baseline) and M3 (DistilBERT) can now train on fixed files.

| Raw messages (same intent) | Similarity | What happens |
|---|---|---|
| "I'd like to add a person to my reservation…" vs the same with "ad" | ≥ 0.9 | near-copy: the second one is removed |
| "…the fucking check-out…" (`check_out`) vs "…the fucking check-in…" (`check_in`) | 0.96 | different intents: both kept |
| "transfer to the train `<statil>`" | — | template bug fixed: "train station" |

## Why

The M1.1 goal: no test message may be ≥ 0.9 similar to a training message of the same intent. Otherwise the Bitext score measures memory, not understanding (data-audit B1). Bitext also had duplicates (B2), two overlapping labels (B3), a misleading label name (B4) and leftover template placeholders (B5).

Plan: [`M1.1`](docs/superpowers/plans/milestones.md#m11--clean--split-bitext) · Items: E1, B1, B2, B3, B4, R1 · Decisions: B1–B5, B8 ([data audit](docs/data-audit.md)) · Unblocks: M1.2 (synthetic sets), M2 (baseline), M3 (DistilBERT)

## What changed in the code

### `src/hotel_router/labels.py`

- `RELABEL`, `INTENTS`, `to_intent` (`labels.py:36`, `:41`, `:44`): the map from Bitext's 25 intents to our 24 (`search_hotel` → `book_hotel`, `add_night` → `add_to_reservation`). An unknown intent stops the pipeline with an error naming it.

### `src/hotel_router/similarity.py`

- `normalize` (`similarity.py:23`): lowercase, strip accents, every run of non-letters/digits becomes one space ("Late CHECK-OUT?!" → "late check out").
- `SimilarityModel` (`similarity.py:30`): character 3–5-gram TF-IDF (a vector of letter chunks like "chec", "heck", weighted by how rare they are), cosine similarity, threshold 0.9 (`THRESHOLD`, `:18`). Settings copied from notebook 01, where 0.9 was chosen.

### `src/hotel_router/bitext.py`

- `load` (`bitext.py:34`): reads the raw CSV, keeps `text, intent, tags`, relabels. Every cell is read as written ("None" stays text); an empty message stops the pipeline.
- `fix_templates` (`:55`): `<statio>` and `<statil>` → "station" (`TEMPLATE_FIXES`, `:52`), the only two placeholders in Bitext.
- `remove_near_copies` (`:67`): in file order, within each intent, a message is kept only if no kept message is ≥ 0.9 similar.

```python
for i in range(len(pos)):
    if not kept or sims[i, kept].max() < threshold:
        kept.append(i)
```
A message survives only if its highest similarity to every message already kept (same intent) is below 0.9; so the first copy in the file wins.

- `split` (`:95`): stratified 80/10/10 with seed 42 (stratified = each intent keeps its 80/10/10 shares, so the smallest intent, `redeem_points`, is in every part). Parts keep the shuffled order (the raw file is grouped by intent). Rows with the same text under two intents go to the same part.

```python
first = df[~norm.duplicated()]
train, rest = train_test_split(first, test_size=0.2, stratify=first["intent"], random_state=seed)
...
followers = df[norm.duplicated() & norm.isin(set(norm[part.index]))]
```
Only the first row of each text is split at random; its twins follow it, so one text can't be in train and test. Bitext has no such twins, so its split is a plain stratified split.

- `check_no_shared_text` (`:85`): stops if a normalized text is in two parts.
- `nearest_same_intent`, `max_similarity_between_parts` (`:114`, `:131`): the leakage measures. An empty part stops with an error (its max would be NaN).
- `PreparedBitext`, `prepare` (`:149`, `:162`): all steps in order; **one** similarity model, fitted once on the 25,000 cleaned messages, used for removal and every check. Records the raw file's SHA-256.
- `bitext_report` (`:179`): the `bitext` section of the data report.
- `write_outputs` (`:218`): writes the CSVs and the report, with a safety stop.

```python
bad = {pair: v for pair, v in p.max_similarity_between_parts.items() if not v < threshold}
if bad:
    raise ValueError(...)
```
Each pair of parts is checked on its own (`not v < 0.9` also catches NaN, which `max()` would skip); if any fails, nothing is written.

### `scripts/02_prepare_bitext.py`

- `main`: runs `prepare`, `bitext_report`, `write_outputs` and prints a summary. Thin by design: all logic is in `src/`.

## Other changes

- `data/processed/bitext_{train,val,test}.csv`: the outputs (13,444 / 1,680 / 1,681 rows; columns `text,intent,tags`).
- `results/data_report.json`: rows per step and per intent, removed rows, threshold, seed, leakage measures, tag mix before/after, raw file SHA-256, library versions.
- `tests/`: `test_package.py` (E1), `test_labels.py` (B1), `test_similarity.py` (B2), `test_bitext.py` (B3), `test_prepare_bitext.py` (B4): 59 tests.
- `notebooks/05_m1_dedup_check.ipynb`: asserts added for every number the plan cites; marked as the pre-B3 reference.
- `notebooks/06_m1_solved_check.ipynb` (new): proves B1–B5 solved, before → after, with the committed code; one assert per criterion.
- `notebooks/07_label_similarity.ipynb` (new): which labels are confused and why; the 6-group option (B8).
- `docs/data-audit.md`: decisions log entries (B5 extended, shuffled order, same-part rule, similarity tool never a model's features, input checks, B8) with **Affects:** lines for later milestones.
- `docs/superpowers/plans/milestones.md`, spec, `docs/plan.md`, `README.md`: real numbers, status, M1.2 open questions, M3 note.
- `CLAUDE.md`: template fixes, "similarity tool is never a model's features", "every decision says where it makes a difference" (later commits on this branch also add subagent and token rules).
- `pyproject.toml` / `uv.lock`: the project is installable; pytest, nbconvert added (E1).

### Unchanged on purpose

- Swear words, "Madrid" and shortcut words ("dates changed" → cancel): kept; probe messages in the synthetic test set will measure them (B5).
- The other overlapping label pairs (prices/offers, customer service/human agent): kept, and no further merging (B8): the most confused pairs are typo-driven, and merging makes the task easier (98.4% → 99.1%) and the claim weaker. A per-group score is added in M4.
- The 0.9 threshold: kept (R1); lower thresholds cost data and only move near-leakage down a band (notebook 05 §6).
- Training data labels: not re-checked; the 266 baseline mistakes in notebook 07 are mostly misspelled key words with correct labels.

## Proof that it is done

### Acceptance criteria

| Item | Criterion (copied from milestones.md) | Done? | Proof type | Proof | Result |
|---|---|---|---|---|---|
| E1 | After a plain install, scripts and tests import the shared code; an empty test run succeeds | ✅ | unit | `test_package.py::test_package_imports_from_src`, `::test_scripts_can_import_package` | pass |
| B1 | There are exactly 24 distinct intents | ✅ | unit | `test_labels.py::test_there_are_exactly_24_distinct_intents` | 24 |
| B1 | Each of Bitext's 25 intents maps to exactly one of the 24 | ✅ | unit + integration | `::test_every_bitext_intent_maps_to_one_of_the_24`, `::test_bitext_list_matches_the_raw_file` | pass |
| B1 | `search_hotel` → `book_hotel`; `add_night` → `add_to_reservation`; all others keep their name | ✅ | unit | `::test_search_hotel_is_merged…`, `::test_add_night_is_renamed…`, `::test_all_other_intents_keep_their_name` | pass |
| B1 | An unknown intent name stops the pipeline with an error naming it | ✅ | unit | `::test_unknown_intent_stops_with_an_error_naming_it` | pass |
| B2 | Identical messages score ≥ 0.999 | ✅ | integration | `test_similarity.py::test_identical_messages_score_at_least_0_999` | pass |
| B2 | The "ad" typo sentence scores ≥ 0.9 | ✅ | integration | `::test_one_letter_typo_is_a_near_copy` | 0.903 |
| B2 | That sentence vs the shuttle question scores < 0.9 | ✅ | integration | `::test_unrelated_message_is_not_a_near_copy` | pass |
| B2 | One fit on the 25,000 relabelled, template-fixed messages, used for removal and every check | ✅ (code) | integration (indirect) | `prepare` fits once and passes `model` everywhere; breaking it fails the count tests (see below) | no dedicated test |
| B2 | Fitting again gives identical scores | ✅ | integration | `::test_fitting_twice_on_the_same_texts_gives_identical_scores` | identical |
| B3 | No `<…>` placeholder left; number fixed reported (105) | ✅ | integration | `test_bitext.py::test_no_template_placeholder_is_left_and_105_rows_were_fixed` | 105, 0 left |
| B3 | Each part keeps the split's shuffled order, not file order | ✅ | unit | `::test_split_parts_are_shuffled_not_in_file_order` | pass (real CSVs: 12,801 intent changes in 13,444 rows) |
| B3 | Within each intent, no two kept messages are ≥ 0.9 similar | ✅ | integration | `::test_no_two_kept_messages_of_the_same_intent_are_near_copies` | max < 0.9 |
| B3 | When two messages are near-copies, the one first in the file is kept | ✅ | unit | `::test_near_copies_keep_the_one_first_in_the_file` | pass; real data equals notebook 05's reference |
| B3 | Same wording, different intents: both kept | ✅ | unit | `::test_same_wording_with_different_intents_is_kept`, `::test_same_text_under_two_intents_goes_to_the_same_part` | pass |
| B3 | Stratified by intent, seed 42; no normalized text in more than one part | ✅ | unit + integration | `::test_split_is_80_10_10_within_2_per_intent`, `::test_every_intent_is_within_2…`, `::test_no_normalized_text_is_in_two_parts` | max gap 0.7 |
| B3 | Highest same-intent similarity between any two parts is < 0.9 | ✅ | integration | `::test_highest_same_intent_similarity_between_parts_is_below_0_9` | 0.8999 |
| B3 | Same input → same output, every time | ✅ | integration | `::test_prepare_twice_gives_identical_output` | identical |
| B4 | Each CSV has exactly `text, intent, tags`, in that order | ✅ | unit | `test_prepare_bitext.py::test_csvs_have_exactly_text_intent_tags` | pass |
| B4 | The report's `bitext` section contains every listed field | ✅ | integration | `::test_report_rows_at_each_step`, `::…per_intent…`, `::…settings_and_versions`, `::…leakage`, `::…tag_shares…`, `::…fingerprint` | pass |
| B4 | Stops with an error and writes nothing if a similarity between parts is ≥ 0.9 | ✅ | unit | `::test_leakage_at_0_9_or_not_a_number_stops_and_writes_nothing` (0.9, 0.95, NaN) | pass |
| B4 | Two consecutive runs produce byte-identical CSVs | ✅ | integration | `::test_two_runs_give_byte_identical_files`, `::test_committed_outputs_match_what_the_script_produces_now` | identical |
| B4 | Numbers match: 16,805 rows; 13,444 / 1,680 / 1,681 | ✅ | integration + notebook | `test_bitext.py::test_counts_match_the_verified_results`; [notebook 06](notebooks/06_m1_solved_check.ipynb) §5 asserts | exact match |
| B4 | Spec, data-audit B1 and README updated with the real numbers | ✅ | doc diff | spec §2, audit B1, README roadmap | — |

Criteria proven by a notebook rather than a test, and why a test couldn't:
- B1–B5 "solved" (book↔search errors 130 → 0, duplicates 395 → 0, near-copies 51.9% → 0%) — these are before → after comparisons against the measurements of notebooks 01, 03 and 05, with the same baseline and folds; notebook 06 asserts each one.

Items marked done in `milestones.md` in this PR: E1, B1, B2, B3, B4, R1 (every criterion above has a ✅ proof).

### Tests

- Proof tests: `uv run pytest tests/ -rs` → **59 passed, 0 skipped**
- Full suite: `uv run pytest -q -rs` → **59 passed, 0 skipped** (before this work: no test runner)
- Integration tests on real data: all `needs_bitext` tests in `test_labels.py`, `test_similarity.py`, `test_bitext.py`, `test_prepare_bitext.py`; ran with `data/raw/` present: **yes**. On a fresh clone without the download they skip.

### New tests fail when the code is broken

Done by the independent code reviewer in a temporary worktree at `88c310a`, plus one by hand.

| Test | Breakage introduced | Result with breakage |
|---|---|---|
| `test_same_wording_with_different_intents_is_kept`, `test_counts_match_the_verified_results` | near-copy removal ignores intent | failed ✅ |
| `test_leakage_at_0_9_or_not_a_number…[nan]` | safety stop `not v < 0.9` → `v >= 0.9` | failed ✅ |
| `test_split_parts_are_shuffled_not_in_file_order` | parts re-sorted into file order | failed ✅ |
| `test_fix_templates…`, `test_no_template_placeholder…` | `<statil>` fix removed | failed ✅ |
| `test_same_text_under_two_intents_goes_to_the_same_part` | twins split at random | failed ✅ |
| count tests (one-fit rule) | leakage check with a second model / fit on raw text | failed ✅ (indirectly) |
| `test_committed_outputs_match_what_the_script_produces_now` | one character changed in the committed train CSV | failed ✅ |

### Reproducible: same input → same output

| Output | Run 1 checksum | Run 2 checksum | Committed | Identical? |
|---|---|---|---|---|
| `data/processed/bitext_train.csv` | `55745fc3e711` | `55745fc3e711` | `55745fc3e711` | ✅ |
| `data/processed/bitext_val.csv` | `9da0507ae985` | `9da0507ae985` | `9da0507ae985` | ✅ |
| `data/processed/bitext_test.csv` | `749ddf6bbe20` | `749ddf6bbe20` | `749ddf6bbe20` | ✅ |
| `results/data_report.json` | `322e790536d9` | `322e790536d9` | `322e790536d9` | ✅ |
| [notebook 05](notebooks/05_m1_dedup_check.ipynb) | executed headless twice | `compare_notebook_runs.py` | — | ✅ 15 cells, 0 differences |
| [notebook 06](notebooks/06_m1_solved_check.ipynb) | executed headless twice | `compare_notebook_runs.py` | — | ✅ 22 cells, 0 differences |
| [notebook 07](notebooks/07_label_similarity.ipynb) | executed headless twice | `compare_notebook_runs.py` | — | ✅ 8 cells, 0 differences |

Raw input: `bitext_hospitality.csv`, SHA-256 `358bea7f4645…` (recorded in the report).

### Numbers that show it works

No validation or test score is used here: these are data measurements.

| Measure | Before | After | Expected (plan) | Source |
|---|---|---|---|---|
| Rows | 25,000 | 16,805 | 16,805 | `test_counts_match_the_verified_results` |
| Split | — | 13,444 / 1,680 / 1,681 | same | same test |
| Train rows per intent | 1,000 (2,000 `book_hotel`) | 405–1,261 | 405–1,261 | same test |
| Test rows with a same-intent train row ≥ 0.9 | 48.4% (random split) | 0.0% | 0.0% | `test_report_leakage`; notebook 06 §5 |
| … ≥ 0.85 / ≥ 0.8 (not solved, reported) | 65.9% / 76.2% | 40.3% / 60.8% | 40.3% / 60.8% | report; notebook 06 §5 |
| Highest same-intent similarity between parts | — | 0.8999 | < 0.9 | `test_highest_…_below_0_9` |
| Duplicates (same text, same intent) | 395 | 0 | 0 | notebook 06 §5 |
| `<…>` placeholders | 105 rows | 0 | 0 | `test_no_template_placeholder…` |
| book ↔ search baseline errors | 130 | 0 | 0 | notebook 06 §2 |
| Tagged `Z` (typos) | 50.6% | 62.6% | 62.6% | `test_report_tag_shares…`; notebook 05 §4 |

## Reviews

### ML review

Two rounds. Round 1 reviewed B3 at `630c991`; round 2 the whole branch at `c0b9c58`. Each round: my self-review (`ml-decision-review`) and an independent judge (fresh context, same instructions).

| Decision | Self-review | Agent as a judge | Disagreement? | User decision |
|---|---|---|---|---|
| Parts sorted back into file order (round 1) | caveat | **Revise** | yes: judge rated it the top issue | fixed in `a55e375`: parts keep the shuffled order |
| `<statil>` placeholder (round 1, found by code review) | missed | missed | — | fixed in `a55e375` |
| "Keep both" vs "stop if shared" (round 1) | caveat | Revise | partly | fixed in `ec84d17`: twins go to the same part |
| Similarity tool fitted on test texts too | — | caveat | — | accepted; rule written: never a model's features (`db6b1c6`) |
| Doc numbers 48.2 vs 48.4, 52 vs 51.9, 65.8 vs 65.9 | — | caveat | — | fixed in `84cbe8e`: definitions added |
| Missing **Affects:** lines; M3 full-data experiment would be scored on memory | missed | **Revise** | yes: only the judge caught M3 | fixed in `84cbe8e`: M3 scores that model on synthetic val, never Bitext val/test |
| Raw file not pinned | caveat (self) | — | — | fixed in `84cbe8e`: SHA-256 in the report |
| numpy/scipy versions (0.8999 margin) | — | caveat | judge: margin less fragile than the plan says | fixed in `84cbe8e`: versions recorded |
| M1.2: same-intent vs any-intent check | — | open | — | recorded as an open question in the M1.2 plan |
| Merge more labels (B8) | — | — | — | decided by the user: keep 24; per-group score in M4 |

### Code review

Round 1 (`630c991`) and round 2 (`c0b9c58`): code-review skill. Round 3: independent code reviewer on `main..88c310a`: **ready to merge with fixes**, no critical issues.
- Fixed: safety stop missed a NaN (`84cbe8e`); empty message / "NA" text (`db6b1c6`); empty part → NaN (`db6b1c6`); B8 numbers had no source, now notebook 07 §4 with asserts (`ea8e3ba`); no test tied the committed files to the script (`ea8e3ba`); uncited doc numbers now asserted or replaced (`ea8e3ba`); notebooks 05 and 07 had no asserts (`ea8e3ba`); test fixture copied pipeline logic (`ea8e3ba`).
- No further code review after `ea8e3ba`: those fixes changed only tests, notebooks and docs (no `src/` code); the user chose to merge without a fourth round.
- Not fixed, and why (accepted): no dedicated test for the "one fit" rule (caught indirectly by the count tests); real-data tests skip silently on a fresh clone (no CI yet); `prepare(threshold=…)` isn't carried into the report (only 0.9 is used); punctuation-only messages (none in Bitext).

## Known limitations

- **The Bitext test is not leak-free below 0.9:** 40.3% of test messages have a same-intent train message ≥ 0.85 similar (60.8% ≥ 0.8). It is a sanity check only; never describe it as leak-free.
- **10 test messages have a ≥ 0.9 train message with a different intent** (e.g. check-in vs check-out): one word, opposite meaning; not leakage.
- **Whether removing near-copies costs accuracy is not shown.** Tested in M3 (train once on full data, scored on the synthetic validation set).
- **The data shifts toward typos** (`Z` 50.6% → 62.6%) and **toward rows early in the file** (83% kept in the first quarter of each intent vs 56% in the last).
- **Intents are imbalanced** (405–1,261 training rows); consider in M3.
- **Thin margin:** the highest similarity between parts is 0.8999; library versions are recorded and the safety stop fires if it ever reaches 0.9.
- **Real-data tests skip** when `data/raw/` is missing (fresh clone). Run `scripts/01_download_data.py` first.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
