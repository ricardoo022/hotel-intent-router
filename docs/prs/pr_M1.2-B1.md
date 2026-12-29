## M1.2 · B1 · The synthetic set check

## In short

This PR adds the check that every hand-written synthetic message must pass before it can go into the validation or test set. It rejects broken rows, and it rejects messages that are too close to Bitext, to another synthetic file, or to another message in the same file. It also lists the "nearly too close" messages for a person to read, and it measures how varied each file is. No synthetic file exists yet: B2 and B3 write them, and this check is what they must pass.

| Message | Result |
|---|---|
| `I want to cancel my hotel reservation` (a Bitext sentence) | rejected: 0.93 similar to a Bitext row |
| `I want to cancel my hotel reservation Wojciechowski XQ7731` | rejected by the second pass: 0.63 plain, 0.93 once words Bitext never uses are removed |
| `i need help cancelling my hotel reservation` | passes, but listed for hand review (0.817, inside 0.8–0.9) |
| `Is the rooftop bar open to non-residents tonight?` | passes (0.35) |

## Why

The synthetic sets are the main score (B6: a bag-of-words model already gets 98.4% on the Bitext test). They are worthless if they are Bitext in disguise, or if validation and test overlap. X1 settled how to check that. B1 builds the check, so that 870 messages are checked the same way every time instead of by hand.

Plan: [`M1.2`](docs/superpowers/plans/milestones.md) · Items: B1 · Decisions: X1, B3 input checks, B1 review (2026-11-21), all in `docs/data-audit.md` · Unblocks: B2, B3

## What changed in the code

### `src/hotel_router/synthetic.py` (new)

- `load_synthetic` (`synthetic.py:47`): reads a synthetic CSV, keeping every cell as written ("NA" stays text). It rejects the first problem and names its physical file line: wrong columns, wrong field count, no letters or digits, an intent that isn't one of the 24, or a probe without an intent.
- `BitextReference` / `build_reference` (`synthetic.py:96`, `:115`): the one similarity tool, fitted on the 25,000 cleaned Bitext messages exactly as in M1.1. It is wrapped so that only `transform` is reachable and nothing can refit it. It also holds the set of words Bitext uses, deduplicated Bitext train (for the variety comparison) and the raw file's fingerprint.
- `check_against_bitext` (`synthetic.py:148`): check 1. For each message it finds the closest Bitext row of any intent, scored twice: plain, and with Bitext-unknown words removed.

```python
out["rejected"] = (out["score"] >= THRESHOLD) | (out["known_score"] >= THRESHOLD)
out["second_pass_only"] = out["rejected"] & (out["score"] < THRESHOLD)
top = out[["score", "known_score"]].max(axis=1)
out["in_review_band"] = (top >= low) & (top < high) & ~out["rejected"]
```
A message is too similar if either score is ≥ 0.9. It goes to hand review if its higher score is 0.8–0.9.

- `similar_pairs` (`synthetic.py:173`): checks 2 and 3, i.e. pairs ≥ 0.9 between two files or within one file, with both scores and a `second_pass_only` flag. Within a file, it only counts each pair once and never pairs a message with itself (`np.triu(hit, k=1)`).
- `variety` / `bitext_nearest_neighbour` (`synthetic.py:208`, `:198`): the variety rules that can be counted. These are word counts, share under 5 and over 30 words, share with a digit, openings (first 3 words) used more than twice, and the average similarity to the closest neighbour in the same file. That last figure is shown next to deduplicated Bitext train: mean, min and max over 20 random samples of the same size (seed 42).
- `synthetic_report` / `write_report` (`synthetic.py:255`, `:279`): the `synthetic` section of `results/data_report.json` (sorted keys, rounded floats). It records who wrote the messages, the threshold, the raw-file fingerprint, the seed, the library versions, every check per file, and `passed`. Other report sections are kept.

### `scripts/03_check_synthetic.py` (new)

- `main`: checks whichever of the four synthetic files exist and always writes the report. It exits with code 1 if any check fails or if there are no files.

## Other changes

- `tests/test_synthetic.py`: 31 new tests (unit tests on a tiny reference, plus real-Bitext tests and script tests).
- `pyproject.toml`: pytest always prints why a test was skipped (`-rs`), so a green run can't hide unproven real-data checks.
- `docs/data-audit.md`: entry "B1 review: hand-review band and variety bar", with an **Affects:** line.
- `docs/superpowers/plans/milestones.md`: item statuses; B1 acceptance gains the two agreed additions (report on failure, variety measures) and the band/pool changes; B1 marked done.
- `docs/reviews/m1.2-b1.md`: the three reviews, decisions and outcomes.
- `CLAUDE.md`: "one item at a time"; step 7b (commit only after the reviews and the full suite pass); full reviews go in `docs/reviews/`, and the chat gets one finding per message.

### Unchanged on purpose

- `similarity.py`, `bitext.py`, Bitext CSVs, the `bitext` report section — B1 must not move M1.1's numbers (acceptance criterion).
- Normalization (ø, ł → space) — X1 decided no change.
- Threshold 0.9 — set in M1.1; the review band is only for hand reading.
- `written_by` is hard-coded as `claude-opus-5-5` — the plan asks for this field, and the files are written by hand (review finding 8, kept).

## Proof that it is done

### Acceptance criteria

| Item | Criterion (copied from milestones.md) | Done? | Proof type | Proof | Result |
|---|---|---|---|---|---|
| B1 | A file with an empty message or an intent that is not one of the 24 (and not empty) is rejected with a message naming the row; a probe with an empty intent is rejected (probes always have a real intent). | ✅ | unit | `test_empty_message_is_rejected_naming_the_line`, `test_unknown_intent_is_rejected_naming_the_line`, `test_probe_with_empty_intent_is_rejected`, `test_message_without_letters_or_digits_is_rejected`, `test_lines_are_physical_lines_despite_blank_lines_and_multiline_messages`, `test_row_with_missing_field_is_rejected_naming_the_line` | pass |
| B1 | A message ≥ 0.9 similar to Bitext (all 25,000 cleaned rows, any intent: X1), to a message in another synthetic file, or to another message in the same file is reported by row, with its closest match and score. "Similar" means either the plain score or the score with every word Bitext never uses removed (X1 second pass, all three checks). | ✅ | integration + unit | `test_real_reference_is_the_25000_cleaned_rows_and_finds_a_bitext_row`, `test_padded_bitext_sentence_is_rejected_by_second_pass_only`, `test_name_swapped_twins_within_a_file_are_found`, `test_bitext_copy_under_another_label_is_rejected`, `test_between_files_reports_both_lines` | padded: 0.63 plain / 0.93 second pass; twins: 0.81 / 1.00 |
| B1 | Every message rejected only by the second pass is listed with both scores, so wrongful rejections (distinguishing word not in Bitext) can be seen and settled. | ✅ | integration | `test_padded_bitext_sentence_is_rejected_by_second_pass_only`, `test_name_swapped_twins_within_a_file_are_found` (pair flag) | pass |
| B1 | Every message whose closest Bitext row is 0.8–0.9 (plain or second-pass score) is listed with that row, for the hand review in B2/B3. | ✅ | integration | `test_review_band_lists_plain_and_second_pass_scores_between_0_8_and_0_9` | 0.817 and 0.69/0.87 listed; 0.724, 0.685 and 0.924 not |
| B1 | It uses the one fitted similarity tool; refitting is not possible from the script. | ✅ | unit + integration | `test_reference_exposes_no_way_to_refit`, `test_real_reference_is_the_25000_cleaned_rows_and_finds_a_bitext_row` | 25,000 rows, no `fit` reachable |
| B1 | Run twice on the same files, the report is identical. | ✅ | integration + unit | `test_script_twice_gives_identical_report_and_exit_code`, `test_report_is_identical_when_run_twice` | byte-identical |
| B1 | Bitext outputs and their tests are unchanged. | ✅ | integration | full suite (59 earlier tests unchanged and passing); `git diff main -- data src/hotel_router/bitext.py src/hotel_router/similarity.py` empty | pass |
| B1 | If any check fails, the report is still written (with every failing row) and the script ends with an error. | ✅ | integration + unit | `test_script_exits_with_error_but_writes_report_on_failure`, `test_report_lists_failures_and_fails` | exit 1, `passed: false` |
| B1 | It also measures the variety rules that can be counted (…), so B2 and B3 are measured the same way. | ✅ | unit + integration | `test_variety_counts_lengths_numbers_and_openings`, `test_variety_flags_an_opening_used_three_times`, `test_nearest_neighbour_is_never_the_message_itself`, `test_bitext_figure_uses_random_samples_of_the_variety_pool` | pass |

No criterion needed a notebook. Items marked done in `milestones.md` in this PR: B1.

### Tests

- Proof tests: `uv run pytest tests/test_synthetic.py -rs` → 31 passed, 0 skipped
- Full suite: `uv run pytest -q -rs` → 90 passed, 0 skipped (before this work: 59 passed)
- Integration tests on real data: the 7 `needs_bitext` tests; ran with `data/raw/` present: yes

### New tests fail when the code is broken

| Breakage introduced | Result with breakage |
|---|---|
| Line number offset `+2` → `+1` | failed ✅ (code reviewer) |
| No second pass in the Bitext check | failed ✅ (2 tests) |
| No second pass in the pair check | failed ✅ (code reviewer) |
| Self-pairs allowed (`triu` removed) | failed ✅ (code reviewer) |
| Intent validation off | failed ✅ (code reviewer) |
| Unseeded sample | failed ✅ (code reviewer) |
| Neighbour diagonal removed | failed ✅ (after fix; survived before) |
| Review band widened to 0.7 | failed ✅ (after fix; survived before) |
| Review band on plain score only | failed ✅ |
| Random sample replaced by the first n rows | failed ✅ (after fix; survived before) |
| `!!!` allowed as a message | failed ✅ (2 tests) |

### Reproducible: same input → same output

| Output | Proof | Identical? |
|---|---|---|
| `results/data_report.json` → `synthetic` section | `test_script_twice_gives_identical_report_and_exit_code` runs the real script twice and compares bytes | ✅ |

The repo's `results/data_report.json` is not written in this PR: there are no synthetic files yet.

### Numbers that show it works

| Measure | Value | Source |
|---|---|---|
| Variety bar, 290-message sample: 25,000 cleaned vs deduplicated train | 0.632 vs 0.556 | self-review run (why the pool is dedup train) |
| X1 padded example, plain → second pass | 0.63 → 0.93 | `test_padded_bitext_sentence_is_rejected_by_second_pass_only` |

## Reviews

### ML review

| Decision | Self-review | Agent as a judge | Disagreement? | User decision |
|---|---|---|---|---|
| Scope: all 25,000 rows, any intent | Accept | Accept | no | kept |
| Second pass on all three checks | Accept | Accept with caveats (pair flag, untested listing) | no | fixed: pair flag, tests |
| 0.8–0.9 band on the plain score | Accept (X1 wording) | Add second-pass score | **yes** | fixed: either score |
| Variety comparison figure | Caveat: pool too easy | Caveat: one seed is noisy | no (they combine) | fixed: dedup train, 20 samples |
| Reproducibility | Caveat: no fingerprint or versions | Accept | no | fixed: fingerprint, seed, versions |

### Code review

Independent reviewer (`code-reviewer`, sonnet) on `main..6ce6e62`: "with fixes". Fixed in the second commit: physical line numbers, messages with no letters or digits, skip reasons shown, tests for the 3 surviving breakages, wrong-field-count rows. Not fixed (user decision): `written_by` stays hard-coded, because the plan requires the field. **No second code review was run on the fixes**: the user chose to go straight to the PR. The fixes were checked in the main session by re-running the breakages (table above).

Full findings: [`docs/reviews/m1.2-b1.md`](docs/reviews/m1.2-b1.md).

## Known limitations

- The check is a floor, not a guarantee. X1 showed Bitext-style text passing at 0.89. Hand review of the 0.8–0.9 band (B2/B3) is the mitigation.
- The second pass wrongly rejects pairs whose only difference is a word Bitext never uses ("sauna" vs "kayak" → 1.000). Every second-pass-only rejection is listed, to be settled by hand.
- Only digits are counted for "contains a number, date, time, name…". Dates in words, names, tones and typos are checked by hand in B2/B3.
- Real-data proofs need `data/raw/` (not in git). Without it they skip, and pytest now says so.
- The fixes had no independent second code review (see above).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
