# Milestone Plans

All implementation plans live in this one file, one section per milestone, written with the `writing-plans` skill when we start that milestone. **Plans contain no code**: they state outcomes, items and acceptance criteria; code is written in the Build step (see `CLAUDE.md`, workflow step 5). Build each plan one item at a time (workflow steps 5–8), checking in with the user after each item.

Milestone goals and "done when" checks: [docs/plan.md](../../plan.md#5-milestones).

| Milestone | Plan | Status |
|---|---|---|
| M1.1 Clean + split Bitext | [below](#m11--clean--split-bitext) | done; merged in PR #1 |
| M1.2 Synthetic validation + test sets | [below](#m12--synthetic-validation--test-sets) | X1 done (decisions in audit 2026-11-21); B1 done (check script, `docs/prs/pr_M1.2-B1.md`); E1 done (23 intents, PR #5); B2 done (validation set, `docs/prs/pr_M1.2-B2.md`); B3 done (test set 430 + 100 off-list, 30 probes, blind check 112/114), reviews done (`docs/reviews/m1.2-b3.md`); merged in PR #7 |
| M2 Baseline | [below](#m2--baseline) | done; B1 merged in PR #15, reviews in `docs/reviews/m2-b1.md` (bar, trained on Bitext only: synthetic val accuracy 40.0%, macro-F1 0.402, off-list AUROC 0.540 (rough, n=50), probes 7/18; Bitext val 98.7%, sanity only); next: M3 plan |
| M3 DistilBERT | [below](#m3--distilbert) | B1 done; merged in PR #26 (reviews in `docs/reviews/m3-b1.md`). Seed 42 only (layer-1 result provisional until the X1 seeds), Bitext only: synthetic val accuracy 54.8%, macro-F1 0.527 (baseline 0.402, McNemar p = 1.7e-05), off-list AUROC 0.672 (rough, n=50), probes 10/18; Bitext val 100%, sanity only; rerun: same intent on 1,978/1,978 rows. E1 done; merged in PR #31 (reviews in `docs/reviews/m3-e1.md`): the LLM got 230 of 230 (macro-F1 1.000, gap 47.3 points, "miss"; $0.247, median 2.81 s a call; messages written by Claude from the definitions the LLM got). B2 done; merged in PR #35: combined data, DistilBERT 0.842 vs baseline 0.627 at seed 42, gap 15.8 points ("miss"). X1 done; merged in PR #38: 5 seeds, layer 1 passes in both rows on all seeds (Bitext only 0.530 ± 0.022, Bitext + new data 0.838 ± 0.007); M4 uses Bitext + new data, seed 42. X2 not built; left open, it does not block M5 |
| M4 Calibrate + evaluate | [below](#m4--calibrate--evaluate) | plan written (PR #36); X1 done; merged in PR #39: change missed 2, wrongly picked 3; cancel missed 2, wrongly picked 4 of 10 gold each; 6 of 7 wrong picks are off-list housekeeping, noise or repair requests, two at confidence 0.96–0.99 (`results/m4_x1_weak_intents.json`). B1 done; merged in PR #40 (reviews in `docs/reviews/m4-b1.md`): T = 1.037 (val ECE 0.045 → 0.042, in-sample, no detectable change; routing identical without T); keep-95% thresholds DistilBERT 0.4396, baseline 0.0859; off-list caught on val 11/50 (22%) and 5/50 (10%); both X1 housekeeping picks pass the threshold (`results/m4_thresholds.json`). B2 done; merged in PR #41. E1 done; merged in PR #44: test macro-F1 DistilBERT 0.773, baseline 0.517, LLM 0.993; off-list AUROC 0.720 (target 0.8 missed) (`results/m4_metrics.json`). R1 (report) not written |
| M5 Deploy | [below](#m5--deploy) | plan written 2026-12-16; B1 done (PR #50: ONNX 280/280 same intent, largest confidence gap 3.6e-06, p95 8.3 ms on one Apple M4 thread; `results/m5_latency.json`); B2 done; merged in PR #52 (reviews in `docs/reviews/m5-b2.md`): the Docker service gives the same intent as B1 on 280/280, model time about 9 to 13 ms median across runs (`results/m5_b2_service_latency.json`). M5 done; next: check the M7 plan with Ricardo |
| M6 Story | — | dropped 2026-12-16 |
| M7 LangGraph router | [below](#m7--langgraph-router-with-an-llm-backup) | draft, updated 2026-12-20: compares model only, LLM only and hybrid in one app (E1, X1, B3, B4, X2); X1 takes the highest cut-off that meets both validation limits. B3 built before E1 and X1; merged in PRs #55, #56, #57, #58 and #62 (reviews in `docs/reviews/m7-b3.md`, `m7-b3b.md`, `m7-b3c.md`, `m7-b3d.md`), with a provisional prompt and cut-off (0.90); B3's last criterion met in PR #62 (merged): replay on E1's saved answers with the model live in Docker 280 of 280 for model only, LLM only and the hybrid at 0.90, with `HYBRID_CUTOFF`. E1 merged in PR #60: 230 of 230 in-list right, 50 of 50 off-list caught (may be too good, see the end of this row). X1 merged (PR #61): cut-off frozen at 0.90 on 2026-12-20, 225 of 230 right, 74 of 230 sent (limit 76), 36 of 50 off-list caught (`results/m7_cutoff.json`). Both off-list numbers may be too good: the prompt writer had seen the off-list kinds (audit, M7 X1). B4 built in draft PR: AI-written messages frozen (200 in-list, 50 off-list, 25 of each group; 16 profiles max 19; Opus label agreement 303/310). Next: X2 |

**Definition of Done (every item):** tests for the item exist and pass · outputs reproducible with seed 42 (same inputs → identical files; exception: M3 training reruns on MPS, ≥ 99% same predictions, see M3) · real output shown to the user · docs updated where numbers or decisions changed · if the item involves an ML decision: `ml-decision-review` done and agent-as-judge before the PR.

---

## M1 · Data ready

Design: [M1 data design](../specs/2026-11-20-m1-data-design.md) · [data audit](../../data-audit.md) · [labelling guide](../../labelling-guide.md)

### M1.1 · Clean + split Bitext

**Goal.** Turn the raw Bitext file into training, validation and test sets with our 24 intents (23 since M1.2 E1), where no test message is ≥ 0.9 similar to a training message of the same intent. Without this, the Bitext score measures memory, not understanding (data-audit B1: 48.2% of test rows had a near-copy in train under a random split, notebook 01 with 25 intents; 48.4% with our 24 intents and the committed tool).

**What this does not achieve.** Near-leakage just below 0.9 remains: with our split, 40.3% of test messages still have a same-intent training message ≥ 0.85 similar, and 60.8% one ≥ 0.8; many of those pairs are clearly the same message ("I need a parking place at the hotel i wanna make a reservation for it" vs "I need a fucking parking place at the hotel, I'd like to make a reservation for it", 0.896, notebook 05 §3). Accepted because the Bitext test is only a sanity check (B6); the Bitext test must **never be described as leak-free**. *(ml-decision-review of M1.1, 2026-11-20; proven in notebook 05, §3.)*

**Success measure.**
- No message in validation or test is ≥ 0.9 similar to a training message of the same intent.
- For every intent, the number of messages in each part is within ±2 of its 80/10/10 target.
- Remaining near-leakage is measured and reported, not judged: the share of test messages whose closest same-intent training message is ≥ 0.85 and ≥ 0.8 similar, for a random split of the raw data and for our split.
- Running the pipeline twice gives identical files.

**In scope:** relabelling to 24 intents, the template fixes (`<statio>`, `<statil>`), near-copy removal, the split, a report of what each step removed.
**Out of scope:** the synthetic sets (M1.2), any change to swear words, "Madrid" or shortcut words (kept on purpose, B5), training.

**Inputs:** `data/raw/bitext/bitext_hospitality.csv` (from `scripts/01_download_data.py`); decisions B1–B5 in the data audit.

**Outputs (interface for M2/M3):**
- `data/processed/bitext_train.csv`, `bitext_val.csv`, `bitext_test.csv` with columns `text, intent, tags`.
- `results/data_report.json`, key `bitext`: row counts per step and per intent, rows removed by each step, threshold, seed, and the leakage check results.

#### Items

**E1 · Enabler: make the project testable** · S · ✅ done (`d820015`)
- **What:** the shared code in `src/hotel_router/` is installed as a package with the project, and a test runner is set up.
- **Unblocks:** B1, B2, B3.
- **Acceptance:** after a plain install of the project, scripts and tests import the shared code; an empty test run succeeds.

**B1 · Build: the 24 intents and the relabel map** · S · ✅ done (`1cb91fc`) · solved: [notebook 06](../../../notebooks/06_m1_solved_check.ipynb) §2–3 (book↔search errors 130 → 0)
- **What:** the list of our 24 intents and the mapping from Bitext's 25.
- **Why:** decisions B3 (merge `search_hotel` into `book_hotel`) and B4 (rename `add_night` to `add_to_reservation`).
- **Who uses it:** every later step that reads or predicts an intent.
- **Acceptance:**
  - There are exactly 24 distinct intents.
  - Each of Bitext's 25 intents maps to exactly one of the 24.
  - `search_hotel` becomes `book_hotel`; `add_night` becomes `add_to_reservation`; all others keep their name.
  - An intent name that isn't known stops the pipeline with an error naming it. *(Beyond the spec: protects against a changed source file.)*

**B2 · Build: near-copy similarity** · S · ✅ done (`04d9beb`) · verified: [notebook 06](../../../notebooks/06_m1_solved_check.ipynb) §4 (matches notebook 01)
- **What:** a way to score how similar two messages are, robust to typos: character 3–5-gram TF-IDF on normalized text, cosine similarity, threshold 0.9. Normalized = lowercase; every character that isn't a letter or digit becomes a space; repeated spaces collapse to one (word boundaries are kept, as in notebook 01 where 0.9 was chosen).
- **Why:** decision B1; also reused in M1.2 to check the synthetic sets against Bitext.
- **Who uses it:** B3, M1.2.
- **Acceptance:**
  - Identical messages score ≥ 0.999.
  - "I'd like to add a person to my reservation, can I get some help?" vs the same sentence with "ad" scores ≥ 0.9.
  - That sentence vs "What time does the shuttle to the airport leave?" scores < 0.9.
  - The similarity model is fitted on the 25,000 Bitext messages after relabelling and the template fixes, and that one fit is used for removing near-copies and for every leakage check in M1.1. (Fitting on different texts shifts scores around 0.9: in the prototype, two different fits made the check fail at 0.91.)
  - Fitting again on the same 25,000 messages with the same settings gives identical scores, so M1.2 can rebuild exactly the same model. M1.2 fits on Bitext only, never on synthetic messages.

**B3 · Build: clean and split** · M · ✅ done (`630c991`, review fixes `a55e375`, `ec84d17`, `db6b1c6`; second review pending) · solved: [notebook 06](../../../notebooks/06_m1_solved_check.ipynb) §5 (B1 at 0.9, B2, B5; matches notebook 05)
- **What:** load the raw file keeping only `text`, `intent` and `tags`; relabel to the 24 intents; replace `<statio>` and `<statil>` with `station`; remove near-copies; split 80/10/10. Relabelling happens **before** near-copy removal, so former `search_hotel` and `book_hotel` copies are compared with each other.
- **Why:** decisions B1, B2, B5.
- **Who uses it:** B4.
- **Acceptance:**
  - No `<...>` placeholder left anywhere; the number of messages fixed is reported (105: 104 `<statio>`, 1 `<statil>`).
  - Each part keeps the split's shuffled order, not file order (the raw file is grouped by intent). *(Added after the B3 review.)*
  - Within each intent, no two kept messages are ≥ 0.9 similar.
  - When two messages are near-copies, the one that comes first in the original file is kept.
  - Messages with the same wording but different intents (e.g. check-in vs check-out) are both kept.
  - Split is stratified by intent with seed 42; no normalized text appears in more than one part.
  - Highest same-intent similarity between any two parts is < 0.9.
  - Same input → same output, every time.

**B4 · Build: preparation script, report and docs** · S · ✅ done (numbers match the verified results exactly)
- **What:** `scripts/02_prepare_bitext.py` runs B3 end to end, writes the three CSVs and the `bitext` section of the data report, and prints a short summary.
- **Why:** M2 and M3 need fixed files; the report makes every removal visible.
- **Who uses it:** M2, M3, the post (data section).
- **Acceptance:**
  - Each CSV has exactly the columns `text, intent, tags`, in that order.
  - The report's `bitext` section contains: rows at each step (raw, after template fixes, after near-copy removal), rows removed per step, rows per intent per part, threshold, seed, highest same-intent similarity between each pair of parts, the ≥ 0.85 and ≥ 0.8 leakage shares for a random split vs our split, the share of each Bitext tag before and after near-copy removal, and the versions of Python, pandas and scikit-learn.
  - The script stops with an error, and writes nothing, if any same-intent similarity between parts is ≥ 0.9. *(Beyond the spec: a safety stop.)*
  - Two consecutive runs in the locked environment (`uv.lock`) produce byte-identical CSVs.
  - These numbers match the verified results exactly: 16,805 rows after near-copy removal; split 13,444 / 1,680 / 1,681. Any difference is shown to the user and reviewed before continuing.
  - The spec (section 2, expected result), data-audit B1 and the README roadmap (beyond the spec) are updated with the real numbers.

**R1 · Review: ml-decision-review of M1.1** · ✅ done (`f00206c`)
- Findings proven in [notebook 05](../../../notebooks/05_m1_dedup_check.ipynb); plan, audit and spec corrected; decision: keep 0.9, accepted with caveats.

#### Order and dependencies

E1 → B1 and B2 (independent of each other) → B3 → B4.

#### Risks and assumptions

- **Not yet shown: whether removing near-copies costs accuracy.** The earlier check (notebook 03 era, terminal script) used a *different* dedup method (one row per connected group), the baseline only, and 270 draft NLU++ messages, too few to rule out a few points of difference (Card et al. 2020). It is not counted as evidence. The test is the M3 experiment (train DistilBERT once on full data).
- **Result depends on file order, and it is not neutral.** "Keep the first" is deterministic but arbitrary: 83% of messages in the first quarter of each intent's block in the file survive, vs 56% in the last quarter (notebook 05, §5). Accepted: reproducible, and the kept message is a valid example either way.
- **Dedup changes the data mix toward typos.** Messages tagged `Z` ("Errors and Typos" per the Bitext dataset card) go from 50.6% (raw) to 62.6% (after dedup); every other tag moves by less than 3 points (notebook 05, §4). Typo-heavy messages are less similar to anything, so they survive more often. The training data is therefore noisier than raw Bitext. The tag mix before/after is recorded in the report (B4).
- **Intents are no longer balanced** after dedup and the merge (train 405 to 1,261 per intent; `book_hotel` doubled by the merge). To be considered when training in M3.
- **Why 0.9 and not lower (a judgement).** Every threshold leaves a band of near-copies just below it, because Bitext is a continuum of template variants with no natural cut-off. Measured with this greedy rule (notebook 05, §6):

  | Threshold | Messages kept | Train per intent | Test with same-intent train message ≥ 0.85 / ≥ 0.8 | Tagged `Z` |
  |---|---|---|---|---|
  | **0.9 (chosen)** | 16,805 | 405–1,261 | 40.3% / 60.8% | 62.6% |
  | 0.85 | 13,121 | 302–999 | 0.0% / 42.7% | 70.5% |
  | 0.8 | 10,356 | 236–781 | 0.0% / 0.0% | 77.8% |

  Lower thresholds cost a fifth to two-fifths of the data and skew it further toward typos, while near-leakage only moves down one band. Since the Bitext test is a sanity check (B6), 0.9 is kept. (The earlier argument "at 0.85 unrelated messages chain together" applied to connected-group clustering in notebook 01, not to this greedy rule.)
- **Thin margin.** The highest same-intent similarity across parts is 0.8999. A library or floating-point change could push it to 0.9 and trigger the safety stop; library versions are recorded in the report for that reason.
- **The leakage check passes by design** (near-copies are removed over the whole dataset before splitting), so it confirms the code, not the benefit. The ≥ 0.85 / ≥ 0.8 shares for random vs our split are what show the benefit and what remains.
- **The NLU++ "draft clean" messages** (63.0% baseline accuracy) were used as evidence for the dedup decision; they must not be reused as a final test set.

#### Verified results (2026-11-20)

Source: [notebook 05](../../../notebooks/05_m1_dedup_check.ipynb), using the committed B1/B2 code with a reference implementation of the B3 rule. B4 must reproduce these numbers. (An earlier prototype used `min_df=1` and gave 16,879 / 13,503 / 1,688 / 1,688; those numbers are superseded.)

- 25,000 raw → **16,805** after near-copy removal (8,195 removed). Higher than the notebook estimate (14,107) because a message is only removed when it is close to one already *kept*, so chains don't merge.
- Split: **13,444 / 1,680 / 1,681**.
- Train messages per intent: 405 (`redeem_points`) to 1,261 (`book_hotel`, merged).
- Highest same-intent similarity across parts: 0.8999 (below 0.9).
- Test messages with a same-intent training message ≥ 0.9 / ≥ 0.85 / ≥ 0.8: random split 48.4% / 65.8% / 76.2% (65.9% at ≥ 0.85 after the `<statil>` fix, in the data report); our split 0.0% / 40.3% / 60.8%.
- Tagged `Z`: 50.6% raw → 62.6% after dedup.

---

### M1.2 · Synthetic validation + test sets

**Goal.** Build the two sets the small model is really scored on: a validation set (to choose the confidence threshold and calibrate) and a test set (the main score, touched once in M4). They must contain what Bitext lacks (numbers, dates, names, long and indirect messages, off-list requests) and must not be Bitext in disguise. Without them the only score is the Bitext test, which a bag-of-words baseline already gets 98.4% on (B6).

**Success measure.**
- Validation: 230 in-list (10 per intent) + 50 off-list, plus about 15 probes in their own file. Test: 430 in-list + 100 off-list, plus about 30 probes in their own file (460 in-list in total, 20 per intent). Sizes follow 23 intents (E1; same count per intent, decided 2026-11-23).
- No synthetic message is ≥ 0.9 similar to a Bitext row (scope set by X1), no validation message is ≥ 0.9 similar to a test message, and no two messages within a set are ≥ 0.9 similar.
- Labels are written by Claude against the labelling guide; a blind check on 50 messages per set by a fresh agent (which sees only the guide and the messages) gives an agreement rate, reported with every disagreement.
- The share of messages whose closest Bitext row is 0.8–0.9 similar is reported, not judged, next to the Bitext test's own figure (60.1% at ≥ 0.8 against train, `data_report.json` after E1; 60.8% on 24 intents, notebook 05) as a reference (caveat 2 of the 2026-11-21 review).

**In scope:** settling the two open questions on the similarity check, the list of shortcut words the probes test, a check script, writing both sets and their probes, the blind label check, a report section.
**Out of scope:** scoring any model on these sets (M2–M4), the LLM comparison (outside this repo), any change to Bitext train/val/test or to the labelling guide's intent definitions (boundary fixes found in review are logged in the audit first).

**Inputs:** M1.1 outputs; the fitted similarity tool (B2, for checks only, never as model features); the labelling guide (intents, off-list kinds, test set spec, variety rules); audit decisions B3 (same text under two intents), B3 input checks, B5 (probes), B7 (what Bitext lacks), B8 (typo'd key words) and the 2026-11-21 synthetic-sets review.

**Outputs (interface for M2–M4):**
- `data/processed/synthetic_val.csv`, `synthetic_val_probes.csv`, `synthetic_test.csv` and `synthetic_test_probes.csv`, with columns `text, intent` plus one notes column (sets: `off_list_kind`, filled only on off-list rows; probes: `shortcut`, the word the probe tests; audit 2026-11-21): `intent` empty means off-list. M2–M4 read only `text` and `intent`; the notes column is never a model input. Validation probes may be used in M3 to find and fix shortcuts in training; test probes are part of the test: scored once in M4, together with the test, and reported on their own.
- The files are written by hand, not generated by code, so the files in git are the source; only the check and its report must be reproducible. Each set also has a hand-written review record (`synthetic_val_review.json`, `synthetic_test_review.json`: blind-check result and hand-review counts), which the check validates and copies into the report.
- `results/data_report.json`, new key `synthetic`: who wrote the messages (`claude-opus-5-5`), counts per file and per intent, off-list counts, results of every check, closest-Bitext-similarity bands, the shortcut each probe tests, the blind label check result.
- The check is run by `scripts/03_check_synthetic.py` (name from the M1 spec).

#### Items

**X1 · Experiment: how the similarity check treats synthetic messages** · S · timebox half a day · ✅ done (PR #2, notebook 08)
- **Question:** (a) should the check against Bitext compare with rows of the same intent only, or with all rows? (b) how much do letter chunks the tool never saw (new names, dates, room numbers) and the removal of letters like "ø" or "ł" change the similarity of a message?
- **Hypothesis:** (a) all-intent rejects only a few more messages than same-intent, and the extra ones are Bitext phrasings under another label, which we want to reject anyway; wrong if all-intent rejects many messages that are clearly different requests. (b) unseen chunks push similarity up, so the check rejects more than it should, but rarely enough to matter; wrong if more than about 1 in 10 hand-written different messages crosses 0.9.
- **Method:** a new notebook (08) with about 50 draft messages written for the experiment and thrown away after (not reused in either set): compare same-intent vs all-intent results, compare each message with and without its names/numbers, and show the "ø"/"ł" cases. Real examples next to every number.
- **Also:** the list of shortcut words the probes will test, taken from Bitext train (words or phrases that appear in only one intent, e.g. "dates changed" in cancel; B5), with counts, so probes test real shortcuts and not guesses.
- **Decision it produces:** the scope of check 1 (same intent or all), whether normalization needs a change for synthetic text, and the shortcut list. Logged in the audit with an **Affects:** line. If normalization changes, M1.1's numbers must not move (they are tested).
- **Done 2026-11-21:** notebook 08; decisions in the audit (entry "X1: how the synthetic check works"); PR #2.

**B1 · Build: the synthetic set check** · M · needs X1 · ✅ done ([PR description](../../prs/pr_M1.2-B1.md))
- **What:** the check script and the shared code behind it. It reads a synthetic file, applies the same input checks as Bitext, runs the three similarity checks and writes the `synthetic` report section.
- **Why:** both sets must pass the same checks, run the same way every time; checking by hand doesn't scale to 870 messages.
- **Who uses it:** B2, B3; M4 relies on its report.
- **Acceptance:**
  - A file with an empty message or an intent that is not one of the 24 (and not empty) is rejected with a message naming the row; a probe with an empty intent is rejected (probes always have a real intent).
  - A message ≥ 0.9 similar to Bitext (all 25,000 cleaned rows, any intent: X1), to a message in another synthetic file, or to another message in the same file is reported by row, with its closest match and score. "Similar" means either the plain score or the score with every word Bitext never uses removed (X1 second pass, all three checks).
  - Every message rejected only by the second pass is listed with both scores, so wrongful rejections (distinguishing word not in Bitext) can be seen and settled.
  - Every message whose closest Bitext row is 0.8–0.9 (plain or second-pass score, B1 review 2026-11-21) is listed with that row, for the hand review in B2/B3.
  - It uses the one fitted similarity tool; refitting is not possible from the script.
  - Run twice on the same files, the report is identical.
  - Bitext outputs and their tests are unchanged.
  - If any check fails, the report is still written (with every failing row) and the script ends with an error (decided 2026-11-21).
  - It also measures the variety rules that can be counted (message lengths, share with a number, openings used more than twice, average similarity to the closest neighbour in the same file next to the same figure for deduplicated Bitext train: mean, min and max over 20 equal-size random samples, seed 42; B1 review 2026-11-21), so B2 and B3 are measured the same way (decided 2026-11-21). Names, tones and typos are checked by hand.

**E1 · Enabler: merge `add_to_reservation` into `change_hotel_reservation`** · S · found during B2 · ✅ done ([PR description](../../prs/pr_M1.2-E1.md))
- **What:** 23 intents instead of 24. Bitext `add_night` rows become `change_hotel_reservation`; the Bitext pipeline is re-run, so the two are now compared by near-copy removal; measured, 0 extra rows were removed and only per-intent counts and split membership moved (audit 2026-11-21).
- **Why:** the B2 blind check showed extensions read as both; the user decided the boundary is not worth keeping.
- **Who uses it:** B2, B3, M2–M6.
- **Acceptance:**
  - The label map gives exactly 23 intents and maps `add_night` to `change_hotel_reservation`; tested.
  - The Bitext outputs are rebuilt, run twice byte-identical, and every count test holds the new measured values; the old and new counts are both stated in the PR.
  - The guide, plan, spec, CLAUDE.md and README say 23 intents; the guide's `change_hotel_reservation` row includes adding nights, guests, beds or rooms.
  - Notebooks 05–08 are marked as frozen evidence taken on 24 intents and are not re-run (decided 2026-11-21); figures used from now on come from `data_report.json`.

**B2 · Build: the synthetic validation set** · M · needs B1 · ✅ done ([PR description](../../prs/pr_M1.2-B2.md))
- **What:** `synthetic_val.csv` (230 in-list, 10 per intent, + 50 off-list) and `synthetic_val_probes.csv` (about 15), messages and labels written by Claude in the working session.
- **Why:** M4 chooses the confidence threshold and fits calibration on it; M3 scores the full-data experiment on it (never on Bitext val/test).
- **Who uses it:** M2, M3 (including the validation probes, to find shortcuts to fix in training), M4.
- **Acceptance:**
  - Counts exactly as above; every in-list label is one of the 23.
  - Passes every B1 check.
  - Variety rules met and measured: messages range from under 5 words to over 30; at least a third contain a number, date, time, name, room number or price; tones and typos are present; no opening (first three words) is used by more than 2 messages; the average similarity of each message to its closest neighbour in the same set is reported next to the same figure for Bitext, and must be lower than Bitext's (as different as possible, decided 2026-11-21).
  - Off-list messages cover at least 6 of the off-list kinds in the guide.
  - About 15 probes, built on the X1 shortcut list.
  - Blind label check: a fresh agent (haiku, launched after asking) labels 50 random messages using only the guide, without seeing Claude's labels; the agreement rate and every disagreement are in the report; each disagreement is settled against the guide and any unclear boundary goes to the audit. This is recorded (hand-written review file tied to the set by its hash), not re-derived by code.
  - The report gives the share of messages with closest Bitext row 0.8–0.9. Every one of them is read by hand and rewritten if it reads like Bitext (X1: Bitext-style text passes at 0.89); the number rewritten is in the report.

**B3 · Build: the synthetic test set and probes** · M · needs B2 accepted · built and reviewed, PR open ([PR description](../../prs/pr_M1.2-B3.md))
- **What:** `synthetic_test.csv` (430 in-list + 100 off-list) and `synthetic_test_probes.csv` (about 30), written in a separate batch after validation is accepted. Together: 20 in-list per intent.
- **Why:** the main reported score (M4) and the probe results that decide whether shortcut words need fixing (B5).
- **Who uses it:** M4 only. No model is scored on it before M4, and nothing is tuned after looking at it. Sessions that build models (M2, M3) never open the test or test-probe files, and their content is not pasted into those sessions: the writer knows the test, and that knowledge must not steer training choices (Lones §3.1, §4.5).
- **Acceptance:**
  - Everything in B2's acceptance, with test counts.
  - About 30 probes in `synthetic_test_probes.csv`, built on the X1 shortcut list: shortcut words used with another intent (B5), including typo'd key words (B8), each labelled with its real intent. Probes reuse Bitext words on purpose, so more of them may be rejected at 0.9: write extra.
  - Off-list messages use, where possible, kinds not used in validation; the report lists the kinds per set.
  - No test or test-probe message ≥ 0.9 similar to a validation or validation-probe message, or to each other.
  - B3's review before its PR also looks at both sets side by side (counts, off-list kinds, cross-set similarity), since there is no separate review item at the end.

#### Order and dependencies

X1 → B1 → B2 → B3. Each item gets its own review before its PR (per `CLAUDE.md`), so there is no separate review item (R1 removed 2026-11-21). B3 starts only after the user has accepted B2, so lessons from the validation review (e.g. a boundary that was unclear) reach the test set and not the other way round.

#### Risks and assumptions

- **Easier than real guests.** The writer tends to produce clear, typical messages; that flatters every model, DistilBERT included. Mitigation: variety rules measured in B2/B3. Not fully removable; the post says "synthetic hotel messages" (audit 2026-11-21).
- **Bitext style below 0.9.** The writer has seen Bitext; the 0.8–0.9 share is reported so a reader can judge. X1 showed 3 of 9 Bitext-style drafts passing at 0.890–0.896 and that the second pass is a floor, not a guarantee (misses at 0.889–0.895); mitigation: hand review of the 0.8–0.9 band (B2/B3).
- **Val and test from the same writer.** A threshold chosen on validation may work better on test than it would on real traffic. Accepted; stated in M4.
- **Claude writes the labels too.** A wrong reading of a boundary (e.g. `customer_service` vs `human_agent`) would repeat across every set. The blind check measures this on 50 messages per set; it can't prove the other labels right. The blind agent is also a Claude model (haiku), so shared misreadings are possible.
- **Threshold from 50 off-list messages** (kept at 50 by decision): its catch rate on validation has a margin of about ±14 points; M4 reports that margin.
- **Small sets.** 10 / 20 per intent: one error moves an intent's score by 10 / 5 points. M4 gives confidence intervals (audit 2026-11-21).
- **Same text under two intents** (audit B3): if it happens, per-intent counts may be off by a few; such rows are listed in the report.
- **Probes are few.** About 30 messages: enough to show a pattern ("fell for 4 of 30"), not a precise rate; reported as counts, not percentages.
- **Test file is in git.** Anyone can read it; the protection is the rule (M4 only, once), not secrecy.
- **LLM comparison (outside this repo):** if the comparison LLM is a Claude model, it is the same family that wrote the sets; say so there.

---

## M2 · Baseline

**Goal:** a simple, cheap model (TF-IDF word features + logistic regression) scored on everything M4 will score DistilBERT on, so DistilBERT has a fixed bar on each claim. If DistilBERT can't clearly beat it, the post's claim changes. TF-IDF turns a message into word counts weighted by how rare each word is; logistic regression learns one weight per word per intent.

**Success measure:** baseline numbers saved in `results/` for (1) intent: accuracy and macro-F1 on Bitext val and synthetic val; (2) off-list: how well its confidence separates synthetic val's 50 off-list from its 230 in-list messages (AUROC); (3) probes: how many of the 18 validation probes it gets right. Sanity: Bitext val accuracy close to the 98.4% bag-of-words figure (nb 03, audit B6).

**In scope:** one baseline with fixed settings; scoring on validation sets only; recording the bar.
**Out of scope:** tuning (decided 2026-11-25); choosing an off-list threshold (M4); confidence intervals (M4); any test file (Bitext test, synthetic test, test probes: M4 only); a second baseline model.

**Inputs:** `data/processed/bitext_train.csv`, `bitext_val.csv`, `synthetic_val.csv`, `synthetic_val_probes.csv` (model input is `text` only, labels from `intent`; an empty intent marks an off-list row; the probes' `shortcut` column is read for reporting only and Bitext's `tags` column is not read). Audit lines that name M2: features fitted on Bitext train only, never the similarity tool (2026-11-21); load `text` and `intent` only (notes column); report macro-F1 next to accuracy, classes 405–1,261 train rows (merge, 2026-11-21); seed 42.

**Outputs (interface for M3, M4, M6):**
- `results/baseline_metrics.json`: the settings used, and per validation set: accuracy, macro-F1, recall per intent, off-list AUROC (synthetic val), probe counts (right / wrong), and for each wrong probe its shortcut word next to the intent the model chose.
- `results/baseline_predictions_val.csv`: one row per validation message, with columns text, gold, predicted, confidence, set (`bitext_val`, `synthetic_val`, `synthetic_val_probes`), shortcut (probes only, so every metric can be recomputed from this file). Gold and shortcut are empty strings, not missing values: read with `keep_default_na=False`. Same shape M4 will use for its predictions files.
- Script `scripts/04_train_baseline.py`.

### Items

**B1 · Build: the baseline, scored on the validation sets** · M
- **What:** fit the baseline on Bitext train with the fixed settings below, score it on the three validation files, write the two output files.
- **Settings (all of them; none searched):** text lowercased, library-default word splitting; single words and word pairs; words in fewer than 2 training messages ignored; plain (not sublinear) word counts with rarity weighting; logistic regression with regularisation strength 1, the library's default solver, up to 3,000 iterations, no class weighting; seed 42.
- **Why:** M3's "done when" is "beats the baseline on synthetic val"; M4 and M6 compare against it on intent, off-list and probes.
- **Who uses it:** M3 (the bar), M4 (the comparison row), M6 (results table and charts).
- **Acceptance criteria:**
  - The word features are learned from Bitext train only: a check shows the vocabulary is identical to one learned from train alone, and contains no word that appears only in validation files.
  - No setting is searched: the settings written in `baseline_metrics.json` equal the ones in this plan, and the run fits exactly one model.
  - The run never opens a test file (Bitext test, synthetic test, synthetic test probes); a test proves it.
  - Confidence is the model's top class probability; off-list rows never count towards accuracy or macro-F1, only towards AUROC.
  - Off-list AUROC: off-list is the positive class, scored by 1 − confidence, over synthetic val's 230 in-list + 50 off-list rows only (probes not included).
  - Every row of every validation file appears once in the predictions file; per-set row counts match `data_report.json` (Bitext val 1,680; synthetic val 280 = 230 + 50; probes 18).
  - The metrics in the JSON can be recomputed from the predictions file alone, and match.
  - Two runs give byte-identical output files.
  - Bitext val accuracy lies within 2 points of 98.4%; if not, find the cause before going on. The 98.4% came from nb 03 on an earlier, uncleaned split, so it is a rough check, not a target.
  - The bar is written down: synthetic val macro-F1, accuracy and off-list AUROC copied into the M2 status line here and into `docs/plan.md`.
- **Definition of Done:** as for every item (top of this file); includes `ml-decision-review` and the agent as a judge, since it produces the bar for the post.

### Order and dependencies

One item. Needs M1.2 merged (done, PR #7).

### Risks and assumptions

- **Bitext val is too easy** (audit B6): ~98% for any model, so it says almost nothing; synthetic val is the real bar.
- **Small sets:** synthetic val has 10 per intent (one error = 10 points on that intent), 50 off-list, 18 probes. Read AUROC and probe counts as rough; confidence intervals come in M4.
- **The baseline's confidence is not calibrated.** AUROC only uses the order of the confidences, so it is still fair; any threshold-based off-list number waits for M4.
- **"Weak baseline" critique:** settings are standard and untuned on purpose (decided 2026-11-25); the post says so.
- **Assumption:** the fit doesn't depend on row order (the audit's shuffle note); the byte-identical rerun check covers it.
- **For M4:** decide whether the baseline also gets its one look at the test sets next to DistilBERT. Recommended, so the final table has a baseline row.

## M3 · DistilBERT

**Goal:** fine-tune DistilBERT on Bitext train and show, on synthetic val, (a) whether it clearly beats the M2 baseline and (b) how far it is from an LLM on the same messages. Fine-tuning means starting from the pretrained DistilBERT and training it a little more on our 23 intents; the training settings are fixed before the first run, so synthetic val measures the model and is not used to pick it.

**Success measure (the "done when", two layers, decided 2026-11-25):**
1. **Pass vs the baseline:** on the same 230 in-list synthetic val messages, DistilBERT's macro-F1 is higher than the baseline's (0.402), and a McNemar test on the two models' right/wrong answers gives p < 0.05 (Dietterich 1998, Neural Computation 10(7)). Both macro-F1 figures get bootstrap 95% confidence intervals, because 230 messages leave a wide margin (Card et al. 2020, arXiv 2010.06595). McNemar only counts the messages where the two models disagree: e.g. if DistilBERT alone is right on 40 and the baseline alone on 10, that gap is very unlikely by chance.
2. **Goal check vs the LLM:** an LLM is scored on the same 230 messages (item E1), so "within ~5 points of the LLM" (plan.md success criteria) is a measured number in M3, not a guess. The gap is in absolute macro-F1 points on the 230 messages, point estimates (DistilBERT's seed-42 run vs the LLM), with both intervals shown. With about ±6 points of uncertainty on 230 messages, the gap (LLM macro-F1 minus DistilBERT seed-42 macro-F1) is read in three bands: under 3.0 is a pass, and item B2 (varied training data) does not start; from 3.0 to 7.0, both ends included, is "about 5, inconclusive", reported as such and not as a clean pass or miss, and B2 starts (cautious choice: B2 is cheap and X1's 2×2 table keeps the comparison fair); over 7.0 is a miss, and B2 starts. The gate on starting B2 was skipped (audit 2026-11-27); the bands still say how the gap is read. After B2 the same bands apply, and M3 stops iterating on training data (not the project): the gap is reported and M4 still runs on the declared model. Only a gap still over 7.0 makes the story "where small models break" (plan.md success criteria); a gap from 3.0 to 7.0 is reported as "about 5".

**In scope:** one fixed training schedule; the quick Bitext-only run; the LLM's score on synthetic val; varied training data; 3–5 seeds; the full-Bitext (no dedup) experiment; per-intent recall; off-list AUROC and probes, read-only.
**Out of scope:** early stopping and checkpoint selection (decided 2026-11-25); hyperparameter search; temperature scaling and the off-list threshold (M4); any test file (Bitext test, synthetic test, test probes: M4 only); ONNX (M5); any LLM call beyond the 230 validation calls; the cost and latency comparison with the small model (E1 only records the LLM's own figures).

**Inputs:** `data/processed/bitext_train.csv`, `bitext_val.csv`, `synthetic_val.csv`, `synthetic_val_probes.csv` (`text` and `intent` only; notes columns are never a model input, audit 2026-11-21); the full cleaned-but-not-deduplicated Bitext for item X2; `results/baseline_metrics.json` and `results/baseline_predictions_val.csv` (the bar).

Audit lines that name M3, folded in below:
- Full-data model scored on synthetic val only, never Bitext val/test (B1, 2026-11-21).
- Must not open test files (2026-11-21).
- Validation probes may be used to find shortcuts (2026-11-21).
- Look at per-intent recall, especially merged `change_hotel_reservation`, before deciding on class weights (2026-11-23).
- Classes 405–1,261 train rows and typo-heavy (B1).
- Training shuffles with seed 42 (2026-11-20).
- The bar assumes Bitext-only training, so more data needs a like-for-like comparison, and watch self-bias if Claude writes training and test messages (M2 B1, 2026-11-25).
- The similarity tool is not a model input, DistilBERT has its own tokenizer (2026-11-21).

**Outputs (interface for M4, M5, M6):**
- `configs/`: the training schedule, written before the first run, and the seeds.
- `results/distilbert_metrics.json`: settings, seeds, per seed and as mean ± sd: accuracy, macro-F1, recall per intent on synthetic val; off-list AUROC; probe counts; Bitext val accuracy and per-epoch Bitext val loss (sanity only); the McNemar result and bootstrap intervals against the baseline; the LLM gap.
- `results/distilbert_predictions_val.csv`: same columns as the baseline's (text, gold, predicted, confidence, set, shortcut), plus a seed column, so every metric can be recomputed from it.
- `results/distilbert_predictions_val_rerun.csv`: evidence only (the second MPS run behind `results/distilbert_rerun_check.json`), never a model's predictions.
- `results/distilbert_varied_predictions_val_rerun.csv` (B2): the same, for the combined-data run.
- The LLM router script (prompt inside), `results/llm_predictions_val.csv` and `results/llm_val_meta.json` (item E1). The LLM gap is in `llm_val_meta.json`; `llm_gap` in `distilbert_metrics.json` stays empty.
- The trained model in `models/` (not in git), for M4 and M5.

### Items

**B1 · Build: training pipeline + quick Bitext-only run** · L
- **What:** train DistilBERT on Bitext train with the fixed schedule, one seed (42), and score it on the three validation files in the baseline's format. This is the first look at how far DistilBERT gets on synthetic val.
- **Schedule (fixed before training, decided 2026-11-25):** one number of epochs between 3 and 5, chosen by the builder and committed in `configs/` with the warmup length before the first run, learning rate 2e-5, a short warmup, and the model from the **last** epoch is kept. No early stopping and no picking the best checkpoint: Bitext val is saturated (baseline 98.7%), so it cannot tell checkpoints apart, and picking on synthetic val would tune on the bar (Mosbach et al. 2021, arXiv 2006.04884, on fine-tuning stability with a fixed schedule). Bitext val loss is logged per epoch only as a "training did not diverge" check. If more than one schedule is compared, at most 2–3, all written in `configs/` before any run, and the post says synthetic val chose between them.
- **Class weights:** none by default. Per-intent recall on synthetic val is checked first: the baseline's weak intents (`check_hotel_facilities`, `check_hotel_prices`, `check_hotel_offers`, `file_complaint`) fail on wording, not class size, so weights would likely not fix them; merged `change_hotel_reservation` is checked too. Any weighted run is a change made after seeing synthetic val, so it counts as one of the at most 2–3 configs and the post says so. Weights are adopted only if their gain in macro-F1 is larger than the seed-to-seed sd, measured on the same seeds. **Result (2026-11-26, seed 42 only):** no clear relation between class size and recall; weights untested; planned default kept (audit 2026-11-26).
- **Why:** decides whether Bitext alone is enough or B2 is needed.
- **Who uses it:** X1 and X2 (same pipeline), M4 (the model), M5 (the model to export).
- **Acceptance criteria:**
  - The schedule in `configs/` is committed before the first training run; the run reads it and writes the settings it used into the metrics file, and they match.
  - The kept model is the last epoch's; nothing in the run chooses an epoch.
  - Bitext val loss per epoch is in the metrics file, and training is healthy: no NaN and no explosion (every epoch's loss is below 2× the lowest value up to that epoch, so a falling loss never fails; clarified 2026-11-26, before the first run) and Bitext val accuracy ≥ 95%. A late rise in loss alone is not a failure: Bitext val is saturated, so loss can rise while accuracy holds. Bitext val accuracy is otherwise sanity only, never model selection.
  - The run never opens a test file; a test proves it, as in M2.
  - Off-list rows never count towards accuracy or macro-F1; off-list AUROC uses the same definition as M2 (off-list positive, scored by 1 − confidence, 230 + 50 rows, probes excluded).
  - Every validation row appears once in the predictions file; per-set counts match `data_report.json` (1,680; 280; 18); metrics recompute from the predictions file and match.
  - Rerun from the config: same predicted intent on at least 99% of rows. MPS (the Mac GPU) is not fully deterministic, so byte-identical files are not expected (decided 2026-11-25; see Risks).
  - Per-intent recall on synthetic val is shown next to the baseline's, and the class-weights decision is written down with that evidence.
- **Decision gate after B1 (seed 42 only; skipped on 2026-11-27, B2 starts regardless):** compare with the baseline and, when E1 is in, with the LLM. If the gap (LLM macro-F1 minus DistilBERT's) is 3.0 points or more, B2 starts; if it is under 3.0, go to X1 with Bitext only.

**E1 · Build: the LLM classifier and its score on synthetic val** · S · redefined 2026-11-27: built in this repo, kept simple · ✅ done (PR #31)
- **What:** one script in `scripts/`: a prompt, a Pydantic model that defines the answer (one field, the intent, limited to the 23), and one call per message to `google/gemini-3.8-flash` through OpenRouter, using structured output. It labels the 230 in-list synthetic val messages and is scored with the same metric code as DistilBERT. No training, no new module, no separate prompt file (Ricardo, 2026-11-27).
- **What comes out:** `results/llm_predictions_val.csv` with columns text, gold, predicted, confidence (empty), set (`synthetic_val`), cost in US dollars and response time in seconds for each call; and `results/llm_val_meta.json` with the model, the prompt, temperature 0 and the date.
- **Rules:**
  - The prompt is written from the labelling guide only, in a session that never opens synthetic val or test text, and is not edited after seeing the results.
  - Each call sends the prompt and one message's text, never the gold intent or a notes column. No test file is opened.
  - Only technical failures (timeout, server or rate-limit error) are retried. An answer that does not fit the Pydantic model counts as wrong.
  - The API key is never committed. The builder gives a price estimate and asks before the paid calls.
- **Acceptance criteria:**
  - The script is committed before the first call.
  - 230 rows, with texts equal to synthetic val's in-list texts.
  - Every row has its cost, as OpenRouter reports it for that call (not worked out from list prices), and its response time, measured from sending the request to receiving the answer; for a retried call, the successful try only. A missing cost stays empty, never zero.
  - The metrics show total and average cost, the median and 95th-percentile response time, and say that the response time includes the network and the provider, so it is not a like-for-like comparison with a model running on a local CPU.
  - The metrics show accuracy, macro-F1 with the same bootstrap 95% interval used for DistilBERT, and the number of invalid answers, and say that synthetic val was written by Claude and that the LLM got the label definitions that guided it.
- **Can run at any time;** it touches no training code.

**B2 · Build: varied training data** · L · starts without the gap gate (audit 2026-11-27)
- **What:** new in-list training messages, more varied than Bitext's templates, added to Bitext train.
- **How (decided 2026-11-25):**
  - Written by a model from a different family than Claude and than Gemini (the E1 LLM, added 2026-11-27), from the labelling guide only, in a session that never sees synthetic val or test text (Lones 2021, arXiv 2108.02497). The writer's model and version go in the data report.
  - Validation probes show which shortcut words fool the model. The builder session reads the probes; the writer session never does and gets only the list of shortcut words (single words, no probe sentences). No training message copies a probe's wording.
- **Acceptance criteria:**
  - Leakage, same rule as M1: no new training message is ≥ 0.9 similar to any synthetic val or test message, using the M1.2 check (one fitted similarity tool, both scores); the share ≥ 0.8 is also reported. The check runs as a script that prints counts and training-row ids only, so the session never sees test text. The similarity tool is used only to measure, never as a model's features (audit 2026-11-21).
  - No new training message is ≥ 0.9 similar to a validation probe.
  - Every new message has one of the 23 intents; the count per intent is in the data report.
  - The baseline is retrained on Bitext + new data with its M2 settings unchanged, for X1.
  - A blind label check on 50 new training messages: agreement and disagreements recorded, no row edited (audit 2026-11-27).
- **From E1 (2026-11-27):** the LLM scored macro-F1 1.000, so the gap after B2 is read against 1.000 with the same bands.
- **Gap after B2 (2026-11-28):** 15.8 points at seed 42, a miss (audit 2026-11-28).

**X1 · Experiment: the fair comparison table** · M · ✅ done (PR #38; spec `docs/superpowers/specs/m3-x1.md`)
- **What:** a 2×2 table on synthetic val: {TF-IDF + LR, DistilBERT} × {Bitext only, Bitext + new data}. Without B2 it is the Bitext-only row. The two-layer bar is applied within the same training data: in the Bitext-only row the bar is the M2 baseline (macro-F1 0.402); in the Bitext + new data row it is the baseline retrained on that data. M3 passes layer 1 if the row that M4 will use passes.
- **Seeds:** 3–5, declared in `configs/` before the runs, seed 42 among them; every DistilBERT cell reports mean ± sd (Dodge et al. 2020, arXiv 2002.06305). The McNemar test and bootstrap intervals are run per seed; the seed-42 run is the one declared in advance for the pass/fail, and the metrics file and the post report how many of the other seeds also pass. If seed 42 passes but fewer than half of the other seeds do, the post calls the pass "fragile", not a pass.
- **Acceptance criteria:**
  - Each cell has macro-F1 with a bootstrap 95% interval, accuracy, off-list AUROC and probe counts.
  - Layer 1 (McNemar p < 0.05, higher macro-F1) and layer 2 (gap to the LLM) are reported for each training-data row.
  - Off-list AUROC and probes are reported only (read-only): no threshold, no change to training because of them outside B2.
  - Carried from the B1 audit entries (2026-11-26): same health rule and same training recipe (no decay on bias and LayerNorm values, clipping at 1.0) in every run; class weights stay off; the seed-42 result is provisional until these seeds are in.
  - Carried from M3 B2 (audit 2026-11-27): the Bitext + new data row uses `bitext_varied_train.csv`; at seed 42 it is baseline 0.627 and DistilBERT 0.842. Probe counts after B2 are optimistic because the writer got the shortcut words. The same guide specified the new data and synthetic val, so read gains as gains on synthetic messages. The blind check on the new data covers 50 rows (50 of 50, about 6% error still possible). The leakage filter dropped about 8% of the new rows, many probably false alarms. Look at `check_out` (recall 0.4) and `customer_service` (0.9 to 0.7, 10 messages).
- **From E1 (2026-11-27):** the layer-2 column is filled: LLM macro-F1 1.000 (230 of 230, one run; the zero-width interval is not certainty).
- **Result (2026-11-28, `results/x1_table.json`):** seeds 42–46. Bitext only: baseline 0.402, DistilBERT 0.530 ± 0.022; Bitext + new data: baseline 0.627, DistilBERT 0.838 ± 0.007. Both rows pass layer 1 on all 5 seeds (verdict "pass", not fragile); layer 2 is a miss in both (47.3 and 15.8 points at seed 42). M4 row: Bitext + new data, seed 42 (audit 2026-11-28).

**X2 · Experiment: does deleting near-copies cost accuracy?** · M
- **What:** train DistilBERT on the full (not deduplicated) cleaned Bitext with the same schedule and the same seeds as X1, and compare macro-F1 with the deduplicated model. This is the check the M1.1 review left open (audit B1).
- **Acceptance criteria:**
  - Scored on synthetic val only, never on Bitext val or test: those hold near-copies of the full training data, so the score would be partly memory (audit B1, Elangovan et al. 2021).
  - Never opens a test file.
  - The result is written into the audit's B1 entry: difference in mean macro-F1 with both intervals; "no loss" is claimed only if the intervals support it.
  - Carried from the B1 audit entries (2026-11-26): same health rule, recipe and seeds as X1; class weights stay off.

### Order and dependencies

B1 first. E1 is built in this repo and can run at any time. Then B2 (its gap gate is skipped, audit 2026-11-27), X1, then X2. One item at a time, each with its own branch and PR (AGENTS.md). Needs M2 merged (done, PR #15). From B2 on, every item runs through the `run-item` skill: Opus spec, Sonnet build, every phase gated (audit 2026-11-27).

### Risks and assumptions

- **Small set:** 230 in-list messages, 10 per intent; one error moves an intent's recall by 10 points. The intervals and McNemar make this visible; a pass that only holds on one seed is reported as such.
- **Reruns are not byte-identical on MPS.** This is an exception to the Definition of Done's "identical files" for training outputs only; scoring a saved model must still give identical files.
- **Self-bias:** synthetic val and test were written by Claude. B2's data is written by a different model family for this reason; the E1 LLM is Gemini, not Claude.
- **Bitext-only bar vs more data:** a DistilBERT trained on new data is never compared with the Bitext-only baseline; X1's table keeps comparisons within the same data.
- **Synthetic val is used for the gate and, if configs are compared, for the choice:** it is then no longer a clean estimate; the main score stays the synthetic test in M4.
- **Known limits accepted in B1 (2026-11-26):** an unhealthy run still overwrites the files in `results/`; the baseline predictions file is checked only after training; config values are not validated beyond the setting names and `class_weights`. A NaN run now reaches the health report as unhealthy, and a loss of exactly 0 is not an explosion.
- **For M4:** use the model from the run declared in advance (seed 42, chosen training data); the predictions file adds a `seed` column to the M2 columns; the LLM's test-set run uses the same model and prompt as E1; where it runs is decided in the M4 plan.

## M4 · Calibrate + evaluate

**Goal.** Take the model from M3 X1 (seed 42, training data version X1 declares), scale its confidence scores to match correctness on validation, freeze the model and all choices before looking at the test set, and run once on test to measure how well the small model and baseline work on synthetic messages. Temperature scaling is a standard post-training calibration technique that fits a single multiplier (temperature) to make the model's confidences match the true accuracy, without changing predictions (Guo et al. 2017, ICML). Thresholds and test results are the proof points for the success criteria in `plan.md`.

**Success measure.**
- Model confidence improves calibration: ECE (expected calibration error) lower after temperature scaling than before **on the test set** (430 in-list synthetic test rows; 10 equal-mass bins primary, 15 equal-width for comparison with Guo, reliability diagram also shown; Nixon et al. 2019; Kumar et al. 2019). Bootstrap 95% CI on the difference.
- Off-list detection on test: on the threshold chosen on validation (the value that keeps 95% of 230 in-list val rows, false-reject 5%), the test reports: (a) % of 100 off-list test rows caught as uncertain (confidence below the threshold, sent to reception), and (b) % of 430 in-list test rows wrongly sent to reception (Larson et al. 2019; Hendrycks & Gimpel 2017). AUROC on test (430 in-list + 100 off-list; threshold-free headline; Hendrycks & Gimpel 2017).
- Headline: **macro-F1 on 430 in-list synthetic test rows** for DistilBERT, baseline, and LLM, each with bootstrap 95% CI. McNemar test (Dietterich 1998): DistilBERT vs baseline on the same 430 rows. LLM gap in macro-F1 with both intervals shown. Mean ± sd over all M3 X1 seeds on test, never the best seed picked (Bouthillier et al. 2021).
- Declared model (seed 42, training data chosen in M3) and prompt tested once; reproducible by version hash, temperature value, threshold rule, and bin settings.

**In scope:** temperature scaling on validation data; threshold choice on validation; DistilBERT, baseline, and LLM (in-list only) run on test; per-intent F1 on test.
**Out of scope:** tuning temperature or threshold based on test results; training any model (M3's model only); training an "other" class; NLU++ or any other data; re-splitting test; ONNX or latency (M5); off-list by LLM (the LLM must answer one of the 23).

**Inputs:** `results/distilbert_metrics.json`, `distilbert_predictions_val.csv` (M3 B1 and X1), the trained DistilBERT model; `results/baseline_metrics.json`, `baseline_predictions_val.csv` (M2 B1); `data/processed/synthetic_test.csv`, `synthetic_test_probes.csv` (M1.2 B3), closed until after freeze.

Audit lines that name M4, folded in below:
- Check the false positives of `change_hotel_reservation` and `cancel_hotel_reservation` before the freeze (audit B1, M3 2026-11-26).
- Off-list AUROC 0.672 on val is under the 0.8 target; threshold may not separate off-list well; no training change planned (audit 2026-11-26). Report margin.
- LLM on test: in-list rows only, same model, prompt, and request as M3 E1 (Ricardo, 2026-11-28); off-list left to DistilBERT and baseline; no "other" option. Record token counts and tries per call.
- Router script input/output names must change (from synthetic val to synthetic test; audit 2026-11-27).
- Freeze commit: model checkpoint hash, T value and fit log, threshold value and rule, ECE bin settings, metric and bootstrap code with seed and resample count, scoring script commit, predictions CSV columns spec, LLM model/prompt/request, test files' sha256, success criteria.
- Bug after test run: if code did not match the frozen spec, fix and rerun once; report both runs and the diff in the audit; keep first run's files. Never change T, threshold, model or seed because of test numbers (Cawley & Talbot 2010; Dwork et al. 2015).

**Outputs (interface for M5, M6):**
- `results/distilbert_temperature_scaling.json`: the fitted temperature value and fitting log (loss per epoch).
- `results/predictions_distilbert_test.csv`, `predictions_baseline_test.csv`, `predictions_llm_test.csv` (in-list only): text, gold, predicted, confidence, set, shortcut (probes only), seed (DistilBERT + baseline only). Shared columns with M3 so external comparison can re-score.
- `results/m4_metrics.json`: temperature T and its fit result; threshold value and 95% rule; ECE before/after, per bin, with bootstrap CI and bootstrap CI on the difference; per-intent recall on test; on-test macro-F1 and accuracy with bootstrap CI for each system; McNemar result; off-list threshold performance (% caught, % wrongly sent to reception); AUROC; probe results (counts, per shortcut); LLM token counts and tries per call.
- `docs/data-audit.md`: update with freeze checklist completion, any findings from B1, bug notes if needed.
- `results/data_report.json`: add `m4` section with counts, freeze confirmation, results per success criterion.

### Items

**X1 · Experiment: false positives of two weak intents** · S
- **What:** on the 230 in-list synthetic val predictions from M3 (seed 42), show every prediction wrong for `change_hotel_reservation` and `cancel_hotel_reservation`, with the text, gold intent, predicted intent, and confidence.
- **Why:** both intents had low recall on val (audit M3 2026-11-26); understanding where the model errs informs the test interpretation. This is read-only, before the freeze.
- **Who uses it:** informs M4 B1 (the freeze checklist), M6 story (which intents need work).
- **Acceptance criteria:**
  - Every row in synthetic val where gold is `change_hotel_reservation` or `cancel_hotel_reservation` and predicted differs is listed with text, predicted intent, and confidence.
  - Grouped by intent and sorted by confidence (lowest first), so high-confidence errors are visible.
  - No test file opened.
- **Size:** S.

**B1 · Build: temperature scaling and threshold** · M
- **What:** fit a temperature scalar to DistilBERT's validation scores on synthetic val (230 in-list, 50 off-list; fit on in-list only, minimising negative log-likelihood; Guo et al. 2017, ICML). Score DistilBERT with scaled confidences. Choose the confidence threshold that keeps 95% of the 230 in-list val rows (false-reject rate 5%, so about 12 rows; Larson et al. 2019; Hendrycks & Gimpel 2017); apply the same rule to the baseline on its raw logistic-regression probabilities. Write the two predictions files.
- **Why:** confidence must reflect true accuracy so the threshold can reliably separate in-list from off-list. Temperature scales already-trained models without changing predictions (Guo et al. 2017).
- **Who uses it:** B2 (freeze confirmation), E1 (test run).
- **Acceptance criteria:**
  - Temperature T is fitted on in-list val rows only; fit log shows convergence (loss per epoch if iterative).
  - Scaled confidences on val: ECE before and after scaling reported with 10 equal-mass and 15 equal-width bins, as a fit diagnostic.
  - Threshold: exact value is recorded; rule is documented (95% of 230 in-list = ~11.5 rows, so threshold leaves about 11–12 rows below it on validation). Baseline gets its own threshold by the same 95% rule, using its raw logistic-regression probabilities (no temperature scaling).
  - Scaled predictions files: one row per message (DistilBERT + baseline, validation set, 280 total), columns text, gold, predicted, confidence (now scaled), set, seed (for DistilBERT); baseline has no seed.
  - Threshold performance on val (before test): % of 50 off-list rows below threshold (caught as uncertain, sent to reception) and % of 230 in-list rows at or above threshold (kept, should be ~95%). *(Corrected 2026-12-09, B1: the first wording said "above".)*
  - Two runs with the same inputs give byte-identical files.
- **Size:** M.

**B2 · Build: the freeze commit** · S
- **What:** commit a snapshot of every choice before opening the test files: DistilBERT model checkpoint hash (seed 42, Bitext ± new data identity), temperature T value and fit log, threshold value and exact rule (e.g. 5th percentile of in-list val scaled confidence), baseline threshold (from baseline's own val scores), ECE bin settings (10 equal-mass, 15 equal-width, tie rule) and bootstrap code (paired bootstrap, metric code commit SHA, seed 42, resample count), scoring script commit SHA, predictions CSV column spec (text, gold, predicted, confidence, set, shortcut, seed), LLM model/prompt/request (from M3 E1 results), test files' sha256 (Bitext test + synthetic test + probes), and success criteria snapshot from plan.md. Document that all frozen.
- **Why:** protects against accidental test-set peeking or tuning (Cawley & Talbot 2010; Dwork et al. 2015). Code that re-reads the frozen hashes before test run refuses if anything changed.
- **Who uses it:** E1 (test run uses frozen model/prompt/threshold), R1 (success criteria check).
- **Acceptance criteria:**
  - A file or section in `docs/data-audit.md` lists: distilbert model SHA, temperature T, threshold value, ECE bin settings, metric code SHA, resample count, scoring script SHA, LLM model, LLM prompt text, LLM request type, test files' sha256 (from data_report.json).
  - A test verifies that the frozen hashes exist and match before any test-set read.
  - Every frozen choice is a string or number a human or code can audit (not an object dump).
- **Size:** S.

**E1 · Build: the single test run (DistilBERT, baseline, LLM in-list)** · M
- **What:** load the frozen model and threshold, score DistilBERT and baseline on Bitext test + synthetic test + probes with scaled confidences. Run the LLM on 430 in-list synthetic test messages only (not off-list), same model/prompt/request as M3 E1. Record token counts and tries per call. Output: predictions CSVs with the M2/M3 column spec, and metrics.
- **Rules:**
  - After B2 commit, the test files stay closed until this item. The script opens only text and intent columns.
  - The model, prompt, temperature, and threshold are from the freeze commit (B2).
  - LLM: (a) answers one of the 23 intents only; (b) off-list test rows are not sent; they remain scored by DistilBERT and baseline. Record how many.
  - On error: only technical failures (timeout, server, rate-limit) are retried; an answer not fitting the schema counts as wrong. Record tries and token counts per call.
  - Every call: token usage (input, output, total) and cost.
- **Why:** main reported score; declared model, one test run, frozen code and threshold.
- **Who uses it:** R1 (results vs criteria).
- **Acceptance criteria:**
  - Three CSV files, one per system: text, gold, predicted, confidence, set (`bitext_test`, `synthetic_test`, `synthetic_test_probes`), shortcut (probes only), seed (DistilBERT/baseline only). Columns in that order.
  - Row counts: Bitext test 1,681; synthetic test 530 (430 in-list + 100 off-list); probes 30. DistilBERT + baseline: each count. LLM: 430 in-list only; off-list row count in results; error count logged.
  - Metrics: macro-F1, accuracy, per-intent F1 on test for each system (430 in-list synthetic test rows only); bootstrap 95% CI on macro-F1 and accuracy. McNemar test (Dietterich 1998): DistilBERT vs baseline on the same 430 rows. Calibration: ECE on test before/after (10 equal-mass, 15 equal-width, reliability diagram, bootstrap CI on the difference). Off-list on test: AUROC (430 in-list + 100 off-list); threshold performance on test (% caught, % wrongly sent to reception). Probes: counts right/wrong per shortcut. LLM: token usage per call, total cost and time, median and 95th-percentile response time.
  - Bitext test scores reported (sanity check), not the main bar.
  - Per-intent F1 on test; check for `check_hotel_facilities` and other known weak intents (audit B1).
  - Every metric computable from the CSV alone and matches `m4_metrics.json`.
  - Two runs with the same code, model, and seed on the same hardware give byte-identical files for DistilBERT and baseline (Dwork et al. 2015); LLM calls are not re-run.
- **Size:** M.

**R1 · Report: results vs success criteria** · S
- **What:** for each success criterion in `plan.md` section 2, state: passed / missed / inconclusive. For each, cite the value from `m4_metrics.json` or the probe results.
- **Why:** decision: which criteria were met, what the story says.
- **Who uses it:** determines what claims the post can make.
- **Acceptance criteria:**
  - One table: criterion | definition | value from M4 | passed/missed/inconclusive | notes.
  - Every criterion's value is a number and a source (file, line, equation). Every decision rationale (e.g., "AUROC 0.8" is the bar) cited to its source.
  - Inconclusive: when intervals overlap or the evidence is mixed (e.g., one seed passes McNemar, others don't).
  - Known limitations accepted: off-list threshold noisy on 12 rows (5% of 230), so catch rate has ±~14 points margin; synthetic test written like val, so expect LLM near 100%.
  - Entered into the M4 row of the status table in milestones.md and the M4 section of `docs/data-audit.md`.
- **Size:** S.

### Order and dependencies

X1 (read-only, before freeze) → B1 → B2 (freeze commit) → E1 (test run, uses B2's frozen values) → R1 (reports results). One item at a time, each item its own branch and PR per AGENTS.md. M4 starts after M3 is done (X1 declares the model and training data); PR #31 was M3 E1 only.

### Risks and assumptions

- **Synthetic test written by Claude from the same label definitions.** Val and test are both from the labelling guide; the LLM (Gemini) is given the same definitions. Expect the LLM near 100% on test, as it was on val. Only issue #33 (human-written messages) can show which router is better in production.
- **Threshold from 50 off-list rows** on validation (kept at 50 by decision): on test there are 100 off-list rows. The 5% false-reject rule on 230 in-list validation leaves about 11–12 rows; threshold is noisy. Bootstrap interval on catch rate will be wide; reported with every margin labeled. Test in-list false-reject rate may differ from 5% because of val-to-test shift.
- **Off-list AUROC on validation is 0.672** (audit 2026-11-26), under the success-criteria target of 0.8. Confidence may not separate in-list from off-list reliably; threshold is a weak barrier. Report without claiming the threshold is robust. Not a training gate (Larson et al. 2019 accepts this tradeoff for rare off-list data).
- **Probes are few** (about 30 on test). Results are counts ("got 25 of 30 right"), not percentages. Exact test vs baseline always; claim no improvement unless it supports one.
- **LLM perfect on val** (230 of 230, one run; zero-width interval is not certainty).
- **Reruns:** DistilBERT + baseline byte-identical on rerun (same model, seed 42, same hardware); LLM calls not re-run to save cost. Timestamps differ but predictions don't.
- **Frozen model is from M3 seed-42 run.** If that run is lost or corrupted, all test scores are invalid; model checkpoint hash and directory path are confirmed before E1.

---

## M5 · Deploy

**Goal:** the final model runs as a service on Ricardo's Mac: send a guest message, get back the intent and how sure the model is. Redefined 2026-12-16 (Ricardo): deploy only; the LangGraph router is M7.

**The model is final:** DistilBERT trained on Bitext + new data, seed 42, with the M4 temperature. No training in M5.

**Success measure:** the packaged model and the running service both give the same intent as the original on all 280 synthetic val messages, and the packaged model's 95th percentile time on one message is under 20 ms on CPU (plan.md target).

**In scope:** packaging and timing the model; a local web service in Docker.
**Out of scope:** retraining; the LLM backup, the hand-over cut-off and LangGraph (M7); putting the service online. The service returns the confidence and makes no hand-over decision.

**Inputs:** the model folder `models/distilbert_varied_seed42` (not in git); `results/distilbert_temperature_scaling.json` (temperature); `results/distilbert_varied_predictions_val_scaled.csv`; `data/processed/synthetic_val.csv`.

**Outputs:** the packaged model in `models/` (not in git); `results/m5_latency.json`; the service and its Docker image.

### Items

**B1 · Build: package the model and time it** · M
- **What:** the model converted to ONNX (a format made for running models fast without a graphics card), and its speed and size.
- **Why:** the service needs a small, fast model with no training libraries. **Who uses it:** B2.
- **Acceptance criteria:**
  - The source model is confirmed to be the one frozen in M4 before converting.
  - On the 280 synthetic val messages: same intent on 280 of 280, and confidence after temperature within 0.001 of the original on every row.
  - Time per message (text in, intent out), one message at a time on CPU: median and 95th percentile, with the machine, the number of threads and the number of timed messages recorded. A warm-up is run first and not counted.
  - File size is reported for the original and the packaged model.
  - A smaller 8-bit version (packaging only, no retraining) is tried only if the 95th percentile is 20 ms or more. It is adopted only if it is under 20 ms and loses at most 1 point of accuracy on synthetic val.

**B2 · Build: the service in Docker** · M
- **What:** a small web service: send a message, get back the intent and the confidence. Docker packs it so it runs the same on any machine.
- **Why:** any app can use the model without knowing how it works. **Who uses it:** the M7 router.
- **Acceptance criteria:**
  - The 280 synthetic val messages sent through the running container give the same intents as B1 on 280 of 280.
  - The service answers with no internet access, reports when it is ready, and refuses an empty or oversized message with a clear error instead of a guess.
  - The image holds no data files and no API keys. It is reachable from this Mac only.
  - Guest messages are not written to the service's logs.
  - Time per message through the service is reported on its own, not mixed with B1's. It has no target: the 20 ms target is for the model in B1.

### Order and dependencies

B1 → B2. One item at a time, each with its own branch and PR.

### Risks and assumptions

- **The model exists only on this Mac**, not in git. If it is lost, retraining on the Mac GPU gives nearly, not exactly, the same model.
- **Docker on a Mac runs inside a small Linux machine**, so the service can be slower than the model in B1. Both times are reported, each with its setup.
- **Not comparable with the LLM's time:** the LLM's includes the network and the provider (230 calls on one day, M3 E1); this one is local.

## M6 · Story

**Dropped 2026-12-16 (Ricardo).** Kept only as the list of limits on what may be claimed about the results. Carried from the M3 B1 audit entries (2026-11-26): the post can't claim the small model is good at every action (`check_hotel_facilities` is 0 of 10 on synthetic val); the layer-1 result is seed 42 only until X1; claim no probe improvement (10 against 7, p = 0.375; reviewers' numbers, no producing code in the repo). From E1 (2026-11-27): never say the LLM is perfect: say 230 of 230, one run, on messages written by Claude from the same definitions the LLM was given and DistilBERT never got; DistilBERT is one seed. To decide: whether the post shows the 47-point gap without a check on human-written messages. Carried from M3 B2 (audit 2026-11-27): say a GPT model wrote the added training data from our labelling guide, and that its unfiltered file is not published; claim gains on synthetic messages only (the same guide specified the training data and synthetic val and test); claim no shortcut robustness from probe scores after B2; do not say a measured LLM gap triggered B2; the writer was `openai/gpt-6.2-sol`, so if the comparison LLM is that model or its family, say so; if the training data is described, quote the blind check (50 of 50, by a Claude agent). After B2 the gap to the LLM is 15.8 points at seed 42, still a miss, so under the M3 bands this is the "where small models break" story (audit 2026-11-28). The wording "definitions DistilBERT never got" applies only to the 47.3-point gap: for 15.8, say DistilBERT never received the definitions directly but learned from training data written from them. The open question about showing the gap without a check on human-written messages applies to 15.8 too.

## M7 · LangGraph router with an LLM backup

**Status:** updated 2026-12-20. B3 is merged (PRs #55 to #58 and #62), its last criterion is met in PR #62 (merged): the replay on E1's saved answers with the model live in Docker is 280 of 280 for model only, LLM only and the hybrid at 0.90, with `HYBRID_CUTOFF`. E1 is merged (PR #60) and X1 is merged (PR #61). B4's message set is built in its draft PR (AI-written; labels checked by Opus and disagreements settled); X2 has not started. Next: X2.

**Goal:** know how three ways of routing a guest message compare on accuracy, money and time, for a video. The three are Ricardo's model only, the LLM only, and the hybrid: the model first, and the LLM when the model's confidence is below a cut-off. All three run in one LangGraph app. LangGraph is a library that builds an app as steps joined by arrows; the router decides which arrow a message takes.

**Success measure:** on new messages, with every choice frozen first, the hybrid does both:

1. **Beats the model alone.** It gets significantly more in-list messages right than the model alone with no threshold (exact McNemar p < 0.05). McNemar is a test that looks only at the messages where the two setups differ.
2. **Stays close to the LLM.** Its in-list accuracy is at most 5 percentage points below the LLM alone on the same messages (Ricardo, 2026-12-18, set before any final run). With 200 messages, that is at most 10 fewer right.

Part 2 is judged on the measured gap. The paired 95% interval of the gap is always reported beside it. If the gap passes but its interval goes beyond 5 points, the result is described as uncertain, not as proof.

**Reported, not pass or fail:** the share of in-list messages sent to the LLM, with its 95% interval, next to the cost and time saved against the LLM alone. A hybrid can pass both parts and still save little, so the share is always shown with the result.

**When these rules were chosen:** Ricardo set X1's cut-off rule and took the share out of the success measure on 2026-12-18. That was after seeing the validation simulation below and a reviewer's estimate based on M4 test totals, and before any new message was scored. The cut-off itself is still chosen on validation only.

**In scope:** an LLM prompt that can answer "none of these"; the hand-over cut-off; one app with three modes and pretend hotel actions; new AI-written messages (B4); one final comparison.
**Out of scope:** changing the model; a real booking system; multi-turn chat; going online; comparing several LLMs; choosing the video's angle.

**Inputs:** the M5 service; `results/distilbert_varied_predictions_val_scaled.csv`; `results/llm_predictions_val.csv`; `results/m4_thresholds.json` (the M4 threshold, 0.439642); `data/processed/synthetic_val.csv`; `docs/labelling-guide.md`; the B4 message set written by an AI writer (DeepSeek V4.1).

**Outputs:** `results/m7_llm_backup_val.csv` (E1's answers); `results/m7_cutoff.json` (X1's table and the cut-off); the LangGraph app (B3); the new message set in `data/processed/` (B4); one result record per message and setup, and `results/m7_hybrid_metrics.json` with the numbers of every setup (X2).

**Words used in every item:**
- **In-list** means the message asks for one of the 23 intents. **Off-list** means it asks for something else, so reception is the right place.
- **In-list accuracy** counts an in-list message as right only if it ends at its own action. An in-list message sent to reception counts as wrong, whatever the reason.
- An off-list message is **caught** only if it ends at reception.
- **Share sent to the LLM** is measured on in-list messages, unless the text says otherwise.

### Items

**E1 · Build: the LLM prompt with "none of these"** · S
- **What:** the M3 E1 prompt plus one extra answer: "none of these". Today it must pick one of the 23, so it can't reject an off-list message. Same model as M3 and M4 (`google/gemini-3.8-flash`), temperature 0.
- **Who uses it:** the LLM-only and hybrid modes in B3 and X2, with the same prompt in both.
- **Who writes the prompt:** a person or a fresh session that gets only `docs/labelling-guide.md` and the M3 E1 prompt. The session that runs this item can't write it, because the workflow makes that session read `docs/data-audit.md`, which quotes validation and test messages.
- **Cost:** 280 paid calls, about $0.30 at M3 E1's average price. Ask Ricardo before running.
- **Acceptance criteria:**
  - The prompt writer has not seen any synthetic val or test message. This covers the data files and every file that quotes them, such as `docs/data-audit.md`, `results/m4_thresholds.json`, `results/m4_x1_weak_intents.json`, `results/data_report.json`, the saved predictions, and the M1.2 reviews. What the writer was given is recorded.
  - The prompt is committed before the first call and not edited after seeing the results. If it must change, the same writer rule applies, all 280 calls are rerun and the reason is logged.
  - Reported on synthetic val: accuracy on the 230 in-list messages next to M3 E1's 230 of 230, how many in-list messages it wrongly calls "none", and how many of the 50 off-list messages it catches.
  - Every answer is saved with its cost and time, so X1 and B3 replay them without paying again.
  - An invalid answer counts as wrong and is counted separately.
- **Note from B3 (2026-12-19):** B3 already has a provisional "none of these" prompt (`configs/llm_prompt_none_v1.txt`). Its writer saw the whole labelling guide, including the off-list kinds that the test set was built from, so its "none" score could look too good. The B3 review (`docs/reviews/m7-b3b.md`) decided that E1's writer must not see those kinds: leave the guide's off-list section out of what the writer gets. E1's prompt was meant to replace the provisional one.
- **What happened (2026-12-20):** E1 ran on that B3 prompt, not on a new one, and Ricardo decided to keep the prompt and the answers. The off-list results (50 of 50 for the LLM, 36 of 50 for the hybrid in X1) may be too good, because the prompt writer had seen the off-list kinds. Say so wherever they appear.

**X1 · Experiment: where to hand over** · S
- **Question:** below which confidence should the LLM take over?
- **The two limits, on synthetic val:** at least 95% of the 230 in-list messages right (219 or more), and at most a third of them sent to the LLM (76 or fewer). The 95% limit also keeps the hybrid within 5 points of the LLM alone on validation, because the LLM can't pass 100%.
- **Candidate cut-offs, fixed now:** 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95.
- **Why this list:** it was written on 2026-12-18, **after seeing the simulation below**, so it is not a blind choice. Steps of 0.05 are used because one message is 0.4 points and finer steps mostly pick up noise: from 0.72 to 0.79 only one more message is right. The list goes past both ends of the range that can work, so the table shows where each limit breaks.
- **What is already known:** with the old prompt, every cut-off from 0.76 to 0.90 meets both limits, in steps of 0.01. At 0.76 the hybrid gets 219 right, the exact minimum. Of the listed values, 0.80, 0.85 and 0.90 pass. The others can't pass with any prompt: below 0.76 the model keeps too many wrong answers, and at 0.95 too many messages go to the LLM. The rule below would pick 0.90: 225 of 230 right and 74 sent.
- **Hypothesis:** with E1's new prompt, 0.90 still meets both limits, so the rule picks it. Wrong if it doesn't. The share sent at 0.90 can't change, because it depends only on the model's saved confidences. So 0.90 fails only if the new prompt gets more than 6 of those 74 messages wrong. At 0.85 the most it can lose is 2 of 63, and at 0.80 it is 1 of 57.
- **Method:** no new model calls. Combine the saved model answers with E1's answers on the 230 in-list and 50 off-list messages, for every cut-off in the list.
- **Decision it produces:** one cut-off, frozen. Rule (Ricardo, 2026-12-18): the **highest** cut-off in the list that meets both limits, because staying close to the LLM matters more than the extra saving. It was the lowest before; the success measure records when it changed and what had been seen by then. If none meets both, Ricardo picks and the reason is logged. The M4 threshold (0.439642) was made for a person as the backup. The hybrid doesn't use it; X2 uses it for one model-only setup.
- **Timebox:** half a day.
- **Acceptance criteria:**
  - The list is the one above. A value added later is marked as added, with the reason, and can't be chosen by the rule.
  - For every cut-off: in-list accuracy with its 95% interval, the gap to the LLM alone, share of in-list messages sent to the LLM, off-list messages caught, and LLM cost per 1,000 messages at 20% off-list (X2's mix).
  - The choice is in the audit before any model runs on B4's messages.

**B3 · Build: one LangGraph app with three modes** · M · merged in PRs #55 to #58 and #62; last criterion met
- **Done (2026-12-20):** the last criterion below is met in PR #62 (merged): the replay on E1's saved answers with the model live in Docker is 280 of 280 for model only, LLM only and the hybrid at 0.90, with the totals equal to X1's row.
- **No-fakes follow-up (2026-12-20):** `FakeLlm` and `--fake-llm` are removed; the demo's LLM modes replay E1's real saved answer for one of the 280 validation messages without `--live-llm` or stop saying a live LLM is needed; the M7 router tests use real saved answers, the real Docker service and real closed-port failures. See `docs/data-audit.md` 2026-12-20 and the follow-up in `docs/superpowers/specs/m7-b3.md`.
- **HYBRID_CUTOFF (2026-12-20):** Ricardo kept the "none of these" prompt, and X1 froze the cut-off at 0.90, the same value as before. The code calls it `HYBRID_CUTOFF`.
- **What:** one app, where the mode is a setting:

| Mode | What happens to a message |
|---|---|
| Model only | Service → the intent's action. With the optional threshold on, a confidence below it goes to reception. The LLM is never called. |
| LLM only | LLM with E1's prompt → the intent's action, or reception if "none of these". The service is never called. |
| Hybrid | Service → the intent's action if the confidence is at or above X1's cut-off. Otherwise LLM → the intent's action, or reception if "none of these". |

- **The same in every mode:** the 23 pretend actions (they say what they would do), reception, and the result record.
- **The result record:** the mode, where the message ended, the path it took, the reason if it went to reception, the model's intent and confidence if it was asked, the LLM's answer if it was asked, the number of LLM tries, the LLM cost, and the time from receiving the message to the final action.
- **Who uses it:** X2 runs every setup through this app.
- **When something goes wrong:**

| Case | Model only | LLM only | Hybrid |
|---|---|---|---|
| Message empty or over 10,000 characters | The service returns 400 → reception | The app applies the same rule → reception, no paid call | The service returns 400 → reception, no paid call |
| Service down or too slow | Reception | Not used | LLM, after the app's own empty and length check |
| LLM fails or is too slow after its retries, or gives an invalid answer | Not used | Reception | Reception |
| LLM call limit reached | Not used | Reception, no paid call | Reception for messages that need the LLM; confident ones still go to their action |

- **Size, checked again 2026-12-18:** still M (at most 2 days), because the modes share their steps, actions and record. If the spec shows more than 2 days, split it: model only first, then the two modes that use the LLM.
- **Acceptance criteria:**
  - In each mode, every one of the 23 intents reaches its own action. In the two LLM modes, "none of these" reaches reception.
  - A confidence exactly at the cut-off stays with the small model; anything below goes to the LLM. The same holds for the threshold and reception in model only.
  - Every cell of the failure table has a test, except the "Not used" ones. Nothing crashes or is dropped.
  - Every mode fills the same result record. The cost includes every paid try, also failed ones; a try whose cost the provider doesn't report is counted as missing, not as zero. The time includes retries and waits.
  - The LLM call limit counts every try, retries included. The automated tests make no paid call.
  - On synthetic val, with E1's saved answers: hybrid takes the same path as X1's table for the chosen cut-off on 280 of 280; model only gives the same intent as the saved model answers on 280 of 280; LLM only ends where E1's answer says on 280 of 280.

**B4 · Build: the new message set** · M
- **What:** 200 in-list and 50 off-list messages nobody has used, with labels, written by an LLM, not people (Ricardo, 2026-12-20). The writer is DeepSeek V4.1 (`opencode-go/deepseek-v4.1-flash`), neither the LLM tested in X2 (Gemini) nor the Claude family that wrote the synthetic data. Aim for at least 4 per intent across the 23 intents. The set is `data/processed/m7_messages.csv`; origin, prompts, dates and hashes are saved in `data/m7_b4/journal.jsonl`, `data/m7_b4/situations.csv`, `data/m7_b4/blind_proof.json` and `data/processed/m7_messages_meta.json`.
- **How a message is written:** one clean call per message, in a fresh session, from only an everyday situation and one of 16 guest profiles (age, mood, how they type); at most 25 final messages from each (max 19). The writer never sees the labelling guide, the label names, the 23 intents, the LLM prompt, any training/validation/test message, any tool or the repo: `blind_proof.json` (with the real writer system prompt) shows the clean call sends 0 tools, no `CLAUDE.md`, no skill and no repo path (729 characters of system text; it says "hotel guest" as its task), against 12 tools and 52,219 characters for a plain opencode run. Situations use everyday words, with no label name and no example copied from the guide; code and a separate reviewer context check them before use. Messages are kept word for word, with only spaces at the ends removed; invented names and details only.
- **Off-list, two groups:** half (25 final) are kinds the LLM prompt lists (`in_prompt`: the 8 kinds in its off-list line) and half (25 final) are real hotel needs it does not list (`not_in_prompt`: 8 other kinds, such as locked out, a parcel, a job). The `off_list_kind` column records which is which, so X2 reports them apart. The E1 prompt writer had seen the listed kinds, so the `in_prompt` off-list numbers may be too good; `not_in_prompt` is the fairer test.
- **Labels:** our fresh judge context labels each message from its text and the guide only, without seeing the situation or the intended label (287 of 310 agreed with the intended label). Opus labels a shuffled id,text file independently from the text and the guide only (Ricardo, 2026-12-20): it agreed with the intended label on 303 of 310 and with our label on 292 of 310; all three agreed on 286 of 310. The 24 disagreements among the three were each settled in a fresh context with the guide, text and candidate labels alphabetically, allowed to answer `drop` if ambiguous, with a short reason recorded in the journal (`opus_settle`); 0 were dropped as ambiguous. Our labeller is the same DeepSeek model as the writer, a limit stated in the review, audit and PR; Opus is a different model but still a model. Never use Gemini for labelling. Final labels: 200 in-list and 50 off-list (25 of each group); 4 messages moved from intended in-list to off-list and 4 the other way.
- **Near-copies and the drop rule:** fixed before generating. Any message 0.9 or more similar (either score) to training, validation or test data by the one M1 similarity tool is replaced with a new call for the same situation and profile (at most 3 tries); the count replaced by cause is reported (0 were replaced). The drop rule uses final labels: in-list keeps 200 by dropping from the largest intent (ties alphabetically) by rank; off-list keeps the 25 lowest ranks of each group; the final file is sorted by rank. It dropped 60 messages: 30 in-list, 16 `in_prompt` and 14 `not_in_prompt`.
- **Link with [issue #33](https://github.com/ricardoo022/hotel-intent-router/issues/33):** it asks for about 50 messages from people who never saw the guide, at least 2 per intent. B4 now uses an AI writer (Ricardo, 2026-12-20), so it no longer answers that issue for people; X2 still gives the model-against-LLM gap the issue asks for, using E1's prompt rather than M3's. Ricardo decides what to do with the issue.
- **Size, checked again 2026-12-20:** still M. The calls are scripted, so the 2 days are build and checks, not waiting for people.
- **Acceptance criteria:**
  - The writer call has no guide, label names, 23 intents, LLM prompt, training/validation/test messages, tools or repo access, proven before generation and on every journal line; it is DeepSeek V4.1 through opencode, one call per message.
  - At least 10 different guest profiles (16 used) and at most 25 final messages from each (max 19). Reported: profiles, messages per profile, and distinct situations.
  - A separate reviewer context checks every situation before use; code refuses label names, banned words, guide phrases and duplicates.
  - Messages are kept word for word, with only spaces at the ends removed; invented names and details only.
  - Labels come from text and guide only, checked by fresh contexts of the same model (stated as a limit), never Gemini; Opus independently labels the shuffled id,text file; disagreements among Opus, our labels and the intended label settled in a fresh context with reasons recorded.
  - No message is 0.9 or more similar to training, validation or test data, with the one M1 similarity tool; near-copies are replaced. No new message is 0.9 or more similar to another new message.
  - The final set has 200 in-list and 50 off-list messages by final label, 25 of each off-list group; per-intent counts reported (7 to 9 each, none below 4; `human_agent` 7); the drop rule was written before collecting.
  - Nobody building E1, X1 or B3 opens the file, and it is frozen before X2.

**X2 · Experiment: the three modes on new messages** · M
- **Question:** how do the three modes compare on accuracy, money and time, and does the hybrid meet the success measure?
- **The messages are AI-written:** by DeepSeek V4.1, one clean call per message, blind to the guide (B4). The same model also labels the messages and reviews this work; that same-model limit is stated with the results in the audit, the review and the video, and the result and the video say "AI-written messages", never "messages written by people". Each AI text may be cleaner than a real guest's, so the LLM and the hybrid may look better than on real traffic.
- **Hypothesis:** the hybrid meets both parts of the success measure. Wrong if either fails.
- **Caveat to state with the results (2026-12-20):** X2 uses E1's prompt, whose writer had seen the labelling guide's off-list kinds, so the LLM's and the hybrid's off-list numbers may be too good.
- **Method:** run four setups once each through the B3 app, on the same 250 messages. The setups take turns on each message, in an order fixed before the run, so a slow hour at the provider affects them alike.

| Setup | Off-list handling | Used for |
|---|---|---|
| Model only, no threshold | None: every message gets an action, so it catches 0 off-list | **The primary comparison** (part 1) |
| Model only, M4 threshold | Confidence below 0.439642 goes to reception | Reported beside it; its off-list result is the model's own |
| LLM only | E1's "none of these" goes to reception | Part 2, and the cost and time saved |
| Hybrid | Below X1's cut-off, E1's "none of these" goes to reception | Both parts |

- **Why the primary one has no threshold:** it is the harder one to beat in-list. On validation it gets 194 of 230 right, against 191 with the threshold, which sends 3 right answers to reception.
- **Frozen in a commit before the first call:** the model, its temperature and the service; the M4 threshold and X1's cut-off; E1's prompt, the LLM and its settings; the app with its time limits, retries and LLM call limit; B4's messages and labels; the scoring; and the order of the setups. The call limit is high enough for all 250 messages with normal retries.
- **Decision it produces:**

| Result | Decision |
|---|---|
| Both parts pass, and the interval of the gap stays within 5 points | The hybrid |
| Both parts pass, but the interval goes beyond 5 points | The hybrid, described as uncertain on closeness to the LLM |
| Either part fails, and the LLM alone has higher in-list accuracy than the model alone | The LLM alone, with its cost stated. The report names the part that failed and shows the hybrid's numbers beside it |
| Either part fails, and the LLM alone does not have higher in-list accuracy than the model alone | No setup is chosen by rule; Ricardo decides |

  The share sent to the LLM doesn't change the decision; it is reported beside it. No limit moves after the run, and the cut-off is not tuned again on these messages.
- **Size and timebox:** M, 2 days. It was S with a 1-day timebox, but S is at most half a day, and the item now has four setups.
- **Cost:** at most 500 paid calls before retries (250 for LLM only, up to 250 for the hybrid), about $0.54 at M3 E1's average price. Ask Ricardo first.
- **Acceptance criteria:**
  - **One run.** A technical stop resumes at the first message without a result; no message is run again because of its answer. Any stop is reported.
  - **Accuracy.** For the four setups: in-list accuracy and macro-F1 (averaged over the 23 intents) with 95% intervals. For part 1, the McNemar p-value and how many messages only one setup got right. For part 2, the gap with its paired 95% interval (the same messages resampled for both setups).
  - **Off-list.** Scored apart for the four setups: how many of the 50 are caught, with a 95% interval, and how many of those reached reception only because of a failure. Also reported apart for each group of 25 (`in_prompt`, kinds E1's prompt lists; `not_in_prompt`, kinds it does not), with the `in_prompt` caveat.
  - **Share sent to the LLM.** For the hybrid, on in-list messages and on all 250, each with its 95% interval, next to the LLM cost and the mean time saved against the LLM alone.
  - **Time.** Measured by the app in the same way for every setup: from receiving the message to the final action, one message at a time, on the same machine, with warm-up messages not counted and retries and waits counted. Mean, median and 95th percentile per setup, and the same per path with the number of messages. Next to the numbers: the LLM path includes the internet and the provider, the model path stays on this Mac; and the hybrid's median can hide its slow LLM path, so read it with the mean and the 95th percentile.
  - **Money.** LLM cost per 1,000 messages at 20% off-list, the share in this set. It is a choice, not a measured hotel share, so the average cost of an in-list and an off-list message is given too. The small model's hosting cost is **not** counted, and the report says so: its $0 means no LLM fees, not free.
  - **Failures.** Invalid answers, retries, failed calls, tries without a reported cost and messages sent to reception by a failure are counted per setup.
  - The M4 test set is not used.

### What the result can and cannot support

- **Can:** how these four setups did on accuracy, LLM cost and time, on 250 AI-written messages for given situations, on the days and the machine of the run.
- **Only the one LLM tested** (`google/gemini-3.8-flash`, with E1's prompt). Nothing about "frontier LLMs" or LLMs in general.
- **Not that the small model alone matches the LLM.** On the M4 test it got 77.7% of in-list messages right, the LLM 99.3%. A hybrid that passes is the model and the LLM together.
- **Not real hotel traffic.** An AI writer answered situations we chose (the writer, labellers and reviewers are the same model), and the intent mix and 20% off-list are ours.
- **Not per intent.** An intent may have only 4 messages.
- **Not the total cost.** Hosting is not counted.

### Order and dependencies

E1 → X1 → X2. B3 was built first, on 2026-12-18 and 2026-12-19, with a provisional prompt and cut-off; its replay criterion is met in PR #62 (merged), and the replay is agreement with X1's table, not an accuracy result. B4's messages can be collected at any time after the plan is agreed, but they stay unopened until X1's cut-off is frozen. Labelling comes after that, and the set is frozen before X2. M5 is done.

### Risks and assumptions

- **B4 is the first item under the new spec workflow (2026-12-20, `docs/data-audit.md`).** Its spec is a page for Ricardo plus a design for the agent, and the build waits until he types `approved`.
- **Part 2 may fail even if X1 passes.** On validation with the old prompt, the hybrid at 0.90 is 2.2 points below the LLM alone. The model did worse on the M4 test than on validation, so the gap may grow on new messages.
- **The hybrid may send more than a third to the LLM on new messages.** At 0.90 it already sends 32.2% on validation. On the M4 test, 9.8% of in-list messages fell below the M4 threshold, against 4.8% on validation, so the model is less sure on messages it wasn't tuned on. Nothing fails if the share goes up, but the saving gets smaller.
- **The cut-off rule and the success measure changed after numbers were seen** (see the success measure). X2's messages are the independent check.
- **A clear pass on part 2 needs a small gap.** With 200 messages, a gap of 3 points (6 messages) already gives an interval of about 1 to 5.5 points if the LLM is right on every message where the two differ. "Uncertain" is a likely result.
- **Confident mistakes are not rescued.** The LLM only sees unsure messages. On validation, 5 of the 156 in-list messages kept at 0.90 were wrong and 14 of 50 off-list messages were kept.
- **Validation flatters.** The model fell from 84% right on validation to 78% on test, so expect the hybrid to fall too.
- **The cut-off rests on 230 + 50 messages** already used for the temperature and the M4 threshold, and its candidate list was written after the simulation.
- **The LLM's near-perfect score** comes from messages written from the same definitions it is given (audit, M4 E1). Real guests may differ. On B4, the messages are AI-written by a different model, but the same model labels them and reviews this work.
- **The LLM can answer the same message differently** in the LLM-only and hybrid runs, even at temperature 0. Each setup keeps its own answer, and the report counts how often they differ.
- **Messages from one AI writer model, or for one situation, are alike.** They tell us less than the same number of unrelated messages, so the 95% intervals may be too narrow; and because the same model labels and reviews them, it may share the writer's reading.
- **The AI writer is not a person.** Its messages may be cleaner and more direct than a real guest's; the video must say AI-written.
- **Privacy:** messages sent to the LLM leave the Mac and go to the provider. To solve before real guests.

### Early numbers (simulation, 2026-12-16, extended and rechecked 2026-12-18)

Saved M3 and M4 answers on synthetic val, 230 in-list and 50 off-list messages, with the old LLM prompt (no "none" answer). No script in the repo yet; X1 replaces this table. Read it as a ceiling: the old prompt got all 230 right, and the new one may wrongly answer "none". On these numbers X1's rule picks 0.90, the highest listed cut-off that meets both limits.

| Setup | In-list right | Sent to the LLM (in-list) | Off-list reaching the LLM | Meets both X1 limits |
|---|---|---|---|---|
| Model alone, no threshold | 194 (84.3%) | 0% | 0 of 50 | — |
| Cut-off 0.60 | 214 (93.0%) | 14.8% | 16 of 50 | no |
| Cut-off 0.65 | 215 (93.5%) | 17.4% | 23 of 50 | no |
| Cut-off 0.70 | 215 (93.5%) | 20.4% | 24 of 50 | no |
| Cut-off 0.75 | 218 (94.8%) | 22.2% | 26 of 50 | no |
| 0.76 (not in X1's list) | 219 (95.2%) | 23.0% | 27 of 50 | yes, exactly at the minimum |
| Cut-off 0.80 | 220 (95.7%) | 24.8% | 27 of 50 | yes |
| Cut-off 0.85 | 221 (96.1%) | 27.4% | 30 of 50 | yes |
| Cut-off 0.90 | 225 (97.8%) | 32.2% | 36 of 50 | yes, the rule's pick |
| Cut-off 0.95 | 227 (98.7%) | 40.9% | 40 of 50 | no |
| LLM alone | 230 (100%) | 100% | 50 of 50 | — |
