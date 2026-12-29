## M1.2 · X1: how the similarity check treats synthetic messages

## In short

M1.2 will write about 870 synthetic hotel messages to score the model on. They must not be Bitext in disguise. This PR runs an experiment to decide how the "too similar to Bitext" check works, before any of those messages are written. The experiment found that names and numbers make a copied Bitext sentence look *less* similar, so the check as planned would miss it. The check gets a second pass that ignores words Bitext never uses.

| Message A | Message B | Plain score | Second pass | Caught at 0.9? |
|---|---|---|---|---|
| I want to cancel my hotel reservation | …same + `XQ7731 for Wojciechowski` | 0.619 vs Bitext | 0.895 | no (a floor, see limits) |
| how can I book a parking space at the hotel | …same + `for 14-16 February` | 0.803 vs Bitext | 0.924 | yes, by the second pass |
| Hi, I am Ingrid Solberg, booking HX-4412, can I bring my cat? | same with Tomasz Nowak, QP-0917 | 0.638 | 1.000 | yes, by the second pass |
| can I bring my parrot | can I bring my spaniel | 0.433 | 1.000 | yes, **wrongly**: listed for review |

## Why

The plan's M1.2 goal is two synthetic sets (validation and test) with no message ≥ 0.9 similar to Bitext, to each other, or within a set. Item X1 had two open questions: (a) compare a message with Bitext rows of its own intent only, or with all rows? (b) do new names, dates and letters like "ø" distort the score? The check script (B1) can't be written until these are settled.

Plan: [`M1.2`](docs/superpowers/plans/milestones.md) · Items: X1 · Decisions: [data-audit 2026-11-21 "X1: how the synthetic check works"](docs/data-audit.md) · Unblocks: B1 (the check script)

## What changed in the code

No code in `src/` or `scripts/`. The experiment is notebook 08. The check itself is built in B1.

The rule decided here, as tested in [notebook 08](notebooks/08_synthetic_similarity_check.ipynb) §3a:

```python
bitext_words = {w for t in p.cleaned.text for w in normalize(t).split()}
def known_words_only(t):
    return " ".join(w for w in normalize(t).split() if w in bitext_words)
drafts["reject_either"] = drafts.reject_plain | (drafts.sim_all_known >= THRESHOLD)
```
A message is too similar if its plain score **or** its score with every non-Bitext word removed is ≥ 0.9.

## Other changes

- `notebooks/08_synthetic_similarity_check.ipynb`: new. 54 throw-away drafts written by Claude (35 different, 9 in Bitext style, 4 Bitext sentences padded with names, 6 off-list), measured against the M1.1 similarity tool. Ends with a Findings section and one assert per cited number.
- `docs/data-audit.md`: new decisions-log entry for X1 with **Affects:** lines. Also fixed the earlier wording on who wrote the messages: it is recorded in the report, not as a column.
- `docs/superpowers/plans/milestones.md`: B1 acceptance criteria now include the scope, the second pass, a list of second-pass-only rejections and a list of the 0.8–0.9 band. B2 adds a hand review of the 0.8–0.9 band. The risk note is updated and the status line says "X1 done; next: B1".
- `CLAUDE.md`: notebook 08 added to the layout notes. A line `Communication SOP (always follow): @~/.claude/CLAUDE.md` was added outside this session and is included at the user's request ("commit all").
- `.codegraph/.gitignore`: tracked so the local code-index tool's database stays out of git.
- `docs/prs/pr_M1.2-X1.md`: this description.

### Unchanged on purpose

- `normalize` (ø, ł, æ, ß become spaces): Bitext has no non-ASCII characters, so a change can't move any M1.1 number, and the effect is small (0.875 / 0.898 on two name pairs). It also leaves the tested M1.1 code alone.
- M1.1 outputs and tests: nothing in `src/` changed; 59 tests pass as before.
- The 0.9 threshold: X1 changes *what* is compared, not the line.

## Proof that it is done

X1 is an experiment, so its "criteria" are the plan's question, method and decision. A test can't express "which scope is better on these drafts", so the proof is the executed notebook with asserts.

### Acceptance criteria

| Item | Criterion (from milestones.md) | Done? | Proof type | Proof | Result |
|---|---|---|---|---|---|
| X1 | (a) same intent vs all: compare results | ✅ | notebook | §2, asserts §6 | both reject 0 of 41 different/off-list; all-intent +1 (a mislabelled Bitext-style control, 0.978); 25k vs 16,805: same count (7 vs 7) |
| X1 | (b) each message with and without its names/numbers | ✅ | notebook | §3, §3a | names *lower* similarity (1.000 → 0.664); plain catches 1/4 padded, second pass 3/4; 0/41 different rejected |
| X1 | show the "ø"/"ł" cases | ✅ | notebook | §3b | "Søren" → "s ren"; 0.875 / 0.898; Bitext non-ASCII: none |
| X1 | hypothesis (b) wrong if > ~1 in 10 different drafts cross 0.9 | ✅ | notebook | §3 | 0 of 41 |
| X1 | shortcut list from Bitext train, with counts | ✅ | notebook | §4a (20 words asserted against the rule), §4b (7 typo probes asserted) | e.g. travel 155, changed 100, dates 99, all 100% cancel; Madrid 1,555 rows over 5 intents |
| X1 | decision logged in audit with **Affects:** | ✅ | doc | data-audit 2026-11-21 X1 entry | — |
| X1 | if normalization changes, M1.1 numbers must not move | ✅ (not changed) | — | — | — |

Criteria proven by a notebook, not a test: all of them. They compare scopes and show real examples on throw-away drafts, which is exactly what the skill reserves notebooks for. B1 will turn the decided rule into tested code.

Items marked done in `milestones.md`: X1.

### Tests

- Full suite: `uv run pytest -q` → 59 passed (before this work: 59 passed). No new tests: no code changed.

### New tests fail when the code is broken

No new tests (no code). The notebook's asserts did catch a real error during the work: a count that changed from 6 to 7 when the padded drafts were added.

### Reproducible: same input → same output

| Output | Run 1 | Run 2 | Identical? |
|---|---|---|---|
| [notebook 08](notebooks/08_synthetic_similarity_check.ipynb) | executed headless | executed headless | ✅ 20 code cells, 0 differences (`compare_notebook_runs.py`); committed copy also 0 differences |

### Numbers that show it works

| Measure | Plain check (as planned) | With second pass | Source |
|---|---|---|---|
| Padded Bitext sentences caught | 1 of 4 | 3 of 4 | §3a |
| Different/off-list drafts wrongly rejected | 0 of 41 | 0 of 41 | §3a |
| Name-swapped twin caught | no (0.638) | yes (1.000) | §5 |
| Bitext-style controls passing under 0.9 | 3 of 9 | 3 of 9 | §2, §6 |

## Reviews

### ML review

| Decision | Self-review | Agent as a judge (`ml-judge`, sonnet) | Disagreement? | User decision |
|---|---|---|---|---|
| 1. All 25k rows, any intent | Accept | Accept; two claims overstated (0.978 is a control, "same drafts" is only same count) | wording | fixed in `8968603` |
| 2. Second pass, all three checks | Accept with caveats (a floor; list second-pass-only rejections) | Same, plus: 3 of 9 Bitext-style controls pass and the second pass doesn't help, so hand-review the 0.8–0.9 band | judge went further | fixed: stated plainly; hand review added to B2/B3 (`8968603`) |
| 2b. Wrongful rejections | stated "cat vs parrot" as a risk | claimed but not shown | judge right ("cat" is a Bitext word) | fixed: real cases shown (parrot/spaniel, sauna/kayak → 1.000) |
| 3. Normalization unchanged | Accept | Accept; mention Łukasz 0.898 | minor | fixed |
| 4. Shortcut list | Accept (side words are judgement) | "Madrid in 6 reservation intents" wrong; typos don't meet ≥ 20 rows; list mostly unasserted | I was wrong on Madrid | fixed: Madrid = 5 intents incl. facilities; typo probes split out; whole list asserted |

The judge ran in a fresh context with only the diff, notebook 08, data-audit, plan, M1 spec, M1.2 plan section and `similarity.py`, told to look for problems. Its prompt was written in this session, not copied from `reviewer.md`.

### Code review

Not run: the PR has no code in `src/` or `scripts/`, only a notebook with asserts and docs. B1 (the check script) gets the `code-reviewer` agent.

## Known limitations

- **The check is a floor, not a guarantee.** Bitext-style text can score 0.89 and pass. Mitigation: B2/B3 read every message at 0.8–0.9 by hand, and the report gives that share.
- **Small, same-writer evidence.** 54 drafts by the same model that will write the sets, with 4 padded drafts and 2 twin pairs. They show how the check works, not how often the real writer slips.
- **The second pass can reject wrongly** when the only difference is a word Bitext never uses. B1 lists every such rejection for review.
- **Choosing side words over key words for the shortcut list** is Claude's judgement. The counts are asserted; the choice is not.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
