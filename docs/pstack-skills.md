# pstack skills: what each does and when to use it

pstack v0.15.48. Every skill is called as `/pstack:<name>` (or just `/<name>`).
Note: `disable-model-invocation` was flipped to `false` in the plugin cache on 2026-11-25, so Claude can also call these itself. A plugin update resets that.

## 1. Understand something

| Skill | What it does | Use when |
| --- | --- | --- |
| `how` | Explains how code works: runtime flow, layers, who owns what | "How does X work?", before changing a subsystem, "where should this live?" |
| `why` | Cited read on why something is the way it is: decisions, tradeoffs, regressions | "Why did we pick Y?", postmortems, "why this threshold?" |
| `teach` | Runs `how` + `why` and weaves them into one plain explanation | You want to really understand a change or subsystem |
| `bro` | Restates the last message in plain words, no jargon | An answer was too technical |
| `in-your-own-words` | Claude restates what it thinks your goal and problem are | Check Claude understood you before it starts |
| `reframe` | Teaches the expert vocabulary for what you are building, then rewrites your description with it | You lack the words for an idea, or want ideas from neighbouring fields |

## 2. Catch up and remember

| Skill | What it does | Use when |
| --- | --- | --- |
| `ketchup` | Plain-words summary of what changed since your last message + every item waiting on you | You stepped away from a long chat |
| `ketchup-video` | Same as `ketchup`, as a short subtitled slide video | You prefer watching to reading |
| `recall` | Rebuilds your recent working context from chat history and live state | "Where did I leave off?", resuming work |
| `reflect` | Mines the current chat for lessons and turns each into an edit on an existing skill | End of a session with corrections worth keeping |
| `show-me-your-work` | Keeps a TSV log, one row per decision (what, why, evidence, result) | Long or unattended runs a human reviews later |

## 3. Plan and design before code

| Skill | What it does | Use when |
| --- | --- | --- |
| `architect` | Sketches types, signatures and modules first, then stays in the loop | Non-trivial work where the wrong shape would be costly |
| `figure-it-out` | Builds an auditable playbook with a hypothesis loop and decision log | Big migrations or ambitious multi-part changes with no narrower skill |
| `sharpen` | Makes a task deeper (not bigger) and rewrites the prompt | A request feels vague or shallow |
| `statechart` | Checks a TLA+ model of a state machine, draws it, gives shortest path to each rule break | Flows, protocols, services that move between states |

## 4. Try many options in parallel

| Skill | What it does | Use when |
| --- | --- | --- |
| `arena` | N candidates do the same task; pick the best, graft in the losers' best parts | One attempt would lock in the wrong shape |
| `swarm` | N parallel workers, one combined report | Parallel coverage, exploration, many independent checks |

## 5. Review and find what breaks

| Skill | What it does | Use when |
| --- | --- | --- |
| `interrogate` | Adversaries (several models) try to break a change; only findings proven by a run survive | "Tear this apart", adversarial or multi-model review |
| `blast-radius` | Finds what a change could break outside the diff, proves safety by running code | Small diff you don't trust, "what could this break?" |
| `no-comments` | Runs the Comment Sicko agent to delete needless comments, encodes real constraints | Code has too many or workaround comments |
| `benchmark-checklist` | Vets a perf measurement before you report it | Reporting a speedup or regression |

## 6. Prove it works (verification)

| Skill | What it does | Use when |
| --- | --- | --- |
| `tdd` | Test-first loop | You ask for TDD/a failing test, or the bug has a cheap local test |
| `create-verification-skill` | Generates a project skill that drives the app like a user (UI, CLI, service) | The project has no scripted way to prove behaviour |
| `maintain-verification-skill` | Audits that verification skill against the code, one PR of fixes | Periodically, or after big changes |
| `create-formal-verification-skill` | Generates a project skill that formally verifies risky code (races, state machines, parsers) | Tests can't reach the costly bugs |
| `maintain-formal-verification-skill` | Updates the formal model after code changes; says drift vs real bug | After merges that touched verified code |

## 7. Stop repeated mistakes

| Skill | What it does | Use when |
| --- | --- | --- |
| `correct` | Makes a repeated agent mistake impossible: architecture → types → lint → test → docs, proven on a past mistake | Each time you correct the agent for the same thing |
| `automate-me` | Drafts or updates your personal `-mode` skill from your preferences and transcripts | Capture how you work (e.g. refresh `ricardo-mode`) |

## 8. Writing

| Skill | What it does | Use when |
| --- | --- | --- |
| `unslop` | Cuts AI tells from any text | Before posting anything written by Claude (e.g. LinkedIn posts) |
| `technical-writing` | Layered docs standard (Diátaxis, Google style, Simplified English) | Docs, READMEs, PR descriptions, commit messages |

## 9. Setup and modes

| Skill | What it does | Use when |
| --- | --- | --- |
| `setup-pstack` | Picks which model runs each pstack role and the reasoning budget | Changing pstack models (writes `~/.claude/rules/pstack-models.md`) |
| `poteto-help` | Guide to pstack and picking the right skill | Not sure which skill fits |
| `poteto-mode` | The author's working style: concise, deliberate subagents, verified work | You want that full style for a session |

## 10. Other / niche

| Skill | What it does | Use when |
| --- | --- | --- |
| `typescript-best-practices` | TS rules | Editing `.ts`/`.tsx` (not used in this Python project) |
| `make-bot-ui` | UI that wakes a Grok bot over a webhook | Building a Grok bot UI (niche) |

## 11. Principles (short rules, applied in the moment)

| Principle | Apply when |
| --- | --- |
| `attack-the-premise` | 2+ fixes sharing one assumption failed the same check: test the assumption itself |
| `boundary-discipline` | Wiring validation/errors: guard at the edges (CLI, config, network), trust internals |
| `build-the-lever` | Any non-trivial work: write the script/tool that does or proves it, not by hand |
| `encode-lessons-in-structure` | Same instruction written twice: make it a lint, check or script |
| `exhaust-the-design-space` | Novel decision with no precedent: build 2–3 prototypes and compare |
| `experience-first` | Scope tradeoffs: fewer, polished features over many rough ones |
| `explain-the-number` | Before trusting any metric (accuracy, latency): find what limits it, rule out measuring the wrong thing |
| `fix-root-causes` | Debugging: fix where it first went wrong, not where it shows |
| `foundational-thinking` | Before logic: get data structures and types right first |
| `guard-the-context-window` | Context filling up: bulk to subagents, summaries in main thread |
| `laziness-protocol` | Tempted to add layers: prefer deletion and the smallest change |
| `make-operations-idempotent` | Steps that may crash/retry: same end state on rerun |
| `migrate-callers-then-delete-legacy-apis` | New internal API: move callers and delete the old one together |
| `minimize-reader-load` | Code hard to follow: collapse one-caller wrappers, shrink mutable state |
| `model-the-domain` | Stateful or branch-heavy code: model the domain explicitly |
| `never-block-on-the-human` | About to ask "should I do X?" on reversible work: just do it |
| `outcome-oriented-execution` | Planned rewrites: go to the target, skip throwaway compatibility code |
| `prove-it-works` | Before saying done: check the real artifact, not "it compiles" |
| `redesign-from-first-principles` | New requirement into an existing design: redesign, don't bolt on |
| `separate-before-serializing-shared-state` | Concurrent writers: remove the sharing before adding locks |
| `sequence-verifiable-units` | Multi-step work: small units, each checked before the next |
| `subtract-before-you-add` | Before adding: remove dead code and stubs first |
| `test-behavior-not-implementation` | Writing tests: assert what users observe, not internals |
| `type-system-discipline` | Designing types: make illegal states unrepresentable, parse at boundaries |

## Agents (launched by skills, or directly)

| Agent | Role |
| --- | --- |
| `pstack:poteto-agent` | Helper subagent during a `/poteto-mode` run |
| `pstack:comment-sicko` | Comment hater used by `/no-comments` |

## Skills per workflow step

Decided 2026-11-25: pstack is the development toolkit. Project skills that overlapped with it were deleted (brainstorming, test-driven-development, systematic-debugging, verification-before-completion, executing-plans, code-review helpers, worktree/branch helpers, subagent helpers, writing-skills, writing-pull-requests). Kept: the ML skills and the skills written for this repo. Steps are the workflow table in `CLAUDE.md`.

| # | Step | Project skill (kept) | pstack skill | Note |
| --- | --- | --- | --- | --- |
| 1 | Analyse | `ml-science-discipline` | `principle-explain-the-number` | Use whenever a notebook reports a score |
| 2 | Decide | `ml-decision-review` | `sharpen`; `reframe`, `principle-exhaust-the-design-space` on request | Still one question at a time, user decides |
| 3 | Spec | — | `architect` | Data specs stay short; `architect` matters most for M3 training and M5 ONNX export |
| 4 | Plan | `writing-plans` (no code) | — | Don't use `figure-it-out`: it would split plans out of `milestones.md` |
| 5 | Build | `huggingface-trackio` (M3) | `tdd`, `principle-sequence-verifiable-units` | `pstack:tdd` skips tests when "unclear or expensive"; our rule still wins: a failing test first for every behaviour change |
| 5b | Debug | — | `principle-fix-root-causes`; `principle-attack-the-premise` after 2 failed fixes | — |
| 6 | Verify | `validate-data`, `ml-decision-review` | `principle-prove-it-works`; `benchmark-checklist` for every latency/cost number (M5, M6) | The post's claim is "faster and cheaper"; that number must survive scrutiny |
| 7 | Review | `ml-decision-review`, `tdd` (writing tests); agents `ml-judge`, `code-reviewer` (sonnet) | `interrogate` for high-stakes PRs (synthetic test set, final M4 results); `blast-radius` for small diffs you don't trust | `interrogate` runs fable/opus reviewers (costly), but it is the "judge from a different model" `CLAUDE.md` asks for on those PRs |
| 8 | PR | `syncing-docs` | `technical-writing`, `unslop` | PR proof format comes from the global working style and its `pr-proof.py` hook |
| 9 | Post | `dataviz`, `validate-data`, `ml-decision-review` | `unslop`, `principle-explain-the-number` | `unslop` on all post text |
| — | Any time | `discernment-nudge` (automatic) | `ketchup`, `recall`, `bro`, `reflect`, `correct` | On request only; session helpers, not workflow steps |

Subagent rule still applies: `arena`, `swarm` and `interrogate` spawn agents, so ask first (see `AGENTS.md`).
