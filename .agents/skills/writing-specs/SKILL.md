---
name: writing-specs
description: Use when you have a spec or requirements for a multi-step task, before touching code
---

# Writing Plans

## Overview

Write comprehensive implementation plans assuming the engineer has zero context for our codebase and questionable taste. Document everything they need to know: which files to touch for each task, signatures, test behaviours, docs they might need to check, how to test it. Give them the whole plan as bite-sized tasks. DRY. YAGNI. TDD. Frequent commits.

Assume they are a skilled developer, but know almost nothing about our toolset or problem domain. Assume they don't know good test design very well.

**Announce at start:** "I'm using the writing-plans skill to create the implementation plan."

**Context:** If working in an isolated worktree, it should have been created via the `superpowers:using-git-worktrees` skill at execution time.

**Save specs to:** new items use `docs/product-specs/<item>.html` (the page) and `docs/design-docs/<item>.md` (the design); `<item>` like `m3-b2`. Old items keep `docs/superpowers/specs/<item>.md`. The CI spec check reads these folders. `docs/superpowers/plans/milestones.md` holds the milestone plans, not specs.

## Two documents

1. First ask the open questions, one at a time, and say what is wrong with the idea.
2. Write `docs/product-specs/<item>.html` from `templates/page.html`: visual, one page, plain words, a WHEN/SHALL table, risks and data changes, not changing, PR plan.
3. Write `docs/design-docs/<item>.md` from `templates/design.md`: the full detail. CI fails when an `index.md` does not list the item's files.
4. Split any PR row over 400 lines before showing anything.
5. Show the page to the user and stop. Wait for them to type `approved` (or `approve <item>`); `run-item` says who records it in each agent tool.

## Scope Check

If the spec covers multiple independent subsystems, it should have been broken into sub-project specs during brainstorming. If it wasn't, suggest breaking this into separate plans — one per subsystem. Each plan should produce working, testable software on its own.

## PR plan

Every spec ends with a table under a heading that is exactly `## PR plan`. CI fails a PR whose added or changed spec (in `docs/superpowers/specs/`) lacks it or has a row without a number.

**Code lines** = lines added + deleted under `src/`, `scripts/` and `tests/`. Target about 400 per PR. A row estimated well over 400 must be split into more rows, each a vertical slice: a thin piece that works end to end, merges alone and passes tests. CI warns over 400 and fails over 600.

The spec check uses the same limits, read from `pr_size.py`: a plan row over 400 warns, over 600 fails.

Real example: M3 B2 shipped as one PR (#35) of 3,424 code lines. It could have been planned as three slices. The split was never built; each number is what that part of #35 measured:

| PR | What it delivers (works end to end on its own) | Estimated code lines |
|---|---|---|
| 1 | Load non-Claude messages: write, filter and check them | 2,391 |
| 2 | Train on them: both trainers take the new rows | 479 |
| 3 | Score and compare: split accuracy by closeness, check the committed results | 554 |

Row 1 is still far over 400, so split it again, for example: intake and filtering on a saved raw file, then the model call that writes that file, then the blind label check.

## What the PR will have to show (this repo)

Every spec has these sections, decided before building. The PR description (layout in `run-item`) is written from them.

- **Why and problem:** why now, and the concrete problem this solves, with one real example from the repo.
- **Not changing:** what stays as it is on purpose, each with its reason.
- **Proof:** the before value, how the after value is measured, and what result would mean "it did not work".
- **Control** (any model or data claim): a run that must not reach the real result. Default: retrain with the labels of the new rows shuffled, many times (scikit-learn's permutation test shuffles all labels 1,000 times; shuffling only the new rows is our adaptation). State the number of runs, the seeds and the pass rule before seeing any result. With `n` runs, the smallest p-value you can report is `1/(n+1)`. If a model is too costly for this, say so and say the PR will report "Controls: not run". No model or data claim: write "No control: no model or data claim".

## File Structure

Before defining tasks, map out which files will be created or modified and what each one is responsible for. This is where decomposition decisions get locked in.

- Design units with clear boundaries and well-defined interfaces. Each file should have one clear responsibility.
- You reason best about code you can hold in context at once, and your edits are more reliable when files are focused. Prefer smaller, focused files over large ones that do too much.
- Files that change together should live together. Split by responsibility, not by technical layer.
- In existing codebases, follow established patterns. If the codebase uses large files, don't unilaterally restructure - but if a file you're modifying has grown unwieldy, including a split in the plan is reasonable.

This structure informs the task decomposition. Each task should produce self-contained changes that make sense independently.

## Task Right-Sizing

A task is the smallest unit that carries its own test cycle and is worth a
fresh reviewer's gate. When drawing task boundaries: fold setup,
configuration, scaffolding, and documentation steps into the task whose
deliverable needs them; split only where a reviewer could meaningfully
reject one task while approving its neighbor. Each task ends with an
independently testable deliverable.

## Bite-Sized Task Granularity

**Each step is one action (2-5 minutes):**
- "Write the failing test" - step
- "Run it to make sure it fails" - step
- "Implement the minimal code to make the test pass" - step
- "Run the tests and make sure they pass" - step
- "Commit" - step

## Plan Document Header

**Every plan MUST start with this header:**

```markdown
# [Feature Name] Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** [One sentence describing what this builds]

**Architecture:** [2-3 sentences about approach]

**Tech Stack:** [Key technologies/libraries]

## Global Constraints

[The spec's project-wide requirements — version floors, dependency limits,
naming and copy rules, platform requirements — one line each, with exact
values copied verbatim from the spec. Every task's requirements implicitly
include this section.]

---
```

## Task Structure

````markdown
### Task N: [Component Name]

**Files:**
- Create: `exact/path/to/file.py`
- Modify: `exact/path/to/existing.py:123-145`
- Test: `tests/exact/path/to/test.py`

**Interfaces:**
- Consumes: [what this task uses from earlier tasks — exact signatures]
- Produces: [what later tasks rely on — exact function names, parameter
  and return types. A task's implementer sees only their own task; this
  block is how they learn the names and types neighboring tasks use.]

- [ ] **Step 1: Write the failing test**

`test_specific_behavior`: given [input], the caller observes [expected result].

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/path/test.py::test_name -v`
Expected: FAIL with "function not defined"

- [ ] **Step 3: Write minimal implementation**

`function(input: Input) -> Result`: [what it does; edge cases and the result for each]

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/path/test.py::test_name -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/path/test.py src/path/file.py
git commit -m "feat: add specific feature"
```
````

## No Placeholders

Every step must contain the actual content an engineer needs. These are **plan failures** — never write them:
- "TBD", "TODO", "implement later", "fill in details"
- "Add appropriate error handling" / "add validation" / "handle edge cases"
- "Write tests for the above" (without test names and the behaviour each one checks)
- "Similar to Task N" (repeat the details — the engineer may be reading tasks out of order)
- Steps that describe what to do without the files, signatures and edge cases the builder needs
- References to types, functions, or methods not defined in any task

## Remember
- Exact file paths always
- No implementation code in a spec, test code included: files, signatures, test names and behaviours, edge cases, ordered `- [ ]` steps. Code is written in the build phase
- Exact commands with expected output, including the command that proves each acceptance criterion
- DRY, YAGNI, TDD, frequent commits

## Self-Review

After writing the complete plan, look at the spec with fresh eyes and check the plan against it. This is a checklist you run yourself — not a subagent dispatch.

**1. Spec coverage:** Skim each section/requirement in the spec. Can you point to a task that implements it? List any gaps.

**2. Placeholder scan:** Search your plan for red flags — any of the patterns from the "No Placeholders" section above. Fix them.

**3. Type consistency:** Do the types, method signatures, and property names you used in later tasks match what you defined in earlier tasks? A function called `clearLayers()` in Task 3 but `clearFullLayers()` in Task 7 is a bug.

If you find issues, fix them inline. No need to re-review — just fix and move on. If you find a spec requirement with no task, add the task.

## Execution Handoff

After saving the plan, offer execution choice:

**"Plan complete and saved to `docs/superpowers/specs/<item>.md`. Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?"**

**If Subagent-Driven chosen:**
- **REQUIRED SUB-SKILL:** Use superpowers:subagent-driven-development
- Fresh subagent per task + two-stage review

**If Inline Execution chosen:**
- **REQUIRED SUB-SKILL:** Use superpowers:executing-plans
- Batch execution with checkpoints for review
