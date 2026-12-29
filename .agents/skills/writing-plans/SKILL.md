---
name: writing-plans
description: Use when a milestone's design is agreed (spec written and reviewed) and the work needs to be broken into a plan in docs/superpowers/plans/milestones.md, before touching code. Writes ML plans as outcomes, items and acceptance criteria. Never contains code.
---

# Writing plans for ML work

A plan says **what** will be delivered, **why**, and **how we will know it is done**. It never says how to write the code. Code is written in the Build step, test-first, and reviewed there.

**Announce at start:** "I'm using the writing-plans skill to write the plan for <milestone>."

**Where:** one section per milestone in `docs/superpowers/plans/milestones.md` (the single plan file; see `AGENTS.md`).

## Hard rule: no code in the plan

Not allowed: code blocks, function or class names and signatures, test code, shell commands, config snippets.

Allowed, because they are agreed interfaces between milestones: output file paths and their columns (e.g. "`data/processed/bitext_train.csv` with columns text, intent, tags"), the name of a script a later step runs, numeric targets.

Why: a plan full of code fixes the implementation before it is built and hides the decisions inside it; an ML plan's job is to make the outcome, the evidence and the risks visible (Eugene Yan, ML design docs: the design doc describes why/what/how at the level of methodology, with no code; TomTom: acceptance criteria state expected impact, how it is measured and which experiments run).

## Structure of a milestone section

Write these, in this order (based on Eugene Yan's ML design doc sections and TomTom's epic definition):

1. **Goal** — the outcome, in one or two sentences, and why it matters for the project's claim. An outcome, not a list of work.
2. **Success measure** — how we know the milestone worked: numbers, on which data, compared with what (e.g. "beats the M2 baseline on synthetic validation").
3. **In scope / out of scope** — what this milestone does not do, so it doesn't grow.
4. **Inputs** — what it needs from earlier milestones (files, decisions).
5. **Items** — the work, as items of three types (next section).
6. **Order and dependencies** — which items block which. No calendar dates.
7. **Risks and assumptions** — what could make the result misleading, and what we assume. Link the `docs/data-audit.md` item when there is one.
8. **Verified results** (only if a prototype or earlier run exists) — real numbers, with where they came from.

## Item types

ML work mixes building things with finding things out. Use the right type (TomTom splits "new knowledge" and "new feature" stories; Microsoft's ML playbook pairs user stories with research spikes and hypothesis-driven analysis):

| Type | Use when | Write it as |
|---|---|---|
| **Build** | Something that will exist afterwards: data files, a trained model, a script, a report | **What** is delivered · **Why** it is needed · **Who uses it** (a later milestone, the post, the LLM comparison) |
| **Experiment / spike** | A question we can't answer without trying: which threshold, does DistilBERT beat BERT, does dedup cost accuracy | **Question** · **Hypothesis** (what we expect, and what would prove it wrong) · **Method** in words · **Decision it produces** · **Timebox** |
| **Enabler** | Needed but delivers nothing visible on its own: test setup, packaging, tracking | **What** · **Which item it unblocks** |

Every experiment must end in a **written decision** (adopt / reject / change plan), recorded in `docs/data-audit.md` or the plan. Negative results count as done (Data Science PM: a research item is done when findings are presented and documented; Microsoft playbook: hypotheses are documented as accepted or rejected).

## Acceptance criteria

Each item has a short list of acceptance criteria. Each criterion:

- Is **observable from outside**: someone who didn't write it can answer yes/no.
- Describes **behaviour or result, not implementation** ("no test message is ≥ 0.9 similar to a training message of the same intent", not "loop over groups and call cosine").
- In ML, has a **number, a dataset and a comparison** ("macro-F1 on synthetic validation ≥ baseline", not "model works well").
- Covers the **ML risks** that apply: leakage between splits, test set touched only once, tuning only on validation, reproducibility (same seed → same output). Use the `ml-decision-review` checklist to see which apply.

Acceptance criteria are specific to an item. The **Definition of Done** is the same for every item (TomTom keeps the two separate):

- Tests for the item exist and pass.
- Outputs reproducible with seed 42 (same inputs → identical files).
- Real output shown to the user, no claims without evidence (`pstack:principle-prove-it-works`).
- Docs updated where numbers or decisions changed.
- If the item involves an ML decision: `ml-decision-review` done, and agent-as-judge before the PR (`AGENTS.md`).

## Size

T-shirt sizes, not hours (Microsoft ML playbook): **S** ≤ half a day · **M** ≤ 2 days · **L** = too big, split it. Split large items by data (one dataset at a time), by step of the pipeline, or by turning an unknown into an experiment first.

## Self-review

Before showing the plan to the user, check:

1. **Spec coverage**: every requirement in the spec maps to an item.
2. **No code**: search the section for code blocks, function names, commands. Remove them.
3. **Testable criteria**: every criterion can be answered yes/no by someone else.
4. **Experiments end in decisions**: every experiment says what decision it produces.
5. **Numbers have a dataset and a comparison**.

Then dispatch a fresh reviewer subagent with `plan-document-reviewer-prompt.md` (it gets only the plan and the spec, not this conversation). Fix what it marks as blocking; show the user its verdict as it came.

## Hand-off

After the user approves the plan, build it one item at a time with `pstack:tdd` and `pstack:principle-sequence-verifiable-units` (AGENTS.md workflow steps 5–8, checking in after each item). Do not start building in the same step as planning.

## Sources

- Eugene Yan, *How to Write Design Docs for Machine Learning Systems* (2021): why/what/how; success criteria, scope, assumptions; methodology incl. baselines and validation; alternatives considered; risks. https://eugeneyan.com/writing/ml-design-docs/
- TomTom, *How to structure machine learning work effectively* (2019): epic = hypothesis for R&D; "new knowledge" vs "new feature" stories; What/Why/Who instead of "As a user"; acceptance criteria = expected impact, measurement, experiments; Definition of Done separate. https://www.tomtom.com/newsroom/explainers-and-insights/structuring-machine-learning
- Microsoft Code-With Engineering Playbook, *Agile development considerations for ML projects*: research spikes, a deliverable per story, documented hypotheses (accepted/rejected), T-shirt sizing. https://microsoft.github.io/code-with-engineering-playbook/ml-and-ai-projects/agile-development-considerations-for-ml-projects/
- Data Science PM, *The Data Science User Story*: hypothesis stories (question, what will be done with the answer, H₀/H₁); research items done when findings are presented and documented; timeboxes. https://www.datascience-pm.com/user-story/
- CRISP-DM: phases (business understanding, data understanding, data preparation, modelling, evaluation, deployment) with outputs per phase; evaluation checks results against the objectives. https://www.datascience-pm.com/crisp-dm-2/
