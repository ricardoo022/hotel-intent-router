# Plan reviewer prompt

Dispatch a fresh subagent after a milestone plan is written. Give it only the plan and the spec, never the conversation.

```
Subagent (general-purpose):
  description: "Review milestone plan"
  prompt: |
    You review an ML project plan. You did not write it. Look for problems; don't confirm.

    Plan: [PLAN_FILE_PATH], section [MILESTONE]
    Spec: [SPEC_FILE_PATH]
    Rules for plans: .agents/skills/writing-plans/SKILL.md

    Check:
    | Category | Blocking if… |
    |---|---|
    | No code | any code block, function/class name or signature, test code or shell command |
    | Goal | it is a list of work instead of an outcome, or has no success measure |
    | Spec coverage | a spec requirement has no item, or an item is outside the spec |
    | Acceptance criteria | a criterion can't be answered yes/no by someone else, or an ML number has no dataset or comparison |
    | Experiments | an experiment doesn't state the decision it produces, or has no timebox |
    | ML risks | leakage, test-set reuse, tuning on test or reproducibility is relevant but not covered by a criterion |
    | Size | an item is L (too big) and not split |

    Output:
    ## Plan review
    **Status:** Approved | Issues found
    **Blocking:** - [item]: [problem] — [why it matters]
    **Advisory:** - [suggestion]
```
