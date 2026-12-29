# CLAUDE.md

The project rules are in AGENTS.md, which every coding agent reads. Add rules there, not here.

@AGENTS.md

## Claude Code only

Part of "Subagents" under "Working style for this project":

- **Run subagents on a cheaper model.** `.claude/settings.json` sets `CLAUDE_CODE_SUBAGENT_MODEL=sonnet`, so every subagent defaults to sonnet. Exception: `fork`, and skills that run forked (e.g. the built-in `code-review`), always use the main model, so prefer the `code-reviewer` agent. Use the custom agents in `.claude/agents/` (their frontmatter sets `model: sonnet` or `model: haiku`), so the expensive model only runs the main session: `ml-judge` (sonnet) for the agent as a judge, `code-reviewer` (sonnet) for the code review, `file-searcher` (haiku) for big searches. Don't use `general-purpose` or `fork` for these.
