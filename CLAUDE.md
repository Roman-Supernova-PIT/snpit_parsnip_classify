# CLAUDE.md - snpit_parsnip_classify

The design of this package lives in this repository, under `.claude/`:
- `.claude/PACKAGE_SCOPE.md`: purpose, hard constraints, build notes and commands
- `.claude/design/001_classifier_cli.md`: design spec 001, the source of truth. Items marked **[OPEN]** are undecided:
  ask the user rather than choosing.
- `.claude/LOG.md`: logbook of findings and decisions, newest last. Append an entry for each decision or finding.

Before doing any work in this repository, read `.claude/PACKAGE_SCOPE.md` and the spec. If either is missing or cannot
be read: STOP. Make no edits and run nothing beyond read-only inspection. Tell the user the design context is
unavailable and ask how to proceed.

Workspace-wide rules (git workflow, and the numbered rules the spec cites, such as "Rule 6") are in
`../snpit_pipeline_design/CLAUDE.md` when that repository is cloned as a sibling. Read it if present; it is optional.
Where it and `.claude/` disagree, `.claude/` wins for this package.
