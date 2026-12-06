# Agent Workflow Guidelines

## Git Hygiene Between Phased Work
- **Always commit and leave a clean git working tree between phases** of multi-phase work.
- Before starting the next phase, run the relevant verification checks (`bun test tests/unit`, `bun run typecheck`), stage all changes for the completed phase, commit with a clear message, and verify `git status` is clean.
