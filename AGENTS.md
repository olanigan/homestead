# Agent Workflow Guidelines

## Git Hygiene Between Phased Work
- **Always commit and leave a clean git working tree between phases** of multi-phase work.
- Before starting the next phase, run the relevant verification checks (`bun test tests/unit`, `bun run typecheck`), stage all changes for the completed phase, commit with a clear message, and verify `git status` is clean.

## LFM3 and speculative-decoding drafters
- Read [docs/lfm3-drafters.md](./docs/lfm3-drafters.md) before working on drafters, `serve` options or LFM3. It has the verified facts, known traps and a prioritised list of next steps.
- `make help` lists the commands to run LFM3 locally. `make lfm3-smoke` tells you whether the drafter is really in use.
- When you finish a next step or measure something new, update that document in the same PR.
