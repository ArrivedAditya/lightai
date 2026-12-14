# ADR 0005: User-owned Python sidecar

- Status: accepted
- Date: 2026-12-14

## Context

Some useful model SDKs are Python-only (Cactus/Needle 3, Hugging Face, torch). Bundling an
interpreter and packages would make LightAI large, fragile, and hard to update. Requiring users
to install packages globally would be worse.

## Decision

Never bundle Python. A `python_sidecar` adapter spawns a process from the user's environment and
speaks JSON Lines over stdio. Resolution order:

1. Explicit `command`.
2. `LIGHTAI_PYTHON`.
3. `<project>/.venv/bin/python`.
4. `uv run --project <project> python -m lightai_sidecar`.
5. `python3 -m lightai_sidecar` on `PATH`.

The protocol host ships in `sidecar/lightai_sidecar/`. It is not the legacy engine. Users own
their dependencies and can add arbitrary Python packages.

## Consequences

- The Rust binary stays small and does not ship model runtimes.
- Failures must be actionable: `lightai doctor` shows the resolved command and install hint.
- One in-flight request per sidecar process; cancellation sends `cancel`, then terminates after a
  grace period. A pool can be added later.
- Remote manifests may not specify `command`; commands come from local user config.
- The sidecar protocol is a stable, documented seam (v1).
