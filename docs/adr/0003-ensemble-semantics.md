# ADR 0003: Ensemble semantics

- Status: accepted
- Date: 2026-12-14

## Context

"Run several models" is ambiguous. Users need to fan out, chain, race, or compare, and they need
a clear answer when more than one model responds.

## Decision

An ensemble carries an ordered member list, a combine mode, and a merge strategy. Plugins have no stage categories.

Modes: `single`, `parallel`, `sequential`, `race`, `compare`.
Merges: `concat`, `synthesize`, `vote`, `best_of`, `first_success`, `none`.

Rules:

- `compare` requires `none`.
- `race` uses `first_success`; empty output counts as failure.
- A member failure is isolated; all-fail is an aggregate error.
- Result order is manifest order, not completion order.
- Cancellation always wins.
- A synthesizer/judge must be registered; synthesis depth is capped at one.

## Consequences

- Frontends can present one plugin library and preset controls for all composition.
- Presets are portable files shared by the CLI, GUI, and daemon.
- Vote and best-of are explicitly recommended for short/structured answers only.
- Synthesis is the general-purpose merge for long prose.
