# ADR 0001: Rust core

- Status: accepted
- Date: 2026-12-14

## Context

The Python implementation is compact and clear, but the GUI, streaming, cancellation, and
multi-model fan-out all compete for the GIL and an event-loop bridge. We also want a single
native binary and predictable performance.

## Decision

Rewrite the core in Rust as a Cargo workspace. Keep the Python implementation frozen under
`legacy/python/` as the behavioral reference, and delete it at 1.0.

## Consequences

- The CLI, daemon, and GPUI app share one engine.
- Cancellation and timeouts use `CancellationToken` and structured concurrency.
- A Rust toolchain becomes a build requirement.
- Python-only SDKs still need a sidecar; see ADR 0005.
