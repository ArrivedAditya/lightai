# ADR 0002: Manifest plugins with compiled-in adapters

- Status: accepted
- Date: 2026-12-14

## Context

Adding a model should not require recompiling or editing Rust code. At the same time, loading
arbitrary shared objects or downloaded code is a security and stability risk for v1.

## Decision

A plugin is a TOML manifest plus one of a small set of adapter kinds compiled into the binary:
`openai_compat`, `python_sidecar`, `cactus_sidecar`, `rwkv_sidecar`, `mock`, and `strip_think`.

Manifests are data. They select an adapter and supply configuration; they cannot execute code.
Unknown kinds are rejected with the supported-kind list. New adapter kinds are a deliberate Rust
change.

## Consequences

- Users can add OpenAI-compatible or Python-backed models by writing one file.
- The attack surface stays small: no `.so` loading and no remote code execution.
- A truly new protocol needs a Rust adapter or a Python sidecar wrapper.
- Wasmtime/native plugin hosting can be revisited after manifests prove insufficient.
