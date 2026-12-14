# LightAI Python Reference (Frozen)

This directory contains the original Python implementation of LightAI. It is **frozen** and is
kept only as the behavioral reference for the Rust rewrite.

- No new features are accepted here.
- Fixes must be justified by a parity test and should be mirrored in Rust.
- The tree is removed at 1.0; the `legacy/python-ref` tag preserves history.

## Running the reference tests

```bash
cd legacy/python
uv sync --extra dev
uv run --extra dev pytest -v
```

## Running the reference CLI

```bash
cd legacy/python
uv run lightai run "Your prompt" -c lightai.example.yaml --trace
uv run lightai modules -c lightai.example.yaml
```

The application code lives in `src/lightai/`. The Rust workspace at the repository root is the
active implementation.
