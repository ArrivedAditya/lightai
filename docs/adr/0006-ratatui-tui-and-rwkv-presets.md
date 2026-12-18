# ADR 0006: Ratatui TUI and RWKV/Needle sidecar presets

- Status: accepted
- Date: 2026-12-18

## Context

The Rust rewrite already ships a GPUI desktop app and a plain line-based CLI chat. Users also
need a fast terminal UI that shows streaming member output, plugin health, and traces without a
display server. RWKV-7 G1m exposes an OpenAI-compatible server, and its reasoning mode should be
configurable (default `low`) for faster answers. The official SDK for that server is the Python
`openai` package, while Needle 3 is available through the Cactus SDK.

## Decision

- Add a `lightai-tui` crate built on Ratatui 0.29 with Crossterm 0.28 (the matching backend
  version, avoiding duplicate terminal dependencies). It runs the engine in-process, selects
  `chat` TUI mode on a TTY, keeps `--plain` as a fallback, and adds `lightai tui`.
- Add thread-preserving `LightAi::chat_with_events_in_thread` so cancellation keeps the
  `Thread` and its traces.
- Add an `rwkv_sidecar` preset of `python_sidecar`. It uses the official `openai` Python package
  from the user's own environment, streams chat completions, normalizes `base_url` to `/v1`,
  and forwards `reasoning_effort`, `thinking`, `reasoning_budget`, and `chat_template_kwargs`.
  `plugins/rwkv7_g1m.toml` defaults to `reasoning_effort = "low"`.
- Keep `cactus_sidecar` for Needle 3, with a stateless Cactus/Needle agent, `max_new_tokens`
  forwarding, and JSON envelope preservation for reflex escalation.
- Extend `python_sidecar` to stream `delta` events from the protocol host and to terminate the
  child on cancellation or timeout.

## Consequences

- `lightai-tui` and `lightai-gui` share `lightai-runtime` and engine events; behavior stays
  consistent across frontends.
- The Rust binary remains free of bundled Python; users install `openai` or `cactus-compute` in
  their own environment.
- `reasoning_effort` is validated in `lightai-config` and accepted by both `openai_compat` and
  `rwkv_sidecar`.
- Sidecar tests cover the RWKV and Cactus adapters with a fake OpenAI-compatible server and a
  fake `cactus` module.
