# LightAI Plan

Status: active — M3 complete, M4 in progress
Updated: 2026-12-26
Baseline: `3f8b4ac` (`Refactor plugin composition, graphs, GUI, and sidecars`)

> The earlier uncommitted work — plugin/graph composition, the GPUI graph editor,
> Paradee/voice support, sidecar fixes, docs/tests, and TUI removal — is committed in
> `3f8b4ac`. The Blender-like canvas interaction work is in `a2cce65`. The focused follow-up
> fixes tracked in M3 are committed alongside this plan update.

## 1. Product goal

LightAI is a native Rust system for composing small language models and local tools into one
answer. Every model integration is a **plugin**. Plugins run alone, together in an ensemble, or
inside an explicit dataflow graph over a shared `Thread`:

```
stimulus
  -> input
  -> plugin nodes (arbitrary fan-out / chains)
  -> optional combine node (concat, vote, best_of, synthesize, first_success)
  -> result node
  -> answer (+ optional audio_path metadata)
```

The primary experience is a GPUI desktop app for authoring and running graphs. The same engine
powers a scriptable, line-based CLI and an optional HTTP daemon. The Ratatui TUI was removed in
`3f8b4ac`.

## 2. Principles and constraints

- **Rust core.** The engine, runtime, CLI, daemon, and GUI are Rust. Python is not bundled.
- **Plugin-first.** A model integration is a declarative manifest plus a compiled-in adapter.
  Manifests are data and cannot execute arbitrary code by themselves.
- **No stage taxonomy.** Plugins have no fixed sense/reflex/process/move category. Any plugin
  can run alone or in any combination; manifest enablement controls defaults and health checks.
- **Composable graphs and ensembles.** The GUI edits versioned TOML dataflow graphs
  (`Input`, `Plugin`, `Combine`, `Result`); CLI/daemon retain ensemble presets with `single`,
  `parallel`, `sequential`, `race`, and `compare` modes plus explicit merge strategies.
- **User-owned Python.** Python-only SDKs run through a sidecar in the user's own `uv`/venv
  environment. Users install dependencies such as `openai`, `cactus-compute`, `paradee`, or
  `soundfile`.
- **Linux first.** Minimize dependencies and keep the GUI on GPUI without a GTK shell.
- **Local by default.** Model servers and voice models run on the user's machine. No cloud
  account is required for the demo profile.
- **One engine, many frontends.** CLI, GUI, and daemon share `lightai-runtime` so behavior
  stays consistent.
- **Deterministic validation.** Graph cycles, missing prompt edges, disconnected nodes, unknown
  plugins, and invalid combine helpers are rejected before run/save. Branch failures are
  isolated; cancellation always wins.
- **Freeze, then delete the legacy Python engine.** `legacy/python/` is a behavioral reference
  only and is removed at 1.0.

Non-goals for v1:

- Loading arbitrary `.so`/Wasm plugins at runtime.
- Bundling Python, model weights, or a model server.
- Windows/macOS parity.
- Multi-user authentication or a hosted control plane.
- Maintaining the legacy Python implementation in parallel.

## 3. Target architecture

```
lightai-cli ────────────────┐
lightai-gui ────────────────┼─> lightai-runtime ─> lightai-engine ─> lightai-plugin
lightai-daemon ─────────────┘                        │                │
                                                      v                v
                                                 lightai-core     lightai-config
```

| Crate | Responsibility |
| :--- | :--- |
| `lightai-core` | `Thread`, `Role`, messages, per-turn state, trace events, fork/merge. No I/O. |
| `lightai-config` | Project profile, plugin manifests, ensemble presets, versioned graph files, env expansion, validation, legacy YAML import. |
| `lightai-plugin` | `ModelPlugin` trait, registry, and adapter implementations. |
| `lightai-engine` | Runs any plugin, ensemble, or DAG graph; combine modes, merge strategies, failure isolation, cancellation, event stream. |
| `lightai-runtime` | `LightAi` facade: load config, own plugin registry, run chats/graphs, expose health, display names, and ensembles. |
| `lightai-cli` | `lightai` binary; one-shot `run`, line-based `chat`, inspection, serving, and GUI launch. |
| `lightai-daemon` | Optional axum HTTP/SSE server. |
| `lightai-gui` | GPUI desktop graph editor and chat client. All GPUI API usage lives here. |

Adapter kinds:

| Kind | Status | Purpose |
| :--- | :--- | :--- |
| `openai_compat` | done | llama.cpp, vLLM, LM Studio, Ollama, OpenAI-compatible servers. |
| `python_sidecar` | done | User-owned Python entrypoints and SDKs. |
| `cactus_sidecar` | done | Cactus / Needle 3 preset with complete/run modes. |
| `rwkv_sidecar` | done | RWKV-7 G1m through the official `openai` Python package. |
| `paradee_sidecar` | done | Paradee 1.3 local TTS; writes a 24 kHz `.wav` and returns `metadata.audio_path`. |
| `mock` | done | Deterministic offline demos and tests. |
| `strip_think` | done | Remove ` thinking...</think>` blocks from responses. |

## 4. Milestones

### M0 — Freeze the Python reference (done)

- [x] Snapshot the legacy Python engine under `legacy/python/`.
- [x] Tag the snapshot `legacy/python-ref`.
- [x] Declare it reference-only; no dual maintenance.
- [x] Keep legacy YAML import available during migration.

### M1 — Rust core parity (done)

- [x] Create the Rust workspace and core crates.
- [x] Implement `Thread`, roles, messages, traces, fork/merge, and cancellation.
- [x] Implement plugin, ensemble, and graph execution with merge strategies and failure isolation.
- [x] Remove the legacy stage pipeline taxonomy in `3f8b4ac`.
- [x] Implement manifest/config loading, validation, and legacy migration.
- [x] Add CLI, optional daemon, and GPUI app shell.
- [x] Add example plugins, ensembles, graphs, docs, and CI.

### M2 — Frontends and real model integrations (done)

- [x] Add `rwkv_sidecar` with low reasoning mode, `reasoning_content` metadata, and server model display names.
- [x] Add `cactus_sidecar` / Needle 3 support and structured tool-call envelope handling.
- [x] Add Python sidecar streaming, cancellation, stdout protocol isolation/stderr logging, and process cleanup.
- [x] Add sidecar adapter tests and CI coverage.
- [x] Add `lightai chat` as a line-based interactive chat and `lightai serve` for optional HTTP/SSE.
- [x] Add the Ratatui TUI in `67c99b2`; later remove `lightai-tui`, `docs/tui.md`, and all workspace/CLI references in `3f8b4ac`.

### M3 — Graph UX, GUI redesign, and local voice (done)

- [x] Add a Paradee 1.3 TTS adapter in the Python sidecar.
- [x] Add the `paradee_sidecar` preset and `paradee_voice`, `paradee_speed`, and `paradee_output_dir` manifest fields.
- [x] Convert `plugins/voice.toml` to a disabled-by-default Paradee voice plugin.
- [x] Return `metadata.audio_path` and surface it in CLI/GUI output and metadata merging.
- [x] Add adapter tests for synthesis, audio path, missing packages, and speed/voice options.
- [x] Refresh README/docs adapter tables and ensemble examples; remove the old `qwen_coder` synthesizer.
- [x] Commit the working tree as `3f8b4ac`.
- [x] Add versioned `graphs/*.toml` schema, validation, and DAG execution with `Input`, `Plugin`, `Combine`, and `Result` nodes plus sample graphs.
- [x] Redesign the GUI with a pure-black/graphite theme, flat plugin library, saved graphs, output dock, status bar, and `lightai 0.1.0`.
- [x] Make the graph canvas Blender-like (`a2cce65`): drag-to-connect and click-click wiring, live Bézier preview/snap, zoom around cursor, middle/right/Space+drag panning, toolbar −/+/Fit, keyboard zoom/fit, node dragging, auto-fit, and inspector below the canvas.
- [x] Show RWKV server model IDs as plugin display names.
- [x] Verify `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, sidecar pytest (13 passed), and X11 graph-canvas smoke tests.
- [x] Fix current GUI graph/voice gaps:
  - [x] Play the generated Paradee `.wav` automatically on run completion (currently only `[audio: <path>]` is shown); stop playback on new runs/cancel/reload and surface playback errors.
  - [x] Bind deletion of the selected node to `Delete`/`Backspace`; remove redundant inspector action buttons.
  - [x] Allow dragging an existing connection off an input port to detach/reconnect/remove it, with `Esc` restoring the original wire.
  - [x] Add GUI editing for `[backend].base_url` (RWKV and any OpenAI-compatible LLM), persisted to the plugin manifest without losing TOML comments, with validation and runtime/health reload.
- [x] Verify Paradee with a real `paradee` + `soundfile` install and real `.wav` playback.
- [x] Run the legacy Python test suite against the current tree (16 passed).
- [x] Verify follow-up with `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, sidecar pytest (13 passed), and a GUI launch smoke test.
- [x] Update docs/tests for the follow-up fixes and commit them as a focused change.

### M4 — 1.0 readiness

- [ ] Freeze the public config, plugin, ensemble, and graph-schema compatibility policy.
- [ ] Add end-to-end parity tests against `legacy/python/` behavior.
- [x] Add engine tests for saved graphs, fan-out/combine, `first_success`, `concat`, `vote`/`best_of`, `synthesize`, all-failed nodes, and cancellation.
- [ ] Extend engine integration tests to cover every remaining ensemble mode/merge combination with fake plugins.
- [ ] Add daemon tests for chat, streaming, graph/ensemble runs, health, and error responses.
- [ ] Harden sidecar lifecycle: bounded startup, health checks, cancellation, timeout, and concurrency.
- [x] Expose resolved sidecar commands and actionable environment errors through `lightai doctor` and protocol stderr.
- [ ] Finish Linux packaging and release artifacts.
- [ ] Remove `legacy/python/` and the migration path at 1.0.
- [ ] Publish a migration guide from the Python CLI/config to the Rust CLI and GUI.

### M5 — After 1.0

- [ ] Sidecar process pool for concurrent plugins.
- [ ] Optional local model-server lifecycle management.
- [ ] More adapters (Hugging Face, whisper, image models) via the sidecar seam.
- [ ] Richer GUI editing for manifests, endpoints, ensembles, and presets.
- [ ] Plugin compatibility/version checks.
- [ ] Revisit Wasm or native plugin hosting only if manifests prove insufficient.

## 5. Work breakdown

### Core and engine

- Keep `lightai-core` I/O-free and deterministic.
- Keep graph validation and topological DAG execution explicit; isolate branch failures and preserve successful candidates for combine/result nodes.
- Preserve cancellation precedence and merge traces back with branch IDs.
- Keep `EngineEvent` a stable schema for GUI/CLI/daemon clients, including graph member deltas/failures.
- Add tests for fork/merge trace ordering, empty responses, timeouts, cancellation, and metadata merging (`audio_path`).

### Plugins and adapters

- Keep manifest fields declarative and validated at load time.
- Keep `reasoning_effort`, `thinking`, and `reasoning_budget` normalized across `openai_compat` and `rwkv_sidecar`.
- Harden SSE parsing for partial lines, missing `[DONE]`, and UTF-8 boundaries.
- Finish Paradee: real-model smoke test, GUI audio playback/error handling, and docs.
- Keep Needle 3 disabled by default; document enabling it and installing `cactus-compute`.
- Ensure unknown or malformed plugin configs fail with an actionable message and sidecar failures include exit status plus recent stderr.

### Python sidecar

- Keep JSON Lines over stdio; stdout is protocol-only and logs go to stderr.
- One in-flight request per process is acceptable for v1; a pool is post-1.0.
- Bound spawn/initialize/health timeouts and terminate unhealthy or cancelled children.
- Expand tests for malformed protocol lines, cancellation, and adapter failures.
- Document per-adapter install commands and environment variables.

### Desktop GUI

- Keep GPUI usage isolated to `lightai-gui`; pin `=0.3.0`.
- Keep graph editing direct-manipulation-first: drag wires, detach by dragging, Delete key deletes nodes, Esc cancels; inspector below canvas stays stable.
- Add native WAV playback for `metadata.audio_path` (including audio-system dependencies and headless failure handling).
- Add model endpoint (`base_url`) editing for RWKV/OpenAI-compatible plugins with manifest persistence and health refresh.
- Keep composer click-to-focus, visible caret, and keyboard shortcuts scoped to the focused region.
- Preserve current graph/selection/viewport on config/runtime reload where possible.
- Improve manifest/ensemble editing without turning manifests into executable code.
- Add a headless build check in CI; display- and audio-dependent smoke tests remain optional.

### Runtime and daemon

- Keep `LightAi::chat_with_events_in_thread` and graph run APIs as the shared entry points.
- Expose reasoning/audio metadata in daemon responses where useful.
- Add daemon integration tests with an in-process fake plugin registry.
- Document that the daemon is local/optional and not authenticated for public exposure.

### Config, migration, and docs

- Keep `lightai.toml`, plugin manifests, ensemble presets, and graphs as the single source of truth.
- Track plugin manifest source paths so GUI edits can persist back to the right TOML file without clobbering comments or unrelated keys.
- Refresh README/docs after GUI/voice follow-up changes settle.
- Document exact precedence for project vs user manifests and graph directories.
- Keep the legacy migration guide until 1.0.

### Testing and CI

Required before each release:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
PYTHONPATH=sidecar .venv/bin/python -m pytest sidecar/tests -q
(cd legacy/python && PYTHONPATH=src python -m pytest)
```

CI currently runs Rust format, clippy, workspace tests, and sidecar tests on Ubuntu 24.04;
update the GUI system-dependency step (for example `libasound2-dev`) when native audio playback
lands.

Manual smoke tests:

- Offline demo: `lightai run ... --ensemble demo-parallel --trace` and saved graph runs in the GUI.
- RWKV: fake OpenAI-compatible server for request shape/display name, then a real G1m server; edit URL in GUI and verify health/runtime reload.
- Needle 3: real `cactus-compute` run with escalation/structured extraction.
- Paradee: real TTS install producing a `.wav` with `metadata.audio_path`; verify automatic GUI playback and graceful failure without an audio device.
- GUI: run on Wayland/X11; connect wires both directions, drag a wire off to remove it, Delete key removes selected node, zoom/pan/fit, save/reopen graphs, click-to-focus composer.
- CLI: `plugins list/check`, `ensembles list`, `doctor`, line-based `chat`.

## 6. 1.0 acceptance criteria

- Every adapter in the docs has a passing unit/integration test.
- All ensemble modes, merge strategies, and graph execution rules have deterministic tests.
- Cancellation and timeouts terminate sidecar children and preserve thread traces.
- The offline demo runs with no Python or model server installed.
- Real RWKV, Needle 3, and Paradee smoke tests are documented and reproducible.
- Paradee voice playback works in the GUI with clear failure handling.
- `cargo fmt`, `clippy -D warnings`, Rust tests, sidecar tests, and legacy parity tests pass.
- README, plugin/ensemble/graph docs, GUI docs, and ADRs match the implementation.
- Linux release artifacts are buildable from a clean checkout.
- `legacy/python/` is deleted and the migration guide is final.

## 7. Risks and open questions

- **GPUI is pre-1.0.** Keep it pinned and isolated; avoid leaking GPUI types into core crates.
- **Audio output dependencies vary.** Native WAV playback needs OS audio libraries/device access; handle missing device/server errors gracefully and document Linux package requirements.
- **Endpoint editing safety.** `base_url` edits must validate input, target the correct manifest file, and preserve comments/other fields; runtime reload must not silently discard unsaved graph edits.
- **Graph schema evolution.** Versioned graph files need a migration or compatibility policy before 1.0.
- **User environments vary.** Python resolution must stay diagnosable through `lightai doctor`.
- **Model servers are external.** Health checks can be slow or unavailable; the offline demo must never depend on them.
- **Sidecar concurrency.** One in-flight request per process is simple but can serialize an ensemble; decide whether to pool in v1 or defer.

## 8. Decision log

- `docs/adr/0001-rust-core.md` — Rust core and frontends.
- `docs/adr/0002-manifest-plugins.md` — manifest plugins with compiled-in adapters.
- `docs/adr/0003-ensemble-semantics.md` — ensemble modes and merge rules.
- `docs/adr/0004-gpui-shell.md` — GPUI desktop shell.
- `docs/adr/0005-user-python-sidecar.md` — user-owned Python sidecar.
- `docs/adr/0006-rwkv-needle-sidecar-presets.md` — RWKV low reasoning and Needle 3 sidecar presets (renamed/narrowed when the TUI was removed).
- `3f8b4ac` — removed TUI, legacy stage taxonomy, and global GUI combination controls; introduced plugin/graph architecture, sidecar fixes, and Paradee/voice support.
- `a2cce65` — Blender-like graph canvas interactions and toolbar/auto-fit behavior.
- Follow-up GUI fixes — native WAV playback for Paradee output, Delete/Backspace node deletion, drag-off-wire removal with Esc restore, and comment-preserving `[backend].base_url` editing with runtime/health reload.

## 9. Immediate next actions

1. Harden sidecar lifecycle: bounded startup/health timeouts, cancellation, and concurrency.
2. Add daemon integration tests for chat, streaming, graph/ensemble runs, health, and errors.
3. Extend engine integration tests across remaining ensemble modes and merge combinations.
4. Freeze the config/plugin/ensemble/graph compatibility policy and finish Linux release artifacts.
5. Keep `legacy/python/` frozen as reference until the 1.0 removal.
