# Architecture

LightAI is a Rust workspace. The core is headless; the CLI, daemon, and GPUI app are thin
frontends over the same runtime.

```
lightai-cli ──> lightai-tui ─┐
lightai-gui ─────────────────┼─> lightai-runtime ─> lightai-engine ─> lightai-plugin
lightai-daemon ──────────────┘                        │                │
                                                      v                v
                                                 lightai-core     lightai-config
```

## Crates

| Crate | Responsibility |
| :--- | :--- |
| `lightai-core` | `Thread`, `Stage`, `Role`, messages, trace events, fork/merge. No I/O. |
| `lightai-config` | Project profile, plugin manifests, ensemble presets, env expansion, validation, legacy YAML import. |
| `lightai-plugin` | `ModelPlugin` trait, registry, and adapters (`openai_compat`, `mock`, `strip_think`, `python_sidecar`, `cactus_sidecar`, `rwkv_sidecar`). |
| `lightai-engine` | Sense/reflex/process/move pipeline, ensemble modes, merge strategies, cancellation, event stream. |
| `lightai-runtime` | `LightAi` facade: load config, own plugin registry, run chats, expose health and ensembles. |
| `lightai-tui` | Ratatui terminal interface: streaming transcript, live member panes, trace panel, slash commands. |
| `lightai-cli` | `lightai` binary; `chat` uses the TUI on a TTY (or `--plain`) and `tui` launches it explicitly. |
| `lightai-daemon` | Optional axum server: OpenAI-compatible chat, plugin health, ensembles, SSE runs. |
| `lightai-gui` | GPUI desktop shell. All GPUI API usage lives here. |

## Thread and stages

A `Thread` carries conversation messages, per-turn state, and trace events. A turn resets
transient state but preserves messages, matching the Python reference.

| Stage | Behavior |
| :--- | :--- |
| `sense` | Perceives the stimulus and may choose processors or a process mode. |
| `reflex` | Fast path for tool calls and structured extraction. A hit short-circuits processing. |
| `process` | Runs the selected processors, singly or as an ensemble. |
| `move` | Chains the voice/formatters. The last successful output becomes the answer. |

Each stage is backed by an ensemble, so a stage can itself be a single model, a parallel fan-out,
a sequential chain, a race, or a comparison.

## Execution model

- Tokio provides the async runtime. The GUI owns a multi-thread runtime and bridges events with
  `tokio::sync::mpsc`; the TUI runs the engine in a Tokio task over the same channel type.
- Parallel and race modes fork isolated threads; traces merge back with a `branch_id`.
- `CancellationToken` propagates cancellation and timeouts. Cancellation always wins.
- A member failure does not fail a run if another member succeeds. If every member fails, the
  engine returns an aggregate error.
- Result order is deterministic (manifest order), independent of completion order.
- Member deltas are emitted as `EngineEvent::MemberDelta`; the final response is emitted as
  `RunFinished`. `compare` returns per-member outputs without merging.

## Configuration

`lightai.toml` is the project profile: name, default ensemble, plugin/ensemble directories, and
sidecar settings. Plugin manifests (`plugins/*.toml`) and ensemble presets (`ensembles/*.toml`)
are data files. `${ENV_VAR}` references are expanded at load time.

Validation rejects:

- duplicate plugin or ensemble IDs;
- ensembles whose stage is not supported by a member;
- `compare` with any merge other than `none`;
- `synthesize` without a valid synthesizer;
- `best_of` without a valid judge;
- `openai_compat` backends without an `http(s)://` base URL and model;
- `reasoning_effort` outside `none|minimal|low|medium|high`;
- sidecars without a module or a non-empty command (presets such as `cactus_sidecar` and
  `rwkv_sidecar` supply a default module).

## Frontends

- **CLI** loads the runtime directly and is the reference for scripts and CI.
- **TUI** (`lightai-tui`) renders the Ratatui interface and streams engine events into member
  panes. Cancellation preserves the current `Thread` and its trace.
- **GUI** runs the engine in-process. A Tokio task bridges engine events to the GPUI entity.
- **Daemon** is optional and disabled by default. It exposes `/v1/chat/completions`,
  `/v1/plugins`, `/v1/ensembles`, `/v1/runs/stream` (SSE), and `/health`.

## Legacy reference

`legacy/python/` is a frozen snapshot of the Python implementation. It exists for behavioral
parity tests and migration only. It is deleted at 1.0; the `legacy/python-ref` tag preserves it.
