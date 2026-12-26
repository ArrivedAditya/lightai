# Architecture

LightAI is a Rust workspace. The core is headless; the CLI, daemon, and GPUI app are thin
frontends over the same runtime.

```
lightai-cli ────────────────┐
lightai-gui ────────────────┼─> lightai-runtime ─> lightai-engine ─> lightai-plugin
lightai-daemon ─────────────┘                        │                │
                                                      v                v
                                                 lightai-core     lightai-config
```

## Crates

| Crate | Responsibility |
| :--- | :--- |
| `lightai-core` | `Thread`, `Role`, messages, per-turn state, trace events, fork/merge. No I/O. |
| `lightai-config` | Project profile, plugin manifests, ensemble presets, graph files, env expansion, validation, legacy YAML import. |
| `lightai-plugin` | `ModelPlugin` trait, registry, and adapters (`openai_compat`, `mock`, `strip_think`, `python_sidecar`, `cactus_sidecar`, `rwkv_sidecar`). |
| `lightai-engine` | Runs any plugin, ensemble, or dataflow graph; combine modes, merge strategies, cancellation, event stream. |
| `lightai-runtime` | `LightAi` facade: load config, own plugin registry, run chats, expose health and ensembles. |
| `lightai-cli` | `lightai` binary; one-shot `run`, interactive line-based `chat`, inspection, serving, and GUI launch. |
| `lightai-daemon` | Optional axum server: OpenAI-compatible chat, plugin health, ensembles, SSE runs. |
| `lightai-gui` | GPUI desktop shell. All GPUI API usage lives here. |

## Thread and plugins

A `Thread` carries conversation messages, per-turn state, and trace events. A turn resets
transient state (`ThreadState::outputs`) but preserves messages.

Plugins are independent and have no stage categories. A run selects one plugin or an ensemble
of plugins and executes it with the chosen combine mode and merge strategy. Any plugin can run
alone or in an arbitrary combination; manifest enablement controls default selection, not
whether an explicitly selected plugin can run.

## Execution model

- Tokio provides the async runtime. The GUI owns a multi-thread runtime and bridges events with
  `tokio::sync::mpsc`; the CLI streams engine events directly in-process.
- Parallel and race modes fork isolated threads; traces merge back with a `branch_id`.
- `CancellationToken` propagates cancellation and timeouts. Cancellation always wins.
- A member failure does not fail a run if another member succeeds. If every member fails, the
  engine returns an aggregate error.
- Result order is deterministic (manifest order), independent of completion order.
- Member deltas are emitted as `EngineEvent::MemberDelta`; the final response is emitted as
  `RunFinished`. `compare` returns per-member outputs without merging.
- Graph runs execute DAG levels from `graphs/*.toml`: input supplies the composer message,
  plugin nodes receive `prompt` and optional `context` wires, combine nodes merge candidates,
  and the result node produces the final response. Failed plugin branches are isolated; combine
  and result nodes use the remaining successful candidates, while an all-failed node returns an
  error. `first_success` selects the first successful non-empty candidate. Graph validation
  rejects cycles, missing prompt edges, unknown plugins, and nodes not on an Input → Result path.

## Configuration

`lightai.toml` is the project profile: name, default ensemble, plugin/ensemble/graph
directories, and sidecar settings. Plugin manifests (`plugins/*.toml`), ensemble presets
(`ensembles/*.toml`), and graphs (`graphs/*.toml`) are data files. `${ENV_VAR}` references are expanded at load time.

Validation rejects:

- duplicate plugin, ensemble, or graph IDs; graph cycles and disconnected graph nodes;
- ensemble members, synthesizers, or judges referencing unknown plugin IDs;
- `compare` with any merge other than `none`;
- `synthesize` without a valid synthesizer;
- `best_of` without a valid judge;
- `openai_compat` backends without an `http(s)://` base URL and model;
- `reasoning_effort` outside `none|minimal|low|medium|high`;
- sidecars without a module or a non-empty command (presets such as `cactus_sidecar` and
  `rwkv_sidecar` supply a default module).

## Frontends

- **CLI** loads the runtime directly and is the reference for scripts and CI.
- **GUI** runs the engine in-process. A Tokio task bridges engine events to the GPUI entity.
- **Daemon** is optional and disabled by default. It exposes `/v1/chat/completions`,
  `/v1/plugins`, `/v1/ensembles`, `/v1/runs/stream` (SSE), and `/health`.

## Legacy reference

`legacy/python/` is a frozen snapshot of the Python implementation. It exists for behavioral
parity tests and migration only. It is deleted at 1.0; the `legacy/python-ref` tag preserves it.
